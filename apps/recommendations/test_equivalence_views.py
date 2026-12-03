from django.contrib.auth import get_user_model
from django.contrib.auth.models import Permission
from django.test import Client, TestCase
from django.urls import reverse
from django.utils import timezone

from apps.exercises.models import Exercise
from apps.routines.models import Routine, RoutineExercise, RoutineSession

from .models import ExerciseEquivalenceVersion
from .services.substitution_plans import authorized_substitution_options


class EquivalenceViewsTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        users = get_user_model()
        cls.athlete = users.objects.create(username="athlete", role=users.Role.USUARIO)
        cls.trainer = users.objects.create(username="trainer", role=users.Role.ENTRENADOR)
        cls.proposer = users.objects.create(username="proposer", role=users.Role.ENTRENADOR)
        cls.approver = users.objects.create(username="approver", role=users.Role.ENTRENADOR)
        cls.revoker = users.objects.create(username="revoker", role=users.Role.ENTRENADOR)
        cls.reader = users.objects.create(username="reader", role=users.Role.ENTRENADOR)
        for actor, permission in (
            (cls.athlete, "authorize_exercise_equivalence"),
            (cls.proposer, "propose_exercise_equivalence"),
            (cls.approver, "authorize_exercise_equivalence"),
            (cls.revoker, "revoke_exercise_equivalence"),
            (cls.reader, "view_exerciseequivalenceversion"),
        ):
            actor.user_permissions.add(Permission.objects.get(
                content_type__app_label="recommendations", codename=permission,
            ))
        cls.routine = Routine.objects.create(name="Full Body")
        cls.session = RoutineSession.objects.create(routine=cls.routine, name="Cuerpo completo")
        cls.original = Exercise.objects.create(name="Sentadilla de prueba", muscle_group="PIERNAS", difficulty="INTERMEDIO")
        cls.substitute = Exercise.objects.create(name="Prensa de prueba", muscle_group="PIERNAS", difficulty="PRINCIPIANTE")
        cls.slot = RoutineExercise.objects.create(
            routine=cls.routine, session=cls.session, exercise=cls.original, sets=3, repetitions=10, rest_seconds=90,
        )

    def url(self, action, *args):
        return reverse(f"recommendations:equivalence_{action}", args=args)

    def proposal_data(self, response):
        return {
            "reference": response.context["form"].initial["reference"],
            "variant": "Variante bilateral",
            "preserved_function": "Empuje de piernas",
            "required_equipment": "Máquina\nAsiento",
            "conditions": "Ajuste revisado",
            "technical_reason": "Justificación de prueba",
            "preserve_prescription": "on",
        }

    def proposal_page(self):
        return self.client.get(self.url("propose"), {"slot": self.slot.pk, "substitute": self.substitute.pk})

    def propose(self):
        self.client.force_login(self.proposer)
        response = self.client.post(self.url("propose"), self.proposal_data(self.proposal_page()))
        version = ExerciseEquivalenceVersion.objects.get()
        self.assertRedirects(response, self.url("detail", version.pk))
        return version

    def test_permissions_for_list_proposal_and_actions(self):
        self.assertEqual(self.client.get(self.url("list")).status_code, 302)
        for actor in (self.athlete, self.trainer):
            self.client.force_login(actor)
            self.assertEqual(self.client.get(self.url("list")).status_code, 403)
            self.assertEqual(self.client.get(self.url("propose")).status_code, 403)
        version = self.propose()
        self.assertEqual(self.client.post(self.url("authorize", version.pk), {"reason": "Sin permiso"}).status_code, 403)
        self.client.force_login(self.reader)
        self.assertContains(self.client.get(self.url("detail", version.pk)), "Historial de auditoría")
        self.assertNotContains(self.client.get(self.url("list")), "Proponer equivalencia")
        self.assertEqual(self.client.get(self.url("propose")).status_code, 403)
        self.assertEqual(self.client.post(self.url("revoke", version.pk), {"reason": "Sin permiso"}).status_code, 403)

    def test_proposal_shows_pair_prescription_validates_parameters_and_retries(self):
        self.client.force_login(self.proposer)
        page = self.proposal_page()
        for text in (self.original.name, self.substitute.name, "Intermedio", "Principiante", "3 series × 10 repeticiones", "90 s"):
            self.assertContains(page, text)
        data = self.proposal_data(page)
        for manipulated in (
            {"status": "authorized"},
            {"repetitions": 5},
            {"actor": self.approver.pk},
            {"reference": data["reference"] + "alterada"},
        ):
            self.assertEqual(self.client.post(self.url("propose"), data | manipulated).status_code, 400)
        self.assertContains(
            self.client.post(self.url("propose"), data | {"preserve_prescription": ""}), "obligatorio",
        )
        self.assertFalse(ExerciseEquivalenceVersion.objects.exists())
        other = Routine.objects.create(name="Otra rutina")
        other_session = RoutineSession.objects.create(routine=other, name="Otra sesión")
        other_slot = RoutineExercise.objects.create(
            routine=other, session=other_session, exercise=self.original, sets=3, repetitions=10,
        )
        wrong_pair = self.client.get(self.url("propose"), {"slot": other_slot.pk, "substitute": self.substitute.pk})
        self.assertIsNone(wrong_pair.context["form"])
        RoutineExercise.objects.filter(pk=self.slot.pk).update(rest_seconds=75)
        self.assertContains(self.client.post(self.url("propose"), data), "prescripción cambió")
        self.assertFalse(ExerciseEquivalenceVersion.objects.exists())
        RoutineExercise.objects.filter(pk=self.slot.pk).update(rest_seconds=90)
        first = self.client.post(self.url("propose"), data)
        self.assertEqual(first.status_code, 302)
        self.assertEqual(self.client.post(self.url("propose"), data).url, first.url)
        version = ExerciseEquivalenceVersion.objects.get()
        self.assertEqual(version.status, version.Status.PENDING)
        self.assertEqual(version.events.count(), 1)

    def test_csrf_protects_every_write(self):
        version = self.propose()
        browser = Client(enforce_csrf_checks=True)
        browser.force_login(self.proposer)
        response = browser.get(self.url("propose"), {"slot": self.slot.pk, "substitute": self.substitute.pk})
        self.assertEqual(browser.post(self.url("propose"), self.proposal_data(response)).status_code, 403)
        browser.force_login(self.approver)
        self.assertEqual(browser.post(self.url("authorize", version.pk), {"reason": "Prueba"}).status_code, 403)
        browser.force_login(self.revoker)
        self.assertEqual(browser.post(self.url("revoke", version.pk), {"reason": "Prueba"}).status_code, 403)
        version.refresh_from_db()
        self.assertEqual(version.status, version.Status.PENDING)
        self.assertEqual(version.events.count(), 1)

    def test_new_version_cannot_change_the_original_direction(self):
        version = self.propose()
        new_original = Exercise.objects.create(name="Otro original", muscle_group="PIERNAS", difficulty="INTERMEDIO")
        RoutineExercise.objects.filter(pk=self.slot.pk).update(exercise=new_original)
        detail = self.client.get(self.url("detail", version.pk))
        self.assertContains(detail, self.original.name)
        url = self.url("new_version", version.pk)
        response = self.client.post(url, self.proposal_data(self.client.get(url)))
        self.assertContains(response, "conserva la dirección y el puesto original")
        self.assertEqual(ExerciseEquivalenceVersion.objects.count(), 1)

    def test_authorization_audit_new_version_and_revocation_update_the_engine(self):
        first = self.propose()
        self.assertEqual(authorized_substitution_options(self.routine, self.slot, "PRINCIPIANTE", timezone.now()), [])
        self.client.force_login(self.revoker)
        self.assertContains(self.client.post(self.url("revoke", first.pk), {"reason": "Prematuro"}), "versión autorizada")
        self.client.force_login(self.approver)
        authorize = self.url("authorize", first.pk)
        self.assertEqual(self.client.get(authorize).status_code, 405)
        self.assertContains(self.client.post(authorize, {"reason": " "}), "obligatorio")
        self.assertEqual(self.client.post(authorize, {"reason": "Válido", "status": "revoked"}).status_code, 400)
        self.assertRedirects(self.client.post(authorize, {"reason": "Motivo expreso de autorización"}), self.url("detail", first.pk))
        self.assertEqual(self.client.post(authorize, {"reason": "Reintento"}).status_code, 302)
        first.refresh_from_db()
        self.assertEqual(first.status, first.Status.AUTHORIZED)
        self.assertEqual(first.events.get(action="authorize").reason, "Motivo expreso de autorización")
        options = authorized_substitution_options(self.routine, self.slot, "PRINCIPIANTE", timezone.now())
        self.assertEqual([(rule.rule_id, exercise.pk) for rule, exercise in options], [(str(first.rule_id), self.substitute.pk)])
        self.assertContains(self.client.get(self.url("list"), {"status": "authorized", "exercise": "prensa"}), "Autorización")
        self.assertContains(self.client.get(self.url("list"), {"status": "pending"}), "No se encontraron versiones")

        self.client.force_login(self.proposer)
        new = self.url("new_version", first.pk)
        response = self.client.post(new, self.proposal_data(self.client.get(new)) | {"variant": "Segunda variante"})
        self.assertEqual(response.status_code, 302)
        second = ExerciseEquivalenceVersion.objects.get(rule_id=first.rule_id, version=2)
        self.assertEqual(second.status, second.Status.PENDING)
        first.refresh_from_db()
        self.assertEqual(first.variant, "Variante bilateral")
        self.client.force_login(self.approver)
        self.assertContains(
            self.client.post(self.url("authorize", second.pk), {"reason": "Prematuro"}), "Revoca la versión autorizada",
        )

        self.client.force_login(self.revoker)
        revoke = self.url("revoke", first.pk)
        self.assertEqual(self.client.get(revoke).status_code, 405)
        self.assertContains(self.client.post(revoke, {"reason": " "}), "obligatorio")
        self.assertRedirects(self.client.post(revoke, {"reason": "Motivo expreso de revocación"}), self.url("detail", first.pk))
        self.assertEqual(self.client.post(revoke, {"reason": "Motivo expreso de revocación"}).status_code, 302)
        self.assertEqual(first.events.count(), 3)
        self.assertEqual(authorized_substitution_options(self.routine, self.slot, "PRINCIPIANTE", timezone.now()), [])
        detail = self.client.get(self.url("detail", first.pk))
        self.assertContains(detail, "Motivo expreso de autorización")
        self.assertContains(detail, "Motivo expreso de revocación")
        self.assertContains(detail, "Revocada")
