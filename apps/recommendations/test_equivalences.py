from unittest.mock import patch
from uuid import uuid4

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Permission
from django.core.exceptions import PermissionDenied, ValidationError
from django.db import IntegrityError, transaction
from django.test import TestCase
from django.utils import timezone

from apps.exercises.models import Exercise
from apps.routines.models import Routine, RoutineExercise, RoutineSession

from .models import ExerciseEquivalenceEvent, ExerciseEquivalenceVersion
from .services.equivalences import authorize_equivalence, propose_equivalence, revoke_equivalence
from .services.substitution_rule_store import load_authorized_rules


class ExerciseEquivalenceTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        user_model = get_user_model()
        cls.proposer = user_model.objects.create(username="proposer", role="ENTRENADOR")
        cls.reviewer = user_model.objects.create(username="reviewer", role="ENTRENADOR")
        cls.client_user = user_model.objects.create(username="athlete", role="USUARIO")
        cls.proposer.user_permissions.add(Permission.objects.get(codename="propose_exercise_equivalence"))
        cls.reviewer.user_permissions.add(*Permission.objects.filter(
            codename__in=("authorize_exercise_equivalence", "revoke_exercise_equivalence"),
        ))
        cls.client_user.user_permissions.add(*cls.reviewer.user_permissions.all())
        cls.routine = Routine.objects.create(name="Full Body", goal="MANTENIMIENTO")
        cls.session = RoutineSession.objects.create(routine=cls.routine, name="Cuerpo completo")
        cls.original = Exercise.objects.create(name="Original", muscle_group="PIERNAS", difficulty="INTERMEDIO")
        cls.substitute = Exercise.objects.create(name="Sustituto", muscle_group="PIERNAS", difficulty="PRINCIPIANTE")
        cls.slot = RoutineExercise.objects.create(
            routine=cls.routine, session=cls.session, exercise=cls.original, sets=3, repetitions=10, rest_seconds=90,
        )

    def setUp(self):
        self.fields = {
            "actor": self.proposer,
            "rule_id": uuid4(),
            "version": 1,
            "original_slot_id": self.slot.pk,
            "substitute_id": self.substitute.pk,
            "variant": "Variante de prueba",
            "preserved_function": "Función de prueba",
            "required_equipment": ["Equipo de prueba"],
            "conditions": ["Condición de prueba"],
            "technical_reason": "Justificación de prueba",
            "prescription": (3, 10, None, 90),
        }

    def propose(self, **overrides):
        return propose_equivalence(**(self.fields | overrides))

    def authorize(self, version):
        return authorize_equivalence(actor=self.reviewer, version_id=version.pk)

    def revoke(self, version, reason="Motivo documentado"):
        return revoke_equivalence(actor=self.reviewer, version_id=version.pk, reason=reason)

    def test_proposal_is_pending_and_retries_do_not_duplicate_audit(self):
        proposal = self.propose()
        self.assertEqual(proposal.status, ExerciseEquivalenceVersion.Status.PENDING)
        self.assertIsNone(proposal.authorized_by)
        self.assertEqual(proposal.original_slot.session, self.session)
        self.assertEqual(proposal.authorized_prescription, (3, 10, None, 90))
        self.assertEqual(self.propose().pk, proposal.pk)
        event = proposal.events.get()
        self.assertEqual((event.action, event.from_status, event.to_status), ("propose", "", "pending"))
        self.assertEqual(event.actor, self.proposer)
        self.assertEqual(event.context["original_exercise_id"], self.original.pk)
        with self.assertRaisesMessage(ValidationError, "otra propuesta"):
            self.propose(variant="Variante diferente")
        self.assertEqual(load_authorized_rules(self.slot.pk), [])

    def test_database_enforces_rule_version_and_single_authorization(self):
        first = self.authorize(self.propose())
        second = self.propose(version=2)
        duplicate = ExerciseEquivalenceVersion.objects.get(pk=second.pk)
        duplicate.pk = None
        with self.assertRaises(IntegrityError), transaction.atomic():
            duplicate._persist(force_insert=True)
        second.status = second.Status.AUTHORIZED
        second.authorized_by = self.reviewer
        second.authorized_at = timezone.now()
        with self.assertRaises(IntegrityError), transaction.atomic():
            second._persist(update_fields=("status", "authorized_by", "authorized_at"))
        self.assertEqual(ExerciseEquivalenceVersion.objects.get(status="authorized"), first)

    def test_authorization_and_revocation_require_active_trainer_and_permission(self):
        proposal = self.propose()
        for actor in (self.proposer, self.client_user):
            with self.assertRaises(PermissionDenied):
                authorize_equivalence(actor=actor, version_id=proposal.pk)
        with self.assertRaises(PermissionDenied):
            self.propose(actor=self.reviewer)
        self.reviewer.is_active = False
        self.reviewer.save(update_fields=("is_active",))
        with self.assertRaises(PermissionDenied):
            self.authorize(proposal)
        self.reviewer.is_active = True
        self.reviewer.save(update_fields=("is_active",))
        self.authorize(proposal)
        with self.assertRaises(PermissionDenied):
            revoke_equivalence(actor=self.proposer, version_id=proposal.pk, reason="Motivo")

    def test_state_transitions_are_explicit_and_idempotent(self):
        proposal = self.propose()
        with self.assertRaisesMessage(ValidationError, "autorizada"):
            self.revoke(proposal)
        authorized = self.authorize(proposal)
        self.assertEqual(self.authorize(proposal).authorized_at, authorized.authorized_at)
        with self.assertRaisesMessage(ValidationError, "motivo de revocación"):
            self.revoke(authorized, " ")
        revoked = self.revoke(authorized)
        self.assertEqual(self.revoke(authorized).revoked_at, revoked.revoked_at)
        self.assertEqual(revoked.authorized_at, authorized.authorized_at)
        self.assertEqual(revoked.revoked_by, self.reviewer)
        with self.assertRaisesMessage(ValidationError, "pendiente"):
            self.authorize(revoked)
        with self.assertRaisesMessage(ValidationError, "autorizada"):
            self.revoke(revoked, "Motivo diferente")
        self.assertEqual(list(proposal.events.values_list("action", "from_status", "to_status")), [
            ("propose", "", "pending"), ("authorize", "pending", "authorized"), ("revoke", "authorized", "revoked"),
        ])
        self.assertEqual(proposal.events.get(action="revoke").reason, "Motivo documentado")

    def test_newer_version_requires_revocation_and_preserves_direction(self):
        first = self.authorize(self.propose())
        second = self.propose(version=2, variant="Segunda variante")
        with self.assertRaisesMessage(ValidationError, "Revoca"):
            self.authorize(second)
        with self.assertRaisesMessage(ValidationError, "conserva la dirección"):
            self.propose(version=3, substitute_id=self.original.pk)
        self.revoke(first)
        self.assertEqual(self.authorize(second).status, second.Status.AUTHORIZED)
        old_pending = self.propose(version=3)
        self.propose(version=4)
        self.revoke(second)
        with self.assertRaisesMessage(ValidationError, "más reciente"):
            self.authorize(old_pending)

    def test_regular_model_and_bulk_writes_cannot_change_versions_or_events(self):
        pending = self.propose()
        pending.status = pending.Status.AUTHORIZED
        with self.assertRaisesMessage(ValidationError, "servicio de equivalencias"):
            pending.save()
        authorized = self.authorize(pending)
        authorized.variant = "Cambio técnico"
        event = authorized.events.get(action="authorize")
        for operation in (
            lambda: authorized.save(update_fields=("variant",)),
            lambda: ExerciseEquivalenceVersion.objects.filter(pk=authorized.pk).update(variant="Cambio"),
            lambda: ExerciseEquivalenceVersion.objects.bulk_update([authorized], ("variant",)),
            lambda: ExerciseEquivalenceEvent.objects.filter(pk=event.pk).update(reason="Cambio"),
            event.delete,
            authorized.events.all().delete,
        ):
            with self.assertRaises(ValidationError):
                operation()
        authorized.refresh_from_db()
        self.assertEqual(authorized.variant, self.fields["variant"])
        self.assertEqual(authorized.events.count(), 2)

    def test_full_body_context_distinct_substitute_and_exact_prescription_are_required(self):
        for overrides, message in (
            ({"prescription": (3, 8, None, 90)}, "coincidir exactamente"),
            ({"prescription": (3, 10, 30, 90)}, "exercise_equivalence_valid_prescription"),
            ({"substitute_id": self.original.pk}, "diferente del original"),
            ({"variant": " "}, "variante"),
            ({"required_equipment": None}, "equipamiento"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesMessage(ValidationError, message):
                self.propose(**overrides)
        Routine.objects.filter(pk=self.routine.pk).update(name="Upper / Lower")
        with self.assertRaisesMessage(ValidationError, "Full Body activa"):
            self.propose()

    def test_authorization_revalidates_catalog_and_keeps_proposed_context(self):
        proposal = self.propose()
        Exercise.objects.filter(pk=self.substitute.pk).update(is_active=False)
        with self.assertRaisesMessage(ValidationError, "debe estar activo"):
            self.authorize(proposal)
        Exercise.objects.filter(pk=self.substitute.pk).update(is_active=True)
        RoutineExercise.objects.filter(pk=self.slot.pk).update(rest_seconds=60)
        with self.assertRaisesMessage(ValidationError, "coincidir exactamente"):
            self.authorize(proposal)
        other = Exercise.objects.create(name="Otro original", muscle_group="PIERNAS", difficulty="INTERMEDIO")
        RoutineExercise.objects.filter(pk=self.slot.pk).update(rest_seconds=90, exercise=other)
        with self.assertRaisesMessage(ValidationError, "cambió desde la propuesta"):
            self.authorize(proposal)
        self.assertEqual(proposal.events.count(), 1)

    def test_failed_audit_rolls_back_each_transition(self):
        with patch("apps.recommendations.services.equivalences._record_event", side_effect=RuntimeError("fallo de prueba")):
            with self.assertRaisesMessage(RuntimeError, "fallo de prueba"):
                self.propose()
        self.assertFalse(ExerciseEquivalenceVersion.objects.exists())
        version = self.propose()
        with patch("apps.recommendations.services.equivalences._record_event", side_effect=RuntimeError("fallo de prueba")):
            with self.assertRaisesMessage(RuntimeError, "fallo de prueba"):
                self.authorize(version)
        version.refresh_from_db()
        self.assertEqual(version.status, version.Status.PENDING)
        self.assertEqual(version.events.count(), 1)
        self.authorize(version)
        with patch("apps.recommendations.services.equivalences._record_event", side_effect=RuntimeError("fallo de prueba")):
            with self.assertRaisesMessage(RuntimeError, "fallo de prueba"):
                self.revoke(version)
        version.refresh_from_db()
        self.assertEqual(version.status, version.Status.AUTHORIZED)
        self.assertEqual(version.events.count(), 2)
