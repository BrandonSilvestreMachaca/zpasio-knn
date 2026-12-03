from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Permission
from django.core import signing
from django.core.exceptions import ValidationError
from django.template.loader import render_to_string
from django.test import Client, TestCase
from django.urls import reverse
from django.utils import timezone

from apps.assessments.models import PhysicalEvaluation
from apps.exercises.models import Exercise
from apps.profiles.models import Profile
from apps.routines.models import PersonalizedRoutinePlan, Routine, RoutineExercise, RoutineSession, UserRoutineAssignment
from apps.tracking.models import RoutineTracking, TrackingDecision

from .services.substitution_rule_store import load_authorized_rules
from .services.personalization import build_personalization_preview
from .services.personalized_plan import serialize_personalization_preview
from .services.equivalences import propose_equivalence
from .services.substitution_plans import (
    SubstitutionSelection,
    serialize_substitution_plan,
    validate_substitution_plan,
)
from .services.substitution_rules import AuthorizationStatus, SubstitutionRule
from .substitution_review import REVIEW_TOKEN_SALT


class SubstitutionPlanTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        user_model = get_user_model()
        cls.trainer = user_model.objects.create(username="trainer", role=user_model.Role.ENTRENADOR)
        client = user_model.objects.create(username="client", role=user_model.Role.USUARIO)
        cls.profile = Profile.objects.create(
            user=client, goal=Profile.Goal.MANTENIMIENTO,
            experience_level=Profile.ExperienceLevel.PRINCIPIANTE,
            available_days_per_week=2, session_time_available_minutes=45,
        )
        cls.routine = Routine.objects.create(name="Full Body", goal=cls.profile.goal)
        cls.block = RoutineSession.objects.create(routine=cls.routine, name="Bloque de prueba")
        cls.original = Exercise.objects.create(
            name="Original de prueba", muscle_group="PIERNAS", difficulty="INTERMEDIO",
        )
        cls.alternative = Exercise.objects.create(
            name="Alternativa de prueba", muscle_group="PIERNAS", difficulty="PRINCIPIANTE",
        )
        cls.retained = Exercise.objects.create(
            name="Ejercicio cronometrado", muscle_group="ABDOMEN", difficulty="PRINCIPIANTE",
        )
        cls.slot = RoutineExercise.objects.create(
            routine=cls.routine, session=cls.block, exercise=cls.original, order=1,
            sets=3, repetitions=10, rest_seconds=60,
        )
        RoutineExercise.objects.create(
            routine=cls.routine, session=cls.block, exercise=cls.retained, order=2,
            sets=2, duration_seconds=30, rest_seconds=40,
        )
        cls.selected_at = timezone.now()
        cls.rule = SubstitutionRule(
            rule_id="test-only", version=1, routine_id=cls.routine.pk, session_id=cls.block.pk,
            original_slot_id=cls.slot.pk, original_exercise_id=cls.original.pk,
            substitute_exercise_id=cls.alternative.pk, variant="Variante de prueba",
            preserved_function="Función de prueba", required_equipment=("equipo-prueba",),
            conditions=("condición-prueba",), technical_reason="Motivo de la regla de prueba",
            status=AuthorizationStatus.AUTHORIZED, authorized_by_id=cls.trainer.pk,
            authorized_at=(cls.selected_at - timedelta(days=1)).isoformat(),
            authorized_prescription=(3, 10, None, 60),
        )
        cls.selection = SubstitutionSelection(
            rule_id=cls.rule.rule_id, rule_version=cls.rule.version, slot_id=cls.slot.pk,
            original_exercise_id=cls.original.pk, substitute_exercise_id=cls.alternative.pk,
            confirmed_equipment=("equipo-prueba",), confirmed_conditions=("condición-prueba",),
            reason="Motivo de la selección de prueba",
        )

    def serialize(self, *selections):
        return serialize_substitution_plan(
            routine=self.routine, profile=self.profile, trainer=self.trainer,
            selections=selections, selected_at=self.selected_at,
        )

    def validate(self, content):
        validate_substitution_plan(content, routine=self.routine, profile=self.profile, trainer=self.trainer)

    def test_shipped_registry_is_empty_and_unknown_rule_is_rejected(self):
        self.assertEqual(load_authorized_rules(self.slot.pk), [])
        with self.assertRaisesMessage(ValidationError, "no existe o no está autorizada"):
            self.serialize(self.selection)

    def test_pending_revoked_ambiguous_and_stale_rules_are_rejected(self):
        for rules, error in (
            ((replace(self.rule, status=AuthorizationStatus.PENDING),), "no está autorizada"),
            ((replace(self.rule, status=AuthorizationStatus.REVOKED),), "no está autorizada"),
            ((self.rule, self.rule), "no está autorizada"),
            ((replace(self.rule, version=2),), "versión de la regla"),
            ((replace(self.rule, authorized_by_id=None),), "carece de los datos"),
        ):
            with self.subTest(rules=rules), patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=rules):
                with self.assertRaisesMessage(ValidationError, error):
                    self.serialize(self.selection)

    def test_direction_and_exact_context_are_required(self):
        for change in ("routine_id", "session_id", "original_slot_id"):
            rule = replace(self.rule, **{change: getattr(self.rule, change) + 1000})
            with self.subTest(change=change), patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(rule,)):
                with self.assertRaisesMessage(ValidationError, "rutina, sesión o puesto"):
                    self.serialize(self.selection)
        reverse = replace(
            self.selection, original_exercise_id=self.alternative.pk, substitute_exercise_id=self.original.pk,
        )
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(self.rule,)):
            with self.assertRaisesMessage(ValidationError, "dirección"):
                self.serialize(reverse)

    def test_inactive_or_higher_level_substitute_is_rejected(self):
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(self.rule,)):
            self.alternative.is_active = False
            self.alternative.save(update_fields=("is_active",))
            with self.assertRaisesMessage(ValidationError, "inactivo"):
                self.serialize(self.selection)
            self.alternative.is_active = True
            self.alternative.difficulty = Exercise.Difficulty.INTERMEDIO
            self.alternative.save(update_fields=("is_active", "difficulty"))
            with self.assertRaisesMessage(ValidationError, "nivel de experiencia"):
                self.serialize(self.selection)

    def test_equipment_conditions_and_explicit_selection_are_required(self):
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(self.rule,)):
            with self.assertRaisesMessage(ValidationError, "sustitución explícita"):
                self.serialize()
            for field, error in (("confirmed_equipment", "equipamiento"), ("confirmed_conditions", "condiciones")):
                with self.subTest(field=field), self.assertRaisesMessage(ValidationError, error):
                    self.serialize(replace(self.selection, **{field: ()}))

    def test_duplicate_slot_or_exercise_and_loss_of_coverage_are_rejected(self):
        duplicate_rule = replace(self.rule, substitute_exercise_id=self.retained.pk)
        duplicate = replace(self.selection, substitute_exercise_id=self.retained.pk)
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(duplicate_rule,)):
            with self.assertRaisesMessage(ValidationError, "más de una sustitución"):
                self.serialize(duplicate, duplicate)
            with self.assertRaisesMessage(ValidationError, "repite un ejercicio"):
                self.serialize(duplicate)
        self.alternative.muscle_group = Exercise.MuscleGroup.PECHO
        self.alternative.save(update_fields=("muscle_group",))
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(self.rule,)):
            with self.assertRaisesMessage(ValidationError, "cobertura muscular"):
                self.serialize(self.selection)

    def test_prescription_requires_valid_units_and_exact_authorized_values(self):
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(self.rule,)):
            self.slot.rest_seconds = 90
            self.slot.save(update_fields=("rest_seconds",))
            with self.assertRaisesMessage(ValidationError, "no coincide con la autorizada"):
                self.serialize(self.selection)
            self.slot.duration_seconds = 30
            self.slot.save(update_fields=("duration_seconds",))
            with self.assertRaisesMessage(ValidationError, "prescripción incompleta o incoherente"):
                self.serialize(self.selection)

    def test_v2_preserves_session_contract_and_revalidates_current_data(self):
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(self.rule,)):
            content = self.serialize(self.selection)
            self.validate(content)
            self.assertEqual(content["schema_version"], 2)
            self.assertEqual(content["context"]["routine_id"], self.routine.pk)
            self.assertEqual(content["selection"], {
                "trainer_id": self.trainer.pk, "selected_at": self.selected_at.isoformat(),
            })
            self.assertEqual(len(content["sessions"]), 2)
            substitution, = content["substitutions"]
            self.assertEqual(substitution["original"]["exercise_id"], self.original.pk)
            self.assertEqual(substitution["substitute"]["exercise_id"], self.alternative.pk)
            self.assertEqual(substitution["substitute"]["unit"], "repetitions")
            self.assertEqual(substitution["substitute"]["rest_seconds"], 60)
            self.assertEqual(substitution["variant"], self.rule.variant)
            self.assertEqual(substitution["authorized_by_id"], self.trainer.pk)
            self.assertEqual(content["sessions"][0]["exercises"][0], substitution["substitute"])
            self.assertEqual(content["sessions"][0]["exercises"][1]["unit"], "seconds")
            rendered = render_to_string("routines/personalized_plan_sessions.html", {"sessions": content["sessions"]})
            self.assertIn(self.alternative.name, rendered)
            self.assertNotIn(self.original.name, rendered)
            self.assertIn("30 segundos", rendered)

            tampered = deepcopy(content)
            tampered["sessions"][0]["exercises"][0]["sets"] = 4
            with self.assertRaisesMessage(ValidationError, "no coincide"):
                self.validate(tampered)
            self.alternative.is_active = False
            self.alternative.save(update_fields=("is_active",))
            with self.assertRaisesMessage(ValidationError, "inactivo"):
                self.validate(content)
        with self.assertRaisesMessage(ValidationError, "no está autorizada"):
            self.validate(content)

    def test_existing_v1_generator_keeps_its_schema_even_with_test_rule(self):
        self.profile.experience_level = Profile.ExperienceLevel.INTERMEDIO
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(self.rule,)):
            preview = build_personalization_preview(self.routine, self.profile)
            content = serialize_personalization_preview(
                preview, routine=self.routine, profile=self.profile, category="Full Body",
            )
        self.assertEqual(content["schema_version"], 1)
        self.assertNotIn("substitutions", content)
        self.assertEqual(content["sessions"][0]["exercises"][0]["exercise_id"], self.original.pk)
        with self.assertRaisesMessage(ValidationError, "esquema v2"):
            self.validate(content)

    def test_existing_renewal_copies_assigned_v2_even_without_current_rule(self):
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(self.rule,)):
            content = self.serialize(self.selection)
        client = self.profile.user
        evaluation = PhysicalEvaluation.objects.create(
            user=client, trainer=self.trainer, evaluation_type="SEGUIMIENTO",
        )
        assignment = UserRoutineAssignment.objects.create(
            user=client, trainer=self.trainer, routine=self.routine, start_date=date.today(),
            final_evaluation=evaluation,
        )
        plan = PersonalizedRoutinePlan.objects.create(
            client=client, trainer=self.trainer, base_routine=self.routine, assignment=assignment,
            content=content, status=PersonalizedRoutinePlan.Status.ASSIGNED,
            approved_by=self.trainer, approved_at=self.selected_at,
        )
        tracking = RoutineTracking.objects.create(
            assignment=assignment, user=client, trainer=self.trainer, start_date=assignment.start_date,
            status=RoutineTracking.Status.RUTINA_MANTENIDA,
        )
        TrackingDecision.objects.create(
            tracking=tracking, final_evaluation=evaluation, decision=TrackingDecision.Decision.MANTENER,
            decided_by=self.trainer, reason="Continuación de prueba", previous_routine=self.routine,
        )

        self.client.force_login(self.trainer)
        response = self.client.post(reverse("tracking:new_period", args=[tracking.pk]))
        renewed = PersonalizedRoutinePlan.objects.exclude(pk=plan.pk).get()
        self.assertEqual(response.status_code, 302)
        self.assertNotEqual(renewed.assignment_id, assignment.pk)
        self.assertEqual(renewed.content, content)
        self.assertEqual(renewed.approved_at, plan.approved_at)
        self.client.force_login(client)
        detail = self.client.get(reverse("routines:assignment_detail", args=[renewed.assignment_id]))
        self.assertContains(detail, self.alternative.name)

    def review_from_recommendation(self, adaptive="1"):
        self.client.force_login(self.trainer)
        url = reverse("recommendations:generate", args=[self.profile.user.username])
        with patch("apps.recommendations.views.recommend_routine", return_value={
            "success": True, "recommended_routine": "Full Body",
        }) as knn:
            response = self.client.get(url, {"adaptive": adaptive})
        self.assertEqual(knn.call_args.kwargs["force_adaptive"], adaptive == "1")
        review_url = reverse("recommendations:substitution_review", args=[self.profile.user.username])
        self.assertContains(response, "Revisar sustituciones de Full Body")
        self.assertContains(response, "Asignar rutina del catálogo")
        self.assertIsNone(response.context["preview_token"])
        token = response.context["substitution_review_token"]
        return f"{review_url}?token={token}", token

    def review_choices(self):
        slot = f"slot_{self.slot.pk}"
        return {slot: "test-only:1", f"{slot}_confirmed": "on", f"{slot}_reason": "Motivo de prueba"}

    def test_review_shows_exclusions_without_options_in_both_knn_modes(self):
        for adaptive in ("0", "1"):
            with self.subTest(adaptive=adaptive):
                url, token = self.review_from_recommendation(adaptive)
                response = self.client.get(url)
                self.assertContains(response, self.original.name)
                self.assertContains(response, self.retained.name)
                self.assertContains(response, "Sin alternativa autorizada")
                self.assertContains(response, "Dificultad fuera del nivel")
                self.assertContains(response, "requiere revisión para conservar los grupos")
                self.assertNotContains(response, self.alternative.name)
                self.assertNotContains(response, "<select")
                self.assertNotContains(response, "Guardar borrador para revisión")
                self.assertContains(self.client.post(url, self.review_choices()), "permanece bloqueada")
                old_save = reverse("recommendations:personalized_plan_save", args=[self.profile.user.username])
                self.assertEqual(self.client.post(old_save, {"preview_token": token}).status_code, 400)
        self.assertFalse(PersonalizedRoutinePlan.objects.exists())

    def test_review_checks_csrf_role_and_signed_context(self):
        url, token = self.review_from_recommendation()
        self.assertEqual(self.client.get(f"{url}alterado").status_code, 400)
        enforced = Client(enforce_csrf_checks=True)
        enforced.force_login(self.trainer)
        self.assertEqual(enforced.post(url, self.review_choices()).status_code, 403)
        user_model = get_user_model()
        other_client = user_model.objects.create(username="other-client", role=user_model.Role.USUARIO)
        other_url = reverse("recommendations:substitution_review", args=[other_client.username])
        self.assertEqual(self.client.get(other_url, {"token": token}).status_code, 400)
        wrong_category = signing.loads(token, salt=REVIEW_TOKEN_SALT)
        wrong_category["category"] = "Upper/Lower"
        self.assertEqual(self.client.get(url.split("?")[0], {
            "token": signing.dumps(wrong_category, salt=REVIEW_TOKEN_SALT),
        }).status_code, 400)
        other_trainer = user_model.objects.create(username="other-trainer", role=user_model.Role.ENTRENADOR)
        self.client.force_login(other_trainer)
        self.assertEqual(self.client.post(url, self.review_choices()).status_code, 400)
        self.client.force_login(self.profile.user)
        self.assertEqual(self.client.get(url).status_code, 403)
        self.assertEqual(self.client.post(url, self.review_choices()).status_code, 403)
        self.assertFalse(PersonalizedRoutinePlan.objects.exists())

    def test_review_is_not_offered_for_other_categories(self):
        Routine.objects.filter(pk=self.routine.pk).update(name="Upper / Lower")
        self.client.force_login(self.trainer)
        with patch("apps.recommendations.views.recommend_routine", return_value={
            "success": True, "recommended_routine": "Upper/Lower",
        }):
            response = self.client.get(reverse("recommendations:generate", args=[self.profile.user.username]))
        self.assertNotContains(response, "Revisar sustituciones de Full Body")
        self.assertContains(response, "Asignar rutina del catálogo")

    def test_review_saves_and_approves_only_current_authorized_selections(self):
        url, _ = self.review_from_recommendation()
        data = self.review_choices()
        with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(self.rule,)):
            self.assertContains(self.client.get(url), self.alternative.name)
            self.assertContains(self.client.get(url), "equipo-prueba")
            self.client.post(url, {**data, "exercise_id": self.retained.pk})
            self.client.post(url, {**data, f"slot_{self.slot.pk}": "test-only:999"})
            self.client.post(url, {**data, f"slot_{self.slot.pk}_confirmed": ""})
            with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(
                replace(self.rule, status=AuthorizationStatus.PENDING),
            )):
                self.assertContains(self.client.get(url), "Sin alternativa autorizada")
                self.assertContains(self.client.post(url, data), "permanece bloqueada")
            self.assertFalse(PersonalizedRoutinePlan.objects.exists())

            saved = self.client.post(url, data)
            draft = PersonalizedRoutinePlan.objects.get()
            review_url = reverse("recommendations:personalized_plan_detail", args=[draft.pk])
            self.assertRedirects(saved, review_url)
            self.assertContains(self.client.get(review_url), "Sustituciones seleccionadas")
            self.assertEqual(draft.content["schema_version"], 2)
            self.assertEqual(draft.content["selection"]["trainer_id"], self.trainer.pk)
            approved_url = reverse("recommendations:personalized_plan_assign", args=[draft.pk])
            approval = {
                "routine": self.routine.pk, "start_date": date.today().isoformat(),
                "status": UserRoutineAssignment.Status.ASIGNADA, "planned_sessions": 8, "completed_sessions": 0,
            }
            content = deepcopy(draft.content)
            draft.content["sessions"][0]["exercises"][0]["sets"] += 1
            draft.save(update_fields=("content",))
            self.assertContains(self.client.post(approved_url, approval), "no coincide con las reglas")
            self.assertFalse(UserRoutineAssignment.objects.exists())
            draft.content = content
            draft.save(update_fields=("content",))
            with patch("apps.recommendations.services.substitution_plans.load_authorized_rules", return_value=(
                replace(self.rule, status=AuthorizationStatus.REVOKED),
            )):
                self.assertContains(self.client.post(approved_url, approval), "no está autorizada")
                self.assertFalse(UserRoutineAssignment.objects.exists())
            self.assertEqual(self.client.post(approved_url, approval).status_code, 302)
            self.assertEqual(self.client.post(approved_url, approval).status_code, 302)
            self.assertEqual(UserRoutineAssignment.objects.count(), 1)
            draft.refresh_from_db()
            self.assertEqual(draft.status, PersonalizedRoutinePlan.Status.ASSIGNED)
            self.assertEqual(draft.content, content)
        self.client.force_login(self.profile.user)
        self.assertContains(
            self.client.get(reverse("routines:assignment_detail", args=[draft.assignment_id])),
            self.alternative.name,
        )

    def test_persisted_equivalence_lifecycle_reaches_review_and_preserves_approved_history(self):
        from uuid import uuid4

        self.trainer.user_permissions.add(*Permission.objects.filter(
            content_type__app_label="recommendations",
            codename__in=("propose_exercise_equivalence", "authorize_exercise_equivalence", "revoke_exercise_equivalence"),
        ))
        persisted = propose_equivalence(
            actor=self.trainer, rule_id=uuid4(), version=1, original_slot_id=self.slot.pk,
            substitute_id=self.alternative.pk, variant=self.rule.variant,
            preserved_function=self.rule.preserved_function, required_equipment=self.rule.required_equipment,
            conditions=self.rule.conditions, technical_reason=self.rule.technical_reason,
            prescription=self.rule.authorized_prescription,
        )
        url, _ = self.review_from_recommendation()
        self.assertContains(self.client.get(url), "Sin alternativa autorizada")
        field = f"slot_{self.slot.pk}"
        choices = self.review_choices() | {field: f"{persisted.rule_id}:1"}
        self.client.post(url, choices)
        self.assertFalse(PersonalizedRoutinePlan.objects.exists())

        authorize = reverse("recommendations:equivalence_authorize", args=[persisted.pk])
        self.assertEqual(self.client.post(authorize, {"reason": "Autorización ficticia"}).status_code, 302)
        self.assertContains(self.client.get(url), self.alternative.name)
        self.assertContains(self.client.get(url), "condición-prueba")
        self.client.post(url, choices | {f"{field}_confirmed": ""})
        self.assertFalse(PersonalizedRoutinePlan.objects.exists())
        self.assertEqual(self.client.post(url, choices).status_code, 302)
        approved = PersonalizedRoutinePlan.objects.get()
        self.assertEqual(self.client.post(url, choices).status_code, 302)
        pending = PersonalizedRoutinePlan.objects.exclude(pk=approved.pk).get()
        content = deepcopy(approved.content)
        self.assertEqual(content["substitutions"][0]["rule_id"], str(persisted.rule_id))
        self.assertEqual(content["substitutions"][0]["rule_version"], 1)
        self.assertEqual(content["substitutions"][0]["confirmed_conditions"], ["condición-prueba"])
        approval = {
            "routine": self.routine.pk, "start_date": date.today().isoformat(),
            "status": UserRoutineAssignment.Status.ASIGNADA, "planned_sessions": 8, "completed_sessions": 0,
        }
        approved_url = reverse("recommendations:personalized_plan_assign", args=[approved.pk])
        self.assertEqual(self.client.post(approved_url, approval).status_code, 302)
        approved.refresh_from_db()
        self.assertEqual(approved.content, content)

        revoke = reverse("recommendations:equivalence_revoke", args=[persisted.pk])
        self.assertEqual(self.client.post(revoke, {"reason": "Revocación ficticia"}).status_code, 302)
        self.assertContains(self.client.get(url), "Sin alternativa autorizada")
        self.assertContains(self.client.post(url, choices), "permanece bloqueada")
        self.assertEqual(PersonalizedRoutinePlan.objects.count(), 2)
        pending_url = reverse("recommendations:personalized_plan_assign", args=[pending.pk])
        self.assertContains(self.client.post(pending_url, approval), "no está autorizada")
        pending.refresh_from_db()
        self.assertEqual(pending.status, PersonalizedRoutinePlan.Status.DRAFT)
        self.assertEqual(UserRoutineAssignment.objects.count(), 1)

        client = self.profile.user
        evaluation = PhysicalEvaluation.objects.create(user=client, trainer=self.trainer, evaluation_type="SEGUIMIENTO")
        tracking = RoutineTracking.objects.create(
            assignment=approved.assignment, user=client, trainer=self.trainer,
            start_date=approved.assignment.start_date, status=RoutineTracking.Status.RUTINA_MANTENIDA,
        )
        TrackingDecision.objects.create(
            tracking=tracking, final_evaluation=evaluation, decision=TrackingDecision.Decision.MANTENER,
            decided_by=self.trainer, reason="Continuación de prueba", previous_routine=self.routine,
        )
        self.assertEqual(self.client.post(reverse("tracking:new_period", args=[tracking.pk])).status_code, 302)
        renewed = PersonalizedRoutinePlan.objects.exclude(pk__in=[approved.pk, pending.pk]).get()
        self.assertEqual(renewed.content, content)
        self.assertEqual(renewed.approved_at, approved.approved_at)
        self.client.force_login(client)
        for plan in (approved, renewed):
            detail = self.client.get(reverse("routines:assignment_detail", args=[plan.assignment_id]))
            self.assertContains(detail, self.alternative.name)
            self.assertEqual(detail.context["assigned_plan"].content, content)
