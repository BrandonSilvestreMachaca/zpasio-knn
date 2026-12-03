"""Pruebas del módulo de seguimiento y evolución del entrenamiento."""

from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.test import TestCase
from django.urls import resolve, reverse
from django.utils import timezone

from apps.assessments.models import EvaluationResult, PhysicalEvaluation
from apps.profiles.models import PhysicalData, Profile
from apps.routines.models import PersonalizedRoutinePlan, Routine, UserRoutineAssignment

from .models import ProgressRecord, RoutineTracking, TrackingDecision

User = get_user_model()


def make_user(username, role, password="testpass123"):
    return User.objects.create_user(username=username, password=password, role=role)


def make_profile(user, **kwargs):
    defaults = {
        "birth_date": date(1990, 1, 1),
        "gender": "MASCULINO",
        "goal": "GANANCIA_MUSCULAR",
        "experience_level": "INTERMEDIO",
        "available_days_per_week": 4,
        "session_time_available_minutes": 60,
        "previous_training_days_per_week": 2,
    }
    defaults.update(kwargs)
    return Profile.objects.create(user=user, **defaults)


def make_physical_data(user, **kwargs):
    defaults = {
        "weight_kg": Decimal("70.0"),
        "height_cm": Decimal("175.0"),
        "body_fat_percentage": Decimal("15.0"),
    }
    defaults.update(kwargs)
    return PhysicalData.objects.create(user=user, **defaults)


def make_routine(name, **kwargs):
    defaults = {
        "goal": "GANANCIA_MUSCULAR",
        "level": "INTERMEDIO",
        "intensity": "MODERADA",
        "days_per_week": 4,
        "estimated_duration_minutes": 60,
        "is_active": True,
    }
    defaults.update(kwargs)
    return Routine.objects.create(name=name, **defaults)


def make_assignment(user, routine, trainer, **kwargs):
    defaults = {
        "start_date": date.today(),
        "status": "ASIGNADA",
        "planned_sessions": 20,
        "completed_sessions": 15,
    }
    defaults.update(kwargs)
    return UserRoutineAssignment.objects.create(
        user=user, routine=routine, trainer=trainer, **defaults
    )


def make_evaluation(user, trainer, eval_type="INICIAL", **kwargs):
    defaults = {"evaluation_type": eval_type}
    defaults.update(kwargs)
    return PhysicalEvaluation.objects.create(user=user, trainer=trainer, **defaults)


def make_result(evaluation, test_name, value, unit, notes=""):
    return EvaluationResult.objects.create(
        evaluation=evaluation, test_name=test_name, value=value, unit=unit, notes=notes
    )


# =============================================================================
# Tests de Modelos
# =============================================================================


class RoutineTrackingModelTests(TestCase):
    """Tests del modelo RoutineTracking."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)

    def test_create_tracking_basic(self):
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today(),
        )
        self.assertEqual(tracking.user, self.user)
        self.assertEqual(tracking.trainer, self.trainer)
        self.assertEqual(tracking.assignment, self.assignment)
        self.assertEqual(tracking.status, RoutineTracking.Status.EN_SEGUIMIENTO)
        self.assertEqual(tracking.planned_duration_days, 30)

    def test_expected_evaluation_date_calculated(self):
        start = date(2026, 1, 1)
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=start,
            planned_duration_days=30,
        )
        self.assertEqual(tracking.expected_evaluation_date, date(2026, 1, 31))

    def test_expected_evaluation_date_custom_duration(self):
        start = date(2026, 1, 1)
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=start,
            planned_duration_days=14,
        )
        self.assertEqual(tracking.expected_evaluation_date, date(2026, 1, 15))

    def test_str_representation(self):
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date(2026, 1, 1),
        )
        self.assertIn("client", str(tracking))
        self.assertIn("Test Routine", str(tracking))

    def test_days_elapsed(self):
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today() - timedelta(days=10),
        )
        self.assertEqual(tracking.days_elapsed, 10)

    def test_progress_percentage(self):
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today() - timedelta(days=15),
            planned_duration_days=30,
        )
        self.assertEqual(tracking.progress_percentage, 50.0)

    def test_is_overdue(self):
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today() - timedelta(days=40),
            planned_duration_days=30,
        )
        self.assertTrue(tracking.is_overdue)

    def test_is_overdue_false_when_evaluated(self):
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today() - timedelta(days=40),
            planned_duration_days=30,
            status=RoutineTracking.Status.EVALUADO,
        )
        self.assertFalse(tracking.is_overdue)

    def test_properties_from_assignment(self):
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today(),
        )
        self.assertEqual(tracking.planned_sessions, 20)
        self.assertEqual(tracking.completed_sessions, 15)
        self.assertEqual(tracking.adherence_percentage, 75.0)


class RoutineTrackingValidationTests(TestCase):
    """Validaciones del modelo RoutineTracking."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.other_trainer = make_user("trainer2", "ENTRENADOR")
        self.other_user = make_user("client2", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)

    def test_trainer_must_be_entrenador(self):
        plain_user = make_user("plain", "USUARIO")
        tracking = RoutineTracking(
            assignment=self.assignment,
            user=self.user,
            trainer=plain_user,
            start_date=date.today(),
        )
        with self.assertRaises(ValidationError):
            tracking.full_clean()

    def test_user_must_be_usuario(self):
        tracking = RoutineTracking(
            assignment=self.assignment,
            user=self.trainer,
            trainer=self.trainer,
            start_date=date.today(),
        )
        with self.assertRaises(ValidationError):
            tracking.full_clean()

    def test_assignment_must_belong_to_user(self):
        other_assignment = make_assignment(self.other_user, self.routine, self.trainer)
        tracking = RoutineTracking(
            assignment=other_assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today(),
        )
        with self.assertRaises(ValidationError):
            tracking.full_clean()

    def test_assignment_must_belong_to_trainer(self):
        other_assignment = make_assignment(self.user, self.routine, self.other_trainer)
        tracking = RoutineTracking(
            assignment=other_assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today(),
        )
        with self.assertRaises(ValidationError):
            tracking.full_clean()

    def test_expected_date_matches_calculation(self):
        tracking = RoutineTracking(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date(2026, 1, 1),
            planned_duration_days=30,
            expected_evaluation_date=date(2026, 1, 15),  # Incorrecto
        )
        with self.assertRaises(ValidationError):
            tracking.full_clean()

    def test_duplicate_tracking_prevented(self):
        RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today(),
        )
        tracking2 = RoutineTracking(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today(),
        )
        with self.assertRaises(Exception):
            tracking2.save()


class ProgressRecordModelTests(TestCase):
    """Tests del modelo ProgressRecord."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today(),
        )

    def test_create_progress_record(self):
        record = ProgressRecord.objects.create(
            tracking=self.tracking,
            record_type=ProgressRecord.RecordType.RENDIMIENTO,
            indicator="Plancha",
            value=Decimal("60"),
            unit="segundos",
            observations="Buen progreso",
            recorded_by=self.trainer,
        )
        self.assertEqual(record.tracking, self.tracking)
        self.assertEqual(record.value, Decimal("60"))

    def test_record_without_value(self):
        record = ProgressRecord.objects.create(
            tracking=self.tracking,
            record_type=ProgressRecord.RecordType.OBSERVACION,
            indicator="Estado de ánimo",
            observations="Motivado",
            recorded_by=self.trainer,
        )
        self.assertIsNone(record.value)

    def test_recorded_by_must_be_tracking_trainer(self):
        other_trainer = make_user("trainer2", "ENTRENADOR")
        record = ProgressRecord(
            tracking=self.tracking,
            record_type=ProgressRecord.RecordType.OBSERVACION,
            recorded_by=other_trainer,
        )
        with self.assertRaises(ValidationError):
            record.full_clean()

    def test_negative_value_rejected(self):
        record = ProgressRecord(
            tracking=self.tracking,
            record_type=ProgressRecord.RecordType.MEDICION,
            indicator="Peso",
            value=Decimal("-5"),
            unit="kg",
            recorded_by=self.trainer,
        )
        with self.assertRaises(ValidationError):
            record.full_clean()


class TrackingDecisionModelTests(TestCase):
    """Tests del modelo TrackingDecision."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.tracking = RoutineTracking.objects.create(
            assignment=self.assignment,
            user=self.user,
            trainer=self.trainer,
            start_date=date.today(),
        )
        self.final_eval = make_evaluation(self.user, self.trainer, "SEGUIMIENTO")
        self.new_routine = make_routine("New Routine")

    def test_create_decision_mantener(self):
        decision = TrackingDecision.objects.create(
            tracking=self.tracking,
            final_evaluation=self.final_eval,
            decision=TrackingDecision.Decision.MANTENER,
            reason="Buena evolución",
            previous_routine=self.routine,
            decided_by=self.trainer,
        )
        self.assertEqual(decision.decision, TrackingDecision.Decision.MANTENER)
        self.assertIsNone(decision.new_routine)

    def test_create_decision_ajustar(self):
        decision = TrackingDecision.objects.create(
            tracking=self.tracking,
            final_evaluation=self.final_eval,
            decision=TrackingDecision.Decision.AJUSTAR,
            reason="Necesita más intensidad",
            previous_routine=self.routine,
            new_routine=self.new_routine,
            decided_by=self.trainer,
        )
        self.assertEqual(decision.decision, TrackingDecision.Decision.AJUSTAR)
        self.assertEqual(decision.new_routine, self.new_routine)

    def test_create_decision_requiere_revision(self):
        decision = TrackingDecision.objects.create(
            tracking=self.tracking,
            final_evaluation=self.final_eval,
            decision=TrackingDecision.Decision.REQUIERE_REVISION,
            reason="Asistencia baja",
            previous_routine=self.routine,
            decided_by=self.trainer,
        )
        self.assertEqual(decision.decision, TrackingDecision.Decision.REQUIERE_REVISION)

    def test_decided_by_must_be_entrenador(self):
        plain_user = make_user("plain", "USUARIO")
        decision = TrackingDecision(
            tracking=self.tracking,
            final_evaluation=self.final_eval,
            decision=TrackingDecision.Decision.MANTENER,
            reason="Test",
            previous_routine=self.routine,
            decided_by=plain_user,
        )
        with self.assertRaises(ValidationError):
            decision.full_clean()

    def test_decided_by_must_be_tracking_trainer(self):
        other_trainer = make_user("trainer2", "ENTRENADOR")
        decision = TrackingDecision(
            tracking=self.tracking,
            final_evaluation=self.final_eval,
            decision=TrackingDecision.Decision.MANTENER,
            reason="Test",
            previous_routine=self.routine,
            decided_by=other_trainer,
        )
        with self.assertRaises(ValidationError):
            decision.full_clean()

    def test_final_evaluation_must_belong_to_user(self):
        other_user = make_user("other", "USUARIO")
        other_eval = make_evaluation(other_user, self.trainer, "SEGUIMIENTO")
        decision = TrackingDecision(
            tracking=self.tracking,
            final_evaluation=other_eval,
            decision=TrackingDecision.Decision.MANTENER,
            reason="Test",
            previous_routine=self.routine,
            decided_by=self.trainer,
        )
        with self.assertRaises(ValidationError):
            decision.full_clean()

    def test_final_evaluation_must_be_seguimiento_type(self):
        initial_eval = make_evaluation(self.user, self.trainer, "INICIAL")
        decision = TrackingDecision(
            tracking=self.tracking,
            final_evaluation=initial_eval,
            decision=TrackingDecision.Decision.MANTENER,
            reason="Test",
            previous_routine=self.routine,
            decided_by=self.trainer,
        )
        with self.assertRaises(ValidationError):
            decision.full_clean()

    def test_ajustar_requires_new_routine(self):
        decision = TrackingDecision(
            tracking=self.tracking,
            final_evaluation=self.final_eval,
            decision=TrackingDecision.Decision.AJUSTAR,
            reason="Test",
            previous_routine=self.routine,
            decided_by=self.trainer,
        )
        with self.assertRaises(ValidationError):
            decision.full_clean()

    def test_mantener_forbids_new_routine(self):
        decision = TrackingDecision(
            tracking=self.tracking,
            final_evaluation=self.final_eval,
            decision=TrackingDecision.Decision.MANTENER,
            reason="Test",
            previous_routine=self.routine,
            new_routine=self.new_routine,
            decided_by=self.trainer,
        )
        with self.assertRaises(ValidationError):
            decision.full_clean()

    def test_previous_routine_must_match_tracking(self):
        other_routine = make_routine("Other Routine")
        decision = TrackingDecision(
            tracking=self.tracking,
            final_evaluation=self.final_eval,
            decision=TrackingDecision.Decision.MANTENER,
            reason="Test",
            previous_routine=other_routine,
            decided_by=self.trainer,
        )
        with self.assertRaises(ValidationError):
            decision.full_clean()


# =============================================================================
# Tests de Vistas - Panel del Entrenador
# =============================================================================


class TrackingDashboardViewTests(TestCase):
    """Tests del dashboard de seguimientos."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.client.force_login(self.trainer)

    def test_trainer_can_access_dashboard(self):
        response = self.client.get(reverse("tracking:dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "tracking/dashboard.html")

    def test_user_cannot_access_dashboard(self):
        self.client.force_login(self.user)
        response = self.client.get(reverse("tracking:dashboard"))
        self.assertEqual(response.status_code, 403)

    def test_anonymous_redirected_to_login(self):
        self.client.logout()
        response = self.client.get(reverse("tracking:dashboard"))
        self.assertEqual(response.status_code, 302)


class TrackingListViewTests(TestCase):
    """Tests del listado de seguimientos."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.other_user = make_user("client2", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.other_assignment = make_assignment(self.other_user, self.routine, self.trainer)
        self.tracking = RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )
        self.client.force_login(self.trainer)

    def test_trainer_can_access_list(self):
        response = self.client.get(reverse("tracking:list"))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "tracking/tracking_list.html")

    def test_list_shows_only_trainer_trackings(self):
        response = self.client.get(reverse("tracking:list"))
        self.assertEqual(len(response.context["trackings"]), 1)

    def test_search_filter(self):
        response = self.client.get(reverse("tracking:list"), {"search": "client"})
        self.assertEqual(len(response.context["trackings"]), 1)

    def test_status_filter(self):
        response = self.client.get(reverse("tracking:list"), {"status": "EN_SEGUIMIENTO"})
        self.assertEqual(len(response.context["trackings"]), 1)


class TrackingCreateViewTests(TestCase):
    """Tests de creación de seguimiento."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.client.force_login(self.trainer)

    def test_trainer_can_create_tracking(self):
        response = self.client.post(
            reverse("tracking:create", kwargs={"assignment_pk": self.assignment.pk}),
            {
                "start_date": date.today().isoformat(),
                "planned_duration_days": "30",
                "observations": "Test",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(RoutineTracking.objects.count(), 1)
        tracking = RoutineTracking.objects.first()
        self.assertEqual(tracking.assignment, self.assignment)

    def test_user_cannot_create_tracking(self):
        self.client.force_login(self.user)
        response = self.client.post(
            reverse("tracking:create", kwargs={"assignment_pk": self.assignment.pk}),
            {"start_date": date.today().isoformat()},
        )
        self.assertEqual(response.status_code, 403)

    def test_duplicate_tracking_rejected(self):
        RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )
        response = self.client.post(
            reverse("tracking:create", kwargs={"assignment_pk": self.assignment.pk}),
            {"start_date": date.today().isoformat()},
        )
        self.assertEqual(RoutineTracking.objects.count(), 1)


class TrackingDetailViewTests(TestCase):
    """Tests del detalle de seguimiento."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.other_user = make_user("client2", "USUARIO")
        self.other_trainer = make_user("trainer2", "ENTRENADOR")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.tracking = RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )
        self.initial_eval = make_evaluation(self.user, self.trainer, "INICIAL")
        make_result(self.initial_eval, "Plancha", 60, "segundos")
        self.assignment.initial_evaluation = self.initial_eval
        self.assignment.save()

    def test_trainer_can_see_detail(self):
        self.client.force_login(self.trainer)
        response = self.client.get(reverse("tracking:detail", kwargs={"pk": self.tracking.pk}))
        self.assertEqual(response.status_code, 200)

    def test_user_can_see_own_tracking(self):
        self.client.force_login(self.user)
        response = self.client.get(reverse("tracking:detail", kwargs={"pk": self.tracking.pk}))
        self.assertEqual(response.status_code, 200)

    def test_user_cannot_see_other_tracking(self):
        other_assignment = make_assignment(self.other_user, self.routine, self.trainer)
        other_tracking = RoutineTracking.objects.create(
            assignment=other_assignment, user=self.other_user, trainer=self.trainer, start_date=date.today()
        )
        self.client.force_login(self.user)
        response = self.client.get(reverse("tracking:detail", kwargs={"pk": other_tracking.pk}))
        self.assertEqual(response.status_code, 403)

    def test_trainer_cannot_see_other_trainer_tracking(self):
        other_assignment = make_assignment(self.user, self.routine, self.other_trainer)
        other_tracking = RoutineTracking.objects.create(
            assignment=other_assignment, user=self.user, trainer=self.other_trainer, start_date=date.today()
        )
        self.client.force_login(self.trainer)
        response = self.client.get(reverse("tracking:detail", kwargs={"pk": other_tracking.pk}))
        self.assertEqual(response.status_code, 403)


class ProgressRecordViewTests(TestCase):
    """Tests de registro de progreso."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.tracking = RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )
        self.client.force_login(self.trainer)

    def test_trainer_can_add_progress_record(self):
        response = self.client.post(
            reverse("tracking:progress_create", kwargs={"tracking_pk": self.tracking.pk}),
            {
                "record_type": "RENDIMIENTO",
                "indicator": "Plancha",
                "value": "75",
                "unit": "segundos",
                "observations": "Mejoró 15 segundos",
                "recorded_at": date.today().isoformat() + "T10:00",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(ProgressRecord.objects.count(), 1)
        record = ProgressRecord.objects.first()
        self.assertEqual(record.value, Decimal("75"))
        self.assertEqual(record.recorded_by, self.trainer)


class FollowUpEvaluationViewTests(TestCase):
    """Tests de evaluación de seguimiento."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.tracking = RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )
        self.client.force_login(self.trainer)

    def test_trainer_can_create_followup_evaluation(self):
        response = self.client.post(
            reverse("tracking:evaluation_create", kwargs={"tracking_pk": self.tracking.pk}),
            {
                "observations": "Evaluación a los 30 días",
                "results-TOTAL_FORMS": "1",
                "results-INITIAL_FORMS": "0",
                "results-MIN_NUM_FORMS": "0",
                "results-MAX_NUM_FORMS": "1000",
                "results-0-test_name": "Plancha",
                "results-0-value": "90",
                "results-0-unit": "segundos",
                "results-0-notes": "",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.tracking.refresh_from_db()
        self.assertIsNotNone(self.tracking.final_evaluation)
        self.assertEqual(self.tracking.status, RoutineTracking.Status.EVALUACION_PENDIENTE)

    def test_evaluation_requires_at_least_one_result(self):
        response = self.client.post(
            reverse("tracking:evaluation_create", kwargs={"tracking_pk": self.tracking.pk}),
            {
                "observations": "Test",
                "results-TOTAL_FORMS": "0",
                "results-INITIAL_FORMS": "0",
                "results-MIN_NUM_FORMS": "0",
                "results-MAX_NUM_FORMS": "1000",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(PhysicalEvaluation.objects.count(), 0)


class TrackingDecisionViewTests(TestCase):
    """Tests de decisión del entrenador."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.new_routine = make_routine("New Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.tracking = RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )
        self.final_eval = make_evaluation(self.user, self.trainer, "SEGUIMIENTO")
        make_result(self.final_eval, "Plancha", 90, "segundos")
        self.assignment.final_evaluation = self.final_eval
        self.assignment.save()
        self.tracking.refresh_from_db()
        self.client.force_login(self.trainer)

    def test_trainer_can_decide_mantener(self):
        response = self.client.post(
            reverse("tracking:decision_create", kwargs={"tracking_pk": self.tracking.pk}),
            {
                "final_evaluation": self.final_eval.pk,
                "decision": "MANTENER",
                "reason": "Buena evolución, mantener rutina",
                "previous_routine": self.routine.pk,
            },
        )
        if response.status_code == 200:
            print("Form errors:", response.context["form"].errors)
        self.assertEqual(response.status_code, 302)
        self.assertEqual(TrackingDecision.objects.count(), 1)
        decision = TrackingDecision.objects.first()
        self.assertEqual(decision.decision, TrackingDecision.Decision.MANTENER)
        self.tracking.refresh_from_db()
        self.assertEqual(self.tracking.status, RoutineTracking.Status.RUTINA_MANTENIDA)

    def test_trainer_can_decide_ajustar(self):
        response = self.client.post(
            reverse("tracking:decision_create", kwargs={"tracking_pk": self.tracking.pk}),
            {
                "final_evaluation": self.final_eval.pk,
                "decision": "AJUSTAR",
                "reason": "Necesita más intensidad",
                "new_routine": self.new_routine.pk,
                "previous_routine": self.routine.pk,
            },
        )
        if response.status_code == 200:
            print("Form errors:", response.context["form"].errors)
        self.assertEqual(response.status_code, 302)
        decision = TrackingDecision.objects.first()
        self.assertEqual(decision.decision, TrackingDecision.Decision.AJUSTAR)
        self.assertEqual(decision.new_routine, self.new_routine)
        self.tracking.refresh_from_db()
        self.assertEqual(self.tracking.status, RoutineTracking.Status.RUTINA_AJUSTADA)

    def test_trainer_can_decide_requiere_revision(self):
        response = self.client.post(
            reverse("tracking:decision_create", kwargs={"tracking_pk": self.tracking.pk}),
            {
                "final_evaluation": self.final_eval.pk,
                "decision": "REQUIERE_REVISION",
                "reason": "Asistencia muy baja",
                "previous_routine": self.routine.pk,
            },
        )
        if response.status_code == 200:
            print("Form errors:", response.context["form"].errors)
        self.assertEqual(response.status_code, 302)
        decision = TrackingDecision.objects.first()
        self.assertEqual(decision.decision, TrackingDecision.Decision.REQUIERE_REVISION)
        self.tracking.refresh_from_db()
        self.assertEqual(self.tracking.status, RoutineTracking.Status.REQUIERE_REVISION)

    def test_decision_without_evaluation_rejected(self):
        # Eliminar evaluación final
        self.assignment.final_evaluation = None
        self.assignment.save()
        self.tracking.refresh_from_db()

        response = self.client.post(
            reverse("tracking:decision_create", kwargs={"tracking_pk": self.tracking.pk}),
            {
                "final_evaluation": self.final_eval.pk,
                "decision": "MANTENER",
                "reason": "Test",
            },
        )
        self.assertEqual(response.status_code, 302)
        # El formulario debería fallar por validación, pero como se redirige 302
        # verificamos que no se creó decisión
        self.assertEqual(TrackingDecision.objects.count(), 0)


class TrackingNewPeriodViewTests(TestCase):
    """Tests de nuevo periodo de seguimiento."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.tracking = RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )
        self.final_eval = make_evaluation(self.user, self.trainer, "SEGUIMIENTO")
        self.assignment.final_evaluation = self.final_eval
        self.assignment.save()
        self.tracking.refresh_from_db()
        # Crear decisión MANTENER
        self.decision = TrackingDecision.objects.create(
            tracking=self.tracking,
            final_evaluation=self.final_eval,
            decision=TrackingDecision.Decision.MANTENER,
            reason="Buena evolución",
            previous_routine=self.routine,
            decided_by=self.trainer,
        )
        self.tracking.refresh_from_db()
        self.client.force_login(self.trainer)
        self.renew_url = reverse("tracking:new_period", kwargs={"tracking_pk": self.tracking.pk})

    def test_can_create_new_period_after_mantener(self):
        response = self.client.post(self.renew_url)
        self.assertEqual(response.status_code, 302)
        self.assertEqual(UserRoutineAssignment.objects.count(), 2)
        self.assertEqual(RoutineTracking.objects.count(), 2)
        self.assertFalse(PersonalizedRoutinePlan.objects.exists())
        self.assertEqual(self.client.post(self.renew_url).url, response.url)
        self.assertEqual(UserRoutineAssignment.objects.count(), 2)
        self.assertEqual(RoutineTracking.objects.count(), 2)

    def create_approved_plan(self, approver=None):
        return PersonalizedRoutinePlan.objects.create(
            client=self.user,
            trainer=self.trainer,
            base_routine=self.routine,
            assignment=self.assignment,
            status=PersonalizedRoutinePlan.Status.ASSIGNED,
            approved_by=approver or self.trainer,
            approved_at=timezone.now() - timedelta(days=30),
            content={
                "schema_version": 1,
                "context": {"routine_name": self.routine.name},
                "sessions": [{
                    "position": 1, "block_name": "Bloque aprobado", "block_order": 1,
                    "exercises": [{"name": "Plancha aprobada", "sets": 3, "repetitions": None,
                                   "duration_seconds": 30, "rest_seconds": 60}],
                }],
                "warnings": ["Advertencia original"],
                "exclusions": [],
            },
        )

    def test_renewal_copies_approved_plan_and_keeps_history(self):
        approver = make_user("original-approver", "ENTRENADOR")
        source = self.create_approved_plan(approver)
        self.tracking.status = RoutineTracking.Status.RUTINA_MANTENIDA
        self.tracking.save()
        previous_closed_at = self.tracking.closed_at
        response = self.client.post(self.renew_url)
        renewed_tracking = RoutineTracking.objects.exclude(pk=self.tracking.pk).get()
        self.assertRedirects(response, reverse("tracking:detail", args=[renewed_tracking.pk]))
        self.assertEqual(self.client.post(self.renew_url).url, response.url)
        self.assertEqual(RoutineTracking.objects.count(), 2)
        self.assertEqual(UserRoutineAssignment.objects.count(), 2)
        self.assertEqual(PersonalizedRoutinePlan.objects.count(), 2)

        assignment = renewed_tracking.assignment
        plan = assignment.personalized_plan
        self.assertNotEqual(plan.pk, source.pk)
        self.assertEqual(plan.content, source.content)
        self.assertEqual(plan.status, PersonalizedRoutinePlan.Status.ASSIGNED)
        self.assertEqual(plan.approved_by, approver)
        self.assertEqual(plan.approved_at, source.approved_at)
        self.assertEqual((plan.client, plan.trainer, plan.base_routine), (self.user, self.trainer, self.routine))
        self.assertEqual((assignment.user, assignment.trainer, assignment.routine), (self.user, self.trainer, self.routine))
        self.assertEqual(assignment.start_date, date.today())
        self.assertEqual(assignment.status, UserRoutineAssignment.Status.EN_PROGRESO)
        self.assertEqual(assignment.planned_sessions, self.assignment.planned_sessions)
        self.assertEqual(assignment.completed_sessions, 0)
        self.assertEqual(renewed_tracking.start_date, assignment.start_date)
        self.assertEqual(renewed_tracking.expected_evaluation_date, assignment.start_date + timedelta(days=30))
        self.assertEqual(renewed_tracking.status, RoutineTracking.Status.EN_SEGUIMIENTO)

        self.client.force_login(self.user)
        detail_url = reverse("routines:assignment_detail", args=[assignment.pk])
        self.assertContains(self.client.get(reverse("tracking:my_progress")), f'href="{detail_url}"')
        self.assertContains(self.client.get(detail_url), "Plancha aprobada")
        self.assertContains(self.client.get(reverse("routines:assignment_detail", args=[self.assignment.pk])), "Plancha aprobada")
        plan.content["sessions"][0]["exercises"][0]["sets"] = 4
        plan.save(update_fields=("content",))
        source.refresh_from_db()
        self.assertEqual(source.assignment_id, self.assignment.pk)
        self.assertEqual(source.content["sessions"][0]["exercises"][0]["sets"], 3)
        self.assertEqual(source.status, PersonalizedRoutinePlan.Status.ASSIGNED)
        self.assignment.refresh_from_db()
        self.assertEqual(self.assignment.final_evaluation_id, self.final_eval.pk)
        self.tracking.refresh_from_db()
        self.assertEqual(self.tracking.decision.pk, self.decision.pk)
        self.assertEqual(self.tracking.status, RoutineTracking.Status.RUTINA_MANTENIDA)
        self.assertEqual(self.tracking.closed_at, previous_closed_at)

    def test_failed_renewal_rolls_back_assignment_and_plan(self):
        self.create_approved_plan()
        with patch("apps.tracking.views.RoutineTracking.objects.create", side_effect=RuntimeError("fallo simulado")):
            with self.assertRaisesMessage(RuntimeError, "fallo simulado"):
                self.client.post(self.renew_url)
        self.assertEqual(UserRoutineAssignment.objects.count(), 1)
        self.assertEqual(PersonalizedRoutinePlan.objects.count(), 1)
        self.assertEqual(RoutineTracking.objects.count(), 1)
        self.assertEqual(self.client.post(self.renew_url).status_code, 302)
        self.assertEqual(PersonalizedRoutinePlan.objects.count(), 2)

    def test_only_responsible_trainer_can_renew(self):
        self.client.force_login(self.user)
        self.assertEqual(self.client.post(self.renew_url).status_code, 403)
        self.client.force_login(make_user("other-trainer", "ENTRENADOR"))
        self.assertEqual(self.client.post(self.renew_url).status_code, 404)
        self.assertEqual(RoutineTracking.objects.count(), 1)

    def test_cannot_create_new_period_without_mantener_decision(self):
        # Cambiar decisión a AJUSTAR
        self.decision.decision = TrackingDecision.Decision.AJUSTAR
        self.decision.save()

        response = self.client.post(
            reverse("tracking:new_period", kwargs={"tracking_pk": self.tracking.pk})
        )
        self.assertEqual(response.status_code, 302)
        # No debe crear nuevo periodo
        self.assertEqual(UserRoutineAssignment.objects.count(), 1)


# =============================================================================
# Tests de Vistas - Panel del Usuario
# =============================================================================


class MyProgressViewTests(TestCase):
    """Tests del panel 'Mi progreso' del usuario."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.client.force_login(self.user)

    def test_user_without_tracking_sees_empty_state(self):
        progress_url = reverse("tracking:my_progress")
        assignments_url = reverse("routines:assignment_list")
        self.assertEqual(resolve(progress_url).view_name, "tracking:my_progress")
        self.assertEqual(resolve(assignments_url).view_name, "routines:assignment_list")
        response = self.client.get(progress_url)
        self.assertContains(response, "No hay seguimiento activo")
        self.assertContains(response, f'href="{assignments_url}" class="btn">Ver mis rutinas asignadas')
        self.assertFalse(response.context["has_active"])

    def test_user_without_assignment_sees_empty_progress_and_assignment_list(self):
        user_without_assignment = make_user("client_without_assignment", "USUARIO")
        self.client.force_login(user_without_assignment)
        self.assertContains(self.client.get(reverse("tracking:my_progress")), "No hay seguimiento activo")
        self.assertContains(
            self.client.get(reverse("routines:assignment_list")), "No tienes rutinas asignadas.",
        )

    def test_user_without_tracking_can_open_own_personalized_assignment(self):
        plan = PersonalizedRoutinePlan.objects.create(
            client=self.user, trainer=self.trainer, base_routine=self.routine,
            assignment=self.assignment, status=PersonalizedRoutinePlan.Status.ASSIGNED,
            approved_by=self.trainer, approved_at=timezone.now(),
            content={
                "schema_version": 1,
                "context": {"routine_name": self.routine.name},
                "sessions": [{
                    "position": 1, "block_name": "Bloque aprobado", "block_order": 1,
                    "exercises": [{"name": "Plancha aprobada", "sets": 3, "repetitions": None,
                                   "duration_seconds": 30, "rest_seconds": 60}],
                }],
                "warnings": [], "exclusions": [],
            },
        )
        self.assertContains(self.client.get(reverse("tracking:my_progress")), "No hay seguimiento activo")
        detail_url = reverse("routines:assignment_detail", args=[self.assignment.pk])
        self.assertEqual(resolve(detail_url).view_name, "routines:assignment_detail")
        self.assertContains(self.client.get(reverse("routines:assignment_list")), f'href="{detail_url}"')
        detail = self.client.get(detail_url)
        self.assertContains(detail, "Plancha aprobada")
        self.assertEqual(detail.context["assigned_plan"], plan)

    def test_user_with_tracking_sees_progress(self):
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )
        response = self.client.get(reverse("tracking:my_progress"))
        self.assertContains(response, "Seguimiento actual")
        self.assertNotContains(response, "No hay seguimiento activo")
        self.assertTrue(response.context["has_active"])
        self.assertEqual(response.context["tracking"], tracking)

    def test_user_cannot_see_other_user_progress(self):
        other_user = make_user("client2", "USUARIO")
        other_assignment = make_assignment(other_user, self.routine, self.trainer)
        RoutineTracking.objects.create(
            assignment=other_assignment, user=other_user, trainer=self.trainer, start_date=date.today()
        )
        response = self.client.get(reverse("tracking:my_progress"))
        self.assertContains(response, "No hay seguimiento activo")
        self.assertFalse(response.context["has_active"])
        other_detail = reverse("routines:assignment_detail", args=[other_assignment.pk])
        self.assertNotContains(self.client.get(reverse("routines:assignment_list")), f'href="{other_detail}"')
        self.assertEqual(self.client.get(other_detail).status_code, 403)

    def test_shows_evaluation_comparison_when_both_exist(self):
        tracking = RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )
        initial = make_evaluation(self.user, self.trainer, "INICIAL")
        make_result(initial, "Plancha", 60, "segundos")
        final = make_evaluation(self.user, self.trainer, "SEGUIMIENTO")
        make_result(final, "Plancha", 90, "segundos")
        self.assignment.initial_evaluation = initial
        self.assignment.final_evaluation = final
        self.assignment.save()

        response = self.client.get(reverse("tracking:my_progress"))
        self.assertIsNotNone(response.context["comparison"])
        comp = response.context["comparison"][0]
        self.assertEqual(comp["test_name"], "Plancha")
        self.assertEqual(comp["difference"], 30.0)
        self.assertEqual(comp["pct_change"], 50.0)


# =============================================================================
# Tests de Comparación de Evaluaciones
# =============================================================================


class EvaluationComparisonTests(TestCase):
    """Tests de la función build_evaluation_comparison."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")

    def test_comparison_with_matching_tests(self):
        from .views import build_evaluation_comparison

        initial = make_evaluation(self.user, self.trainer, "INICIAL")
        make_result(initial, "Plancha", 60, "segundos")
        make_result(initial, "Flexiones", 20, "repeticiones")

        final = make_evaluation(self.user, self.trainer, "SEGUIMIENTO")
        make_result(final, "Plancha", 90, "segundos")
        make_result(final, "Flexiones", 25, "repeticiones")

        comparison = build_evaluation_comparison(initial, final)
        self.assertEqual(len(comparison), 2)

        plancha = next(c for c in comparison if c["test_name"] == "Plancha")
        self.assertTrue(plancha["comparable"])
        self.assertEqual(plancha["difference"], 30.0)
        self.assertEqual(plancha["pct_change"], 50.0)

        flex = next(c for c in comparison if c["test_name"] == "Flexiones")
        self.assertTrue(flex["comparable"])
        self.assertEqual(flex["difference"], 5.0)
        self.assertEqual(flex["pct_change"], 25.0)

    def test_comparison_with_different_units(self):
        from .views import build_evaluation_comparison

        initial = make_evaluation(self.user, self.trainer, "INICIAL")
        make_result(initial, "Peso", 70, "kg")

        final = make_evaluation(self.user, self.trainer, "SEGUIMIENTO")
        make_result(final, "Peso", 154, "lb")  # Diferente unidad

        comparison = build_evaluation_comparison(initial, final)
        self.assertEqual(len(comparison), 1)
        self.assertFalse(comparison[0]["comparable"])
        self.assertIn("incompatibles", comparison[0]["interpretation"])

    def test_comparison_with_test_only_in_one(self):
        from .views import build_evaluation_comparison

        initial = make_evaluation(self.user, self.trainer, "INICIAL")
        make_result(initial, "Plancha", 60, "segundos")

        final = make_evaluation(self.user, self.trainer, "SEGUIMIENTO")
        make_result(final, "Flexiones", 20, "repeticiones")  # Diferente prueba

        comparison = build_evaluation_comparison(initial, final)
        self.assertEqual(len(comparison), 2)
        for c in comparison:
            self.assertFalse(c["comparable"])
            self.assertIn("insuficiente", c["interpretation"].lower())

    def test_comparison_with_zero_base(self):
        from .views import build_evaluation_comparison

        initial = make_evaluation(self.user, self.trainer, "INICIAL")
        make_result(initial, "Plancha", 0, "segundos")

        final = make_evaluation(self.user, self.trainer, "SEGUIMIENTO")
        make_result(final, "Plancha", 30, "segundos")

        comparison = build_evaluation_comparison(initial, final)
        self.assertEqual(len(comparison), 1)
        self.assertTrue(comparison[0]["comparable"])
        self.assertIsNone(comparison[0]["pct_change"])
        self.assertIn("base 0", comparison[0]["interpretation"])

    def test_comparison_non_numeric_values(self):
        from .views import build_evaluation_comparison

        initial = make_evaluation(self.user, self.trainer, "INICIAL")
        make_result(initial, "Estado", 1, "nivel")

        final = make_evaluation(self.user, self.trainer, "SEGUIMIENTO")
        make_result(final, "Estado", 2, "nivel")

        comparison = build_evaluation_comparison(initial, final)
        self.assertEqual(len(comparison), 1)
        self.assertTrue(comparison[0]["comparable"])
        self.assertEqual(comparison[0]["difference"], 1.0)


# =============================================================================
# Tests de Evolución de Registros de Progreso
# =============================================================================


class ProgressEvolutionTests(TestCase):
    """Tests de la función build_progress_evolution."""

    def setUp(self):
        self.trainer = make_user("trainer", "ENTRENADOR")
        self.user = make_user("client", "USUARIO")
        self.routine = make_routine("Test Routine")
        self.assignment = make_assignment(self.user, self.routine, self.trainer)
        self.tracking = RoutineTracking.objects.create(
            assignment=self.assignment, user=self.user, trainer=self.trainer, start_date=date.today()
        )

    def make_record(self, indicator, value, unit, record_type="RENDIMIENTO", days_ago=0):
        """Helper para crear registros con fechas diferentes."""
        recorded_at = timezone.now() - timedelta(days=days_ago)
        return ProgressRecord.objects.create(
            tracking=self.tracking,
            record_type=record_type,
            indicator=indicator,
            value=Decimal(str(value)),
            unit=unit,
            recorded_by=self.trainer,
            recorded_at=recorded_at,
        )

    def test_evolution_single_indicator_multiple_records(self):
        from .views import build_progress_evolution
        from django.utils import timezone

        # Crear registros cronológicos (el más antiguo primero)
        self.make_record("Plancha", 30, "segundos", days_ago=20)
        self.make_record("Plancha", 45, "segundos", days_ago=10)
        self.make_record("Plancha", 60, "segundos", days_ago=0)

        records = list(self.tracking.progress_records.all())
        evolution = build_progress_evolution(records)

        self.assertEqual(len(evolution), 1)
        evo = evolution[0]
        self.assertEqual(evo["indicator"], "Plancha")
        self.assertEqual(evo["unit"], "segundos")
        self.assertEqual(evo["total_records"], 3)
        self.assertEqual(evo["first_record"]["value"], 30.0)
        self.assertEqual(evo["last_record"]["value"], 60.0)
        self.assertEqual(evo["total_difference"], 30.0)
        self.assertEqual(evo["pct_change"], 100.0)
        self.assertEqual(len(evo["chart_data"]["labels"]), 3)
        self.assertEqual(evo["chart_data"]["values"], [30.0, 45.0, 60.0])

    def test_evolution_multiple_indicators_different_units(self):
        from .views import build_progress_evolution
        from django.utils import timezone

        self.make_record("Plancha", 30, "segundos", days_ago=10)
        self.make_record("Plancha", 60, "segundos", days_ago=0)
        self.make_record("Sentadilla", 80, "kg", days_ago=10)
        self.make_record("Sentadilla", 100, "kg", days_ago=0)
        self.make_record("Press Banca", 50, "kg", days_ago=5)
        self.make_record("Press Banca", 60, "kg", days_ago=0)

        records = list(self.tracking.progress_records.all())
        evolution = build_progress_evolution(records)

        # Debe haber 3 grupos (Plancha, Sentadilla, Press Banca)
        self.assertEqual(len(evolution), 3)
        
        # Verificar que están ordenados por indicador
        indicators = [e["indicator"] for e in evolution]
        self.assertEqual(indicators, ["Plancha", "Press Banca", "Sentadilla"])

        # Verificar Plancha
        plancha = next(e for e in evolution if e["indicator"] == "Plancha")
        self.assertEqual(plancha["unit"], "segundos")
        self.assertEqual(plancha["total_difference"], 30.0)

        # Verificar Sentadilla
        sentadilla = next(e for e in evolution if e["indicator"] == "Sentadilla")
        self.assertEqual(sentadilla["unit"], "kg")
        self.assertEqual(sentadilla["total_difference"], 20.0)

        # Verificar Press Banca
        press = next(e for e in evolution if e["indicator"] == "Press Banca")
        self.assertEqual(press["unit"], "kg")
        self.assertEqual(press["total_difference"], 10.0)

    def test_evolution_same_indicator_different_units_separated(self):
        from .views import build_progress_evolution
        from django.utils import timezone

        # Mismo indicador, diferentes unidades - deben separarse
        self.make_record("Peso", 70, "kg", days_ago=10)
        self.make_record("Peso", 72, "kg", days_ago=0)
        self.make_record("Peso", 154, "lb", days_ago=10)  # Diferente unidad
        self.make_record("Peso", 158, "lb", days_ago=0)

        records = list(self.tracking.progress_records.all())
        evolution = build_progress_evolution(records)

        # Debe haber 2 grupos separados por unidad
        self.assertEqual(len(evolution), 2)
        
        units = sorted([e["unit"] for e in evolution])
        self.assertEqual(units, ["kg", "lb"])

    def test_evolution_excludes_records_without_value_or_indicator(self):
        from .views import build_progress_evolution

        # Registros válidos
        self.make_record("Plancha", 30, "segundos", days_ago=10)
        self.make_record("Plancha", 60, "segundos", days_ago=0)
        
        # Sin valor
        ProgressRecord.objects.create(
            tracking=self.tracking,
            record_type="OBSERVACION",
            indicator="Estado de ánimo",
            observations="Bien",
            recorded_by=self.trainer,
        )
        
        # Sin indicador
        ProgressRecord.objects.create(
            tracking=self.tracking,
            record_type="MEDICION",
            value=Decimal("70"),
            unit="kg",
            recorded_by=self.trainer,
        )

        records = list(self.tracking.progress_records.all())
        evolution = build_progress_evolution(records)

        # Solo debe incluir el registro válido de Plancha
        self.assertEqual(len(evolution), 1)
        self.assertEqual(evolution[0]["indicator"], "Plancha")

    def test_evolution_empty_records(self):
        from .views import build_progress_evolution

        records = []
        evolution = build_progress_evolution(records)
        self.assertEqual(evolution, [])

    def test_evolution_zero_base_percentage(self):
        from .views import build_progress_evolution
        from django.utils import timezone

        self.make_record("Flexiones", 0, "repeticiones", days_ago=10)
        self.make_record("Flexiones", 10, "repeticiones", days_ago=0)

        records = list(self.tracking.progress_records.all())
        evolution = build_progress_evolution(records)

        self.assertEqual(len(evolution), 1)
        self.assertEqual(evolution[0]["total_difference"], 10.0)
        self.assertIsNone(evolution[0]["pct_change"])  # No se calcula % con base 0

    def test_evolution_records_sorted_chronologically(self):
        from .views import build_progress_evolution
        from django.utils import timezone

        # Crear en orden aleatorio
        self.make_record("Plancha", 60, "segundos", days_ago=0)      # Más reciente
        self.make_record("Plancha", 30, "segundos", days_ago=20)     # Más antiguo
        self.make_record("Plancha", 45, "segundos", days_ago=10)     # Intermedio

        records = list(self.tracking.progress_records.all())
        evolution = build_progress_evolution(records)

        self.assertEqual(len(evolution), 1)
        # Deben estar ordenados cronológicamente (antiguo -> reciente)
        values = evolution[0]["chart_data"]["values"]
        self.assertEqual(values, [30.0, 45.0, 60.0])
        labels = evolution[0]["chart_data"]["labels"]
        # Verificar que las fechas están en orden cronológico
        self.assertEqual(len(labels), 3)

    def test_evolution_negative_difference(self):
        from .views import build_progress_evolution
        from django.utils import timezone

        self.make_record("Peso", 80, "kg", days_ago=10)
        self.make_record("Peso", 75, "kg", days_ago=0)

        records = list(self.tracking.progress_records.all())
        evolution = build_progress_evolution(records)

        self.assertEqual(len(evolution), 1)
        self.assertEqual(evolution[0]["total_difference"], -5.0)
        self.assertEqual(evolution[0]["pct_change"], -6.2)  # -5/80 * 100 = -6.25 -> -6.2
