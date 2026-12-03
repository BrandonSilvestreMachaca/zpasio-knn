from datetime import date
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.test import Client, TestCase, override_settings
from django.urls import resolve, reverse

from apps.assessments.models import PhysicalEvaluation
from apps.exercises.models import Exercise
from apps.profiles.models import Profile
from apps.recommendations import views
from apps.routines.models import (
    PersonalizedRoutinePlan, Routine, RoutineExercise, RoutineSession, UserRoutineAssignment,
)
from apps.tracking.models import ProgressRecord, RoutineTracking


@override_settings(ALLOWED_HOSTS=["testserver"])
class PersonalizedAssignmentFlowTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        user = get_user_model()
        cls.coach = user.objects.create(username="coach", role=user.Role.ENTRENADOR)
        cls.other_coach = user.objects.create(username="other-coach", role=user.Role.ENTRENADOR)
        cls.athlete = user.objects.create(username="athlete", role=user.Role.USUARIO)
        cls.other_athlete = user.objects.create(username="other-athlete", role=user.Role.USUARIO)
        cls.profile = Profile.objects.create(
            user=cls.athlete, goal="MANTENIMIENTO", experience_level="PRINCIPIANTE",
            available_days_per_week=2, session_time_available_minutes=30,
        )
        cls.base = Routine.objects.create(
            name="Full Body", goal="MANTENIMIENTO", level="PRINCIPIANTE",
            days_per_week=3, estimated_duration_minutes=50,
        )
        cls.other_routine = Routine.objects.create(
            name="Upper/Lower", goal="MANTENIMIENTO", level="PRINCIPIANTE", days_per_week=3,
        )
        block = RoutineSession.objects.create(routine=cls.base, name="Bloque completo", order=4)
        for order, name, difficulty, repetitions, duration in (
            (1, "Sentadilla", "PRINCIPIANTE", 10, None),
            (2, "Plancha", "PRINCIPIANTE", None, 30),
            (3, "Zancada", "INTERMEDIO", 8, None),
        ):
            exercise = Exercise.objects.create(name=name, muscle_group="PIERNAS", difficulty=difficulty)
            RoutineExercise.objects.create(
                routine=cls.base, session=block, exercise=exercise, order=order,
                sets=3, repetitions=repetitions, duration_seconds=duration, rest_seconds=60,
            )

    def setUp(self):
        self.client.force_login(self.coach)

    def preview(self, http=None, **options):
        http = http or self.client
        with patch("apps.recommendations.views.recommend_routine", return_value={
            "success": True, "recommended_routine": "Full Body",
        }):
            return http.get(reverse("recommendations:generate", args=[self.athlete.username]), **options)

    def save_url(self, athlete=None):
        return reverse("recommendations:personalized_plan_save", args=[(athlete or self.athlete).username])

    def draft(self):
        preview = self.preview()
        self.assertEqual(preview.status_code, 200)
        self.assertContains(preview, "Guardar propuesta personalizada")
        with patch("apps.recommendations.views.recommend_routine", side_effect=AssertionError("KNN repetido")):
            response = self.client.post(self.save_url(), {
                "preview_token": preview.context["preview_token"], "content": '{"fake": true}',
            })
        draft = PersonalizedRoutinePlan.objects.get()
        self.assertRedirects(response, self.review_url(draft))
        self.assertNotIn("fake", draft.content)
        return draft

    def review_url(self, draft):
        return reverse("recommendations:personalized_plan_detail", args=[draft.pk])

    def assign_url(self, draft):
        return reverse("recommendations:personalized_plan_assign", args=[draft.pk])

    def assignment_data(self):
        return {
            "routine": self.other_routine.pk, "user": self.other_athlete.pk,
            "trainer": self.other_coach.pk, "start_date": "2026-11-20",
            "status": UserRoutineAssignment.Status.ASIGNADA,
            "planned_sessions": 8, "completed_sessions": 2, "observations": "Observación del entrenador",
        }

    def test_routes_csrf_and_signed_reference(self):
        for name, args, view in (
            ("personalized_plan_save", [self.athlete.username], views.personalized_plan_save_view),
            ("personalized_plan_detail", [999], views.personalized_plan_detail_view),
            ("personalized_plan_assign", [999], views.personalized_plan_assign_view),
        ):
            self.assertIs(resolve(reverse(f"recommendations:{name}", args=args)).func, view)
        http = Client(enforce_csrf_checks=True)
        http.force_login(self.coach)
        preview = self.preview(http)
        token = preview.context["preview_token"]
        csrf = http.cookies["csrftoken"].value
        self.assertEqual(http.get(self.save_url()).status_code, 405)
        self.assertEqual(http.post(self.save_url(), {"preview_token": token}).status_code, 403)
        for url, submitted in ((self.save_url(), token + "x"), (self.save_url(self.other_athlete), token)):
            self.assertEqual(http.post(url, {"preview_token": submitted, "csrfmiddlewaretoken": csrf}).status_code, 400)
        self.assertFalse(PersonalizedRoutinePlan.objects.exists())
        response = http.post(self.save_url(), {"preview_token": token, "csrfmiddlewaretoken": csrf})
        self.assertEqual(response.status_code, 302)
        draft = PersonalizedRoutinePlan.objects.get()
        self.assertEqual(http.post(self.assign_url(draft), self.assignment_data()).status_code, 403)
        self.assertEqual(http.get(self.assign_url(draft)).status_code, 405)

    def test_rebuild_rejects_preview_that_became_invalid(self):
        token = self.preview().context["preview_token"]
        Profile.objects.filter(pk=self.profile.pk).update(available_days_per_week=None)
        response = self.client.post(self.save_url(), {"preview_token": token})
        self.assertEqual(response.status_code, 302)
        self.assertFalse(PersonalizedRoutinePlan.objects.exists())

    def test_blocked_preview_explains_reason_and_keeps_catalog_option_in_both_modes(self):
        Profile.objects.filter(pk=self.profile.pk).update(available_days_per_week=None)
        for value, force_adaptive in (("1", True), ("0", False)):
            with self.subTest(adaptive=value):
                url = reverse("recommendations:generate", args=[self.athlete.username])
                with patch("apps.recommendations.views.recommend_routine", return_value={
                    "success": True, "recommended_routine": "Full Body",
                }) as knn:
                    response = self.client.get(url, {"adaptive": value})
                self.assertEqual(knn.call_args.kwargs["force_adaptive"], force_adaptive)
                self.assertContains(response, "Propuesta personalizada bloqueada")
                self.assertContains(response, "Faltan los días disponibles por semana.")
                self.assertContains(response, "Asignar rutina del catálogo")
                self.assertNotContains(response, "Guardar propuesta personalizada")
                self.assertIsNone(response.context["preview_token"])

    def test_approval_rechecks_current_profile_on_get_and_post(self):
        draft = self.draft()
        Profile.objects.filter(pk=self.profile.pk).update(available_days_per_week=None)
        for response in (
            self.client.get(self.review_url(draft)),
            self.client.post(self.assign_url(draft), self.assignment_data()),
        ):
            self.assertContains(response, "La aprobación está bloqueada")
            self.assertContains(response, "Faltan los días disponibles por semana.")
            self.assertNotContains(response, "Aprobar y asignar")
        draft.refresh_from_db()
        self.assertEqual(draft.status, PersonalizedRoutinePlan.Status.DRAFT)
        self.assertFalse(UserRoutineAssignment.objects.exists())

    def test_approval_preserves_draft_when_sessions_have_changed(self):
        draft = self.draft()
        Profile.objects.filter(pk=self.profile.pk).update(available_days_per_week=3)
        response = self.client.post(self.assign_url(draft), self.assignment_data())
        self.assertContains(response, "Genera y revisa un nuevo borrador.")
        draft.refresh_from_db()
        self.assertEqual(len(draft.content["sessions"]), 2)
        self.assertFalse(UserRoutineAssignment.objects.exists())

    def test_catalog_assignment_rechecks_selected_routine_without_blocking(self):
        url = reverse("routines:assignment_create", args=[self.athlete.username])
        self.assertNotContains(self.client.get(url, {"routine": self.base.pk}), "está bloqueada")
        Profile.objects.filter(pk=self.profile.pk).update(available_days_per_week=None)
        response = self.client.get(url, {"routine": self.base.pk, "warning": "false"})
        self.assertContains(response, "Faltan los días disponibles por semana.")
        self.assertContains(response, "sin adaptaciones individuales")
        data = {**self.assignment_data(), "routine": self.base.pk, "warning": "false"}
        response = self.client.post(f"{url}?routine={self.other_routine.pk}", data, follow=True)
        self.assertContains(response, "La asignación se hizo con la rutina del catálogo")
        self.assertContains(response, "Faltan los días disponibles por semana.")
        self.assertEqual(UserRoutineAssignment.objects.get().routine_id, self.base.pk)
        self.assertFalse(PersonalizedRoutinePlan.objects.exists())

    def test_review_uses_frozen_content_and_checks_ownership(self):
        draft = self.draft()
        preview = self.preview()
        self.assertContains(preview, self.review_url(draft))
        token = preview.context["preview_token"]
        Exercise.objects.filter(name="Sentadilla").update(name="Otro ejercicio")
        response = self.client.get(self.review_url(draft))
        self.assertEqual(response.context["plan"].content, draft.content)
        self.assertContains(response, "Sentadilla", count=2)
        self.assertNotContains(response, "Otro ejercicio")
        self.assertContains(response, "Zancada", count=1)
        self.assertContains(response, draft.content["exclusions"][0]["reason"])
        for warning in draft.content["warnings"]:
            self.assertContains(response, warning)
        self.client.force_login(self.other_coach)
        self.assertNotContains(self.preview(), self.review_url(draft))
        self.assertEqual(self.client.get(self.review_url(draft)).status_code, 404)
        self.assertEqual(self.client.post(self.assign_url(draft), self.assignment_data()).status_code, 404)
        self.assertEqual(self.client.post(self.save_url(), {"preview_token": token}).status_code, 400)
        self.client.force_login(self.athlete)
        self.assertEqual(self.client.get(self.review_url(draft)).status_code, 403)
        self.assertEqual(self.client.post(self.assign_url(draft), self.assignment_data()).status_code, 403)
        self.assertFalse(UserRoutineAssignment.objects.exists())

    def test_approve_assign_twice_and_view_frozen_client_schedule_and_tracking(self):
        draft = self.draft()
        initial_evaluation = PhysicalEvaluation.objects.create(user=self.athlete, trainer=self.coach)
        response = self.client.post(self.assign_url(draft), {
            **self.assignment_data(), "initial_evaluation": initial_evaluation.pk,
        })
        assignment = UserRoutineAssignment.objects.get()
        detail = reverse("routines:assignment_detail", args=[assignment.pk])
        self.assertRedirects(response, detail)
        self.assertRedirects(self.client.post(self.assign_url(draft), {}), detail)
        self.assertEqual(UserRoutineAssignment.objects.count(), 1)
        draft.refresh_from_db()
        self.assertEqual(draft.status, PersonalizedRoutinePlan.Status.ASSIGNED)
        self.assertEqual(draft.assignment_id, assignment.pk)
        self.assertEqual(draft.approved_by, self.coach)
        self.assertIsNotNone(draft.approved_at)
        self.assertEqual((assignment.user, assignment.trainer, assignment.routine), (self.athlete, self.coach, self.base))
        self.assertEqual(assignment.observations, "Observación del entrenador")
        self.assertEqual(assignment.initial_evaluation_id, initial_evaluation.pk)
        self.assertEqual(assignment.adherence_percentage, 25)
        tracking = RoutineTracking.objects.create(
            assignment=assignment, user=self.athlete, trainer=self.coach, start_date=assignment.start_date,
        )
        self.assertEqual(tracking.adherence_percentage, 25)
        ProgressRecord.objects.create(
            tracking=tracking, recorded_by=self.coach, record_type=ProgressRecord.RecordType.MEDICION,
            indicator="Peso de control", value=72, unit="kg",
        )

        snapshot = draft.content
        Exercise.objects.filter(name="Sentadilla").update(name="Sentadilla editada")
        RoutineExercise.objects.filter(routine=self.base).update(sets=5)
        self.client.force_login(self.athlete)
        response = self.client.get(detail)
        self.assertEqual(response.context["assigned_plan"].content, snapshot)
        self.assertContains(response, "Sentadilla", count=2)
        self.assertContains(response, "Plancha", count=2)
        self.assertNotContains(response, "Sentadilla editada")
        self.assertNotContains(response, "Zancada")
        progress = self.client.get(reverse("tracking:my_progress"))
        self.assertContains(progress, detail)
        self.assertContains(progress, "Peso de control")
        self.client.force_login(self.other_athlete)
        self.assertEqual(self.client.get(detail).status_code, 403)
        self.client.force_login(self.other_coach)
        self.assertNotContains(self.client.get(detail), "Rutina personalizada asignada")
        edit_url = reverse("routines:assignment_update", args=[assignment.pk])
        self.assertEqual(self.client.post(edit_url, self.assignment_data()).status_code, 403)
        self.client.force_login(self.coach)
        self.assertRedirects(self.client.post(edit_url, self.assignment_data()), detail)
        assignment.refresh_from_db()
        self.assertEqual(assignment.routine_id, self.base.pk)

    def test_invalid_form_and_plan_failure_do_not_create_assignment(self):
        draft = self.draft()
        data = self.assignment_data()
        data["end_date"] = "2026-11-19"
        response = self.client.post(self.assign_url(draft), data)
        self.assertTrue(response.context["form"].errors)
        self.assertFalse(UserRoutineAssignment.objects.exists())
        with patch.object(PersonalizedRoutinePlan, "save", side_effect=ValidationError("Fallo de prueba")):
            response = self.client.post(self.assign_url(draft), self.assignment_data())
        self.assertContains(response, "Fallo de prueba")
        self.assertFalse(UserRoutineAssignment.objects.exists())
        draft.refresh_from_db()
        self.assertEqual(draft.status, PersonalizedRoutinePlan.Status.DRAFT)
        self.assertIsNone(draft.assignment_id)
        self.assertIsNone(draft.approved_at)

    def test_legacy_assignment_detail(self):
        legacy = UserRoutineAssignment.objects.create(
            routine=self.base, user=self.athlete, trainer=self.coach, start_date=date(2026, 11, 20),
        )
        self.client.force_login(self.athlete)
        response = self.client.get(reverse("routines:assignment_detail", args=[legacy.pk]))
        self.assertContains(response, self.base.name)
        self.assertIsNone(response.context["assigned_plan"])
