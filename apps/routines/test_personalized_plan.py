import json
from datetime import date

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.test import TestCase

from apps.exercises.models import Exercise
from apps.profiles.models import Profile
from apps.recommendations.services.personalization import build_personalization_preview
from apps.recommendations.services.personalized_plan import (
    save_personalized_routine_draft,
    serialize_personalization_preview,
)
from apps.routines.models import (
    PersonalizedRoutinePlan,
    Routine,
    RoutineExercise,
    RoutineSession,
    UserRoutineAssignment,
)


class PersonalizedRoutinePlanTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        user = get_user_model()
        cls.coach = user.objects.create(username="coach", role=user.Role.ENTRENADOR)
        cls.client_a = user.objects.create(username="a", role=user.Role.USUARIO)
        cls.client_b = user.objects.create(username="b", role=user.Role.USUARIO)
        cls.profile_a = Profile.objects.create(
            user=cls.client_a, goal="MANTENIMIENTO", experience_level="PRINCIPIANTE",
            available_days_per_week=2, session_time_available_minutes=30,
        )
        Profile.objects.create(
            user=cls.client_b, goal="GANANCIA_MUSCULAR", experience_level="INTERMEDIO",
            available_days_per_week=3, session_time_available_minutes=50,
        )
        cls.routine = Routine.objects.create(
            name="Full Body", goal="MANTENIMIENTO", level="PRINCIPIANTE",
            days_per_week=3, estimated_duration_minutes=50,
        )
        cls.block = RoutineSession.objects.create(routine=cls.routine, name="Cuerpo completo", order=4)
        for name, group, difficulty, order, repeats, seconds in (
            ("Sentadilla", "PIERNAS", "PRINCIPIANTE", 1, 10, None),
            ("Zancada", "PIERNAS", "INTERMEDIO", 2, 8, None),
            ("Plancha", "ABDOMEN", "PRINCIPIANTE", 3, None, 30),
        ):
            exercise = Exercise.objects.create(name=name, muscle_group=group, difficulty=difficulty)
            RoutineExercise.objects.create(
                routine=cls.routine, session=cls.block, exercise=exercise, order=order,
                sets=3, repetitions=repeats, duration_seconds=seconds, rest_seconds=60,
            )

    def save_draft(self, client=None, **overrides):
        arguments = {
            "client_id": (client or self.client_a).pk,
            "trainer_id": self.coach.pk,
            "base_routine_id": self.routine.pk,
            "category": "Full Body",
        }
        return save_personalized_routine_draft(**{**arguments, **overrides})

    def serialize(self, preview):
        return serialize_personalization_preview(
            preview, routine=self.routine, profile=self.profile_a, category="Full Body",
        )

    def test_round_trip_preserves_session_order_prescriptions_and_explanations(self):
        draft = self.save_draft()
        draft.refresh_from_db()
        self.assertEqual(draft.status, PersonalizedRoutinePlan.Status.DRAFT)
        self.assertEqual((draft.client, draft.trainer, draft.base_routine), (self.client_a, self.coach, self.routine))
        self.assertIsNone(draft.assignment_id)
        self.assertIsNone(draft.approved_by_id)
        self.assertIsNone(draft.approved_at)
        self.assertEqual(draft.content, json.loads(json.dumps(draft.content, allow_nan=False)))
        self.assertEqual(draft.content["schema_version"], 1)
        self.assertEqual(draft.content["context"]["category"], "Full Body")
        sessions = draft.content["sessions"]
        self.assertEqual([s["position"] for s in sessions], [1, 2])
        self.assertEqual([s["block_order"] for s in sessions], [4, 4])
        self.assertEqual([s["block_name"] for s in sessions], ["Cuerpo completo"] * 2)
        for session in sessions:
            squat, plank = session["exercises"]
            self.assertEqual(squat["name"], "Sentadilla")
            self.assertEqual(
                (squat["order"], squat["sets"], squat["repetitions"], squat["duration_seconds"],
                 squat["rest_seconds"], squat["unit"]),
                (1, 3, 10, None, 60, "repetitions"),
            )
            self.assertEqual(
                (plank["name"], plank["order"], plank["sets"], plank["repetitions"],
                 plank["duration_seconds"], plank["rest_seconds"], plank["unit"]),
                ("Plancha", 3, 3, None, 30, 60, "seconds"),
            )
        self.assertEqual(draft.content["exclusions"][0]["name"], "Zancada")
        self.assertIn("Dificultad", draft.content["exclusions"][0]["reason"])
        self.assertTrue(any("tiempo disponible" in warning for warning in draft.content["warnings"]))

    def test_clients_share_catalog_but_store_independent_plans(self):
        a, b = self.save_draft(), self.save_draft(self.client_b)
        self.assertEqual(a.base_routine_id, b.base_routine_id)
        self.assertNotEqual(a.client_id, b.client_id)
        self.assertEqual([len(p.content["sessions"]) for p in (a, b)], [2, 3])
        self.assertEqual([row["name"] for row in b.content["sessions"][0]["exercises"]],
                         ["Sentadilla", "Zancada", "Plancha"])
        self.routine.refresh_from_db()
        self.assertEqual(self.routine.days_per_week, 3)
        self.assertEqual(self.routine.routine_exercises.count(), 3)
        self.assertFalse(UserRoutineAssignment.objects.exists())

    def test_catalog_edits_do_not_change_saved_content(self):
        draft = self.save_draft()
        original = draft.content
        RoutineExercise.objects.filter(routine=self.routine, order=1).update(sets=5)
        Exercise.objects.filter(name="Sentadilla").update(name="Sentadilla editada")
        draft.refresh_from_db()
        self.assertEqual(draft.content, original)

    def test_multiple_blocks_keep_catalog_order_in_each_weekly_cycle(self):
        self.routine.days_per_week = 4
        self.routine.save(update_fields=["days_per_week"])
        profile = Profile.objects.get(user=self.client_b)
        profile.available_days_per_week = 4
        profile.save(update_fields=["available_days_per_week"])
        earlier = RoutineSession.objects.create(routine=self.routine, name="Inicio", order=2)
        exercise = Exercise.objects.create(
            name="Remo", muscle_group="ESPALDA", difficulty="PRINCIPIANTE",
        )
        RoutineExercise.objects.create(
            routine=self.routine, session=earlier, exercise=exercise,
            sets=2, repetitions=8, rest_seconds=60,
        )
        sessions = self.save_draft(self.client_b).content["sessions"]
        self.assertEqual(
            [(s["position"], s["block_name"], s["block_order"]) for s in sessions],
            [(1, "Inicio", 2), (2, "Cuerpo completo", 4),
             (3, "Inicio", 2), (4, "Cuerpo completo", 4)],
        )

    def test_existing_assignment_can_have_no_plan(self):
        assignment = UserRoutineAssignment.objects.create(
            user=self.client_a, trainer=self.coach, routine=self.routine,
            start_date=date(2026, 11, 20), planned_sessions=4, completed_sessions=2,
        )
        self.save_draft()
        self.assertFalse(hasattr(assignment, "personalized_plan"))
        self.assertEqual(assignment.routine_id, self.routine.pk)
        self.assertEqual(assignment.adherence_percentage, 50)

    def test_rejects_blocked_preview_and_excluded_exercise(self):
        with self.assertRaises(ValidationError):
            self.serialize(build_personalization_preview(self.routine, None))
        preview = build_personalization_preview(self.routine, self.profile_a)
        preview["sessions"][0]["exercises"].append(preview["omitted"][0]["row"])
        with self.assertRaisesMessage(ValidationError, "ejercicio excluido"):
            self.serialize(preview)

    def test_rejects_invalid_prescriptions_incompatible_blocks_and_non_json_values(self):
        for change, message in (
            (lambda p: setattr(p["sessions"][0]["exercises"][0], "duration_seconds", 10), "prescripción"),
            (lambda p: setattr(p["sessions"][0]["exercises"][0], "session_id", None), "mezcla"),
            (lambda p: p["warnings"].append(self.routine), "JSON"),
        ):
            with self.subTest(message=message):
                preview = build_personalization_preview(self.routine, self.profile_a)
                change(preview)
                with self.assertRaisesMessage(ValidationError, message):
                    self.serialize(preview)

    def test_server_validates_roles_and_routine_reference(self):
        for arguments in (
            {"client_id": self.coach.pk}, {"trainer_id": self.client_a.pk},
            {"base_routine_id": self.routine.pk + 1}, {"category": "Arnold Split"},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValidationError):
                self.save_draft(**arguments)
        self.assertFalse(PersonalizedRoutinePlan.objects.exists())
