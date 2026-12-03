from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.contrib.auth import get_user_model
from django.test import RequestFactory, SimpleTestCase

from apps.recommendations.services.personalization import build_personalization_preview
from apps.recommendations.views import recommendation_generate_view


def exercise(name, difficulty="PRINCIPIANTE", *, session_id=1, active=True):
    return SimpleNamespace(
        exercise=SimpleNamespace(
            name=name, difficulty=difficulty, muscle_group="PIERNAS", is_active=active
        ),
        session_id=session_id,
        sets=3,
        repetitions=10,
        duration_seconds=None,
        rest_seconds=90,
    )


def profile(days, minutes, level, goal="MANTENIMIENTO"):
    return SimpleNamespace(
        available_days_per_week=days,
        session_time_available_minutes=minutes,
        experience_level=level,
        goal=goal,
        age=32,
        gender="FEMENINO",
        previous_training_days_per_week=2,
    )


class BaseRoutine:
    def __init__(self, sessions, rows):
        self.pk = 1
        self.name = "Full Body"
        self.days_per_week = 3
        self.estimated_duration_minutes = 50
        self.goal = "MANTENIMIENTO"
        self.sessions = Mock()
        self.sessions.order_by.return_value = sessions
        self.routine_exercises = Mock()
        self.routine_exercises.select_related.return_value.order_by.return_value = rows


class PersonalizationTests(SimpleTestCase):
    def setUp(self):
        self.squat = exercise("Sentadilla")
        self.lunge = exercise("Zancada", "INTERMEDIO")
        self.routine = BaseRoutine(
            [SimpleNamespace(pk=1, name="Cuerpo completo")],
            [self.squat, self.lunge],
        )

    def test_same_class_produces_different_previews_in_recommendation_view(self):
        request = RequestFactory().get("/recomendaciones/cliente/")
        user_model = get_user_model()
        request.user = user_model(username="coach", role=user_model.Role.ENTRENADOR)
        client = SimpleNamespace(
            pk=1,
            username="cliente",
            full_name="Cliente de prueba",
            get_role_display=lambda: "Usuario",
            physical_data=SimpleNamespace(bmi=22.82, body_fat_percentage=24),
        )
        routine_manager = Mock()
        routine_manager.filter.return_value.exclude.return_value.exists.return_value = False

        with (
            patch("apps.recommendations.views.PersonalizedRoutinePlan.objects") as plans,
            patch("apps.recommendations.views.Routine.objects", routine_manager),
            patch("apps.recommendations.views.get_object_or_404", return_value=client),
            patch("apps.recommendations.views.get_routine_by_knn_name", return_value=self.routine),
            patch(
                "apps.recommendations.views.recommend_routine",
                return_value={"success": True, "recommended_routine": "Full Body"},
            ) as knn,
        ):
            plans.filter.return_value.order_by.return_value = []
            client.profile = profile(2, 30, "PRINCIPIANTE")
            first = recommendation_generate_view(request, client.username)
            client.profile = profile(3, 50, "INTERMEDIO", "GANANCIA_MUSCULAR")
            client.physical_data = SimpleNamespace(bmi=25.1, body_fat_percentage=21)
            second = recommendation_generate_view(request, client.username)

        for response in (first, second):
            self.assertContains(response, "Full Body")
            self.assertContains(response, "plantilla original")
            self.assertContains(response, "3 series de 10 repeticiones")
            self.assertContains(response, "90 s de descanso")
        self.assertContains(first, "Propuesta de 2 sesiones por semana")
        self.assertContains(first, "Dificultad fuera del nivel")
        self.assertContains(first, "menor que la estimación de la plantilla")
        self.assertContains(second, "Propuesta de 3 sesiones por semana")
        self.assertContains(second, "El objetivo difiere")
        self.assertNotContains(second, "Ejercicios excluidos")
        self.assertEqual(knn.call_count, 2)
        self.assertEqual(self.routine.days_per_week, 3)

    def test_missing_profile_lists_missing_fields(self):
        preview = build_personalization_preview(self.routine, None)
        self.assertEqual(preview["sessions"], [])
        self.assertEqual(len(preview["warnings"]), 4)

    def test_split_with_insufficient_days_does_not_drop_blocks(self):
        self.routine.sessions.order_by.return_value.append(SimpleNamespace(pk=2, name="Segundo"))
        preview = build_personalization_preview(self.routine, profile(1, 50, "INTERMEDIO"))
        self.assertEqual(preview["sessions"], [])
        self.assertIn("Se necesitan 2 días", preview["warnings"][0])

    def test_known_duration_blocks_a_session_that_cannot_fit(self):
        preview = build_personalization_preview(self.routine, profile(3, 5, "INTERMEDIO"))
        self.assertEqual(preview["sessions"], [])
        self.assertTrue(any("no cabe" in warning for warning in preview["warnings"]))

    def test_excluding_an_inactive_exercise_does_not_remove_group_coverage(self):
        self.squat.exercise.is_active = False
        preview = build_personalization_preview(self.routine, profile(2, 50, "PRINCIPIANTE"))
        self.assertEqual(preview["sessions"], [])
        self.assertTrue(any("conservar los grupos" in warning for warning in preview["warnings"]))

    def test_client_role_cannot_open_preview(self):
        request = RequestFactory().get("/recomendaciones/cliente/")
        user_model = get_user_model()
        request.user = user_model(username="cliente", role=user_model.Role.USUARIO)
        self.assertEqual(recommendation_generate_view(request, "cliente").status_code, 403)
