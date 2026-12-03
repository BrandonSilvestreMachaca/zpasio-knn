"""Panel de diagnóstico y optimización de base de datos (solo administradores)."""

import time
from datetime import date

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.db import connection, connections
from django.db.migrations.executor import MigrationExecutor
from django.http import HttpResponseForbidden
from django.shortcuts import render
from django.utils.translation import gettext_lazy as _

from apps.accounts.models import CustomUser
from apps.assessments.models import EvaluationResult, PhysicalEvaluation
from apps.exercises.models import Exercise
from apps.profiles.models import PhysicalData, Profile
from apps.routines.models import (
    Routine,
    RoutineExercise,
    RoutineSession,
    UserRoutineAssignment,
)


def _is_superuser(user):
    return user.is_authenticated and user.is_superuser


def superuser_required(view_func):
    """Decorator que requiere superusuario, retorna 403 para usuarios autenticados no autorizados."""
    @login_required
    def _wrapped(request, *args, **kwargs):
        if not request.user.is_superuser:
            return HttpResponseForbidden()
        return view_func(request, *args, **kwargs)
    return _wrapped


def _get_db_info():
    """Obtiene información de la conexión a la base de datos."""
    db_settings = settings.DATABASES["default"]
    conn = connections["default"]
    return {
        "engine": db_settings["ENGINE"],
        "name": db_settings["NAME"],
        "host": db_settings.get("HOST", ""),
        "port": db_settings.get("PORT", ""),
        "vendor": conn.vendor,
        "display_name": conn.display_name,
    }


def _get_migration_status():
    """Verifica el estado de las migraciones."""
    executor = MigrationExecutor(connections["default"])
    plan = executor.migration_plan(executor.loader.graph.leaf_nodes())
    applied = set(executor.loader.applied_migrations)
    return {
        "total_migrations": len(executor.loader.graph.nodes),
        "applied_migrations": len(applied),
        "unapplied_migrations": len(plan),
        "is_synced": len(plan) == 0,
    }


def _get_record_counts():
    """Obtiene conteo de registros por modelo principal."""
    return {
        "users": CustomUser.objects.count(),
        "profiles": Profile.objects.count(),
        "physical_data": PhysicalData.objects.count(),
        "exercises": Exercise.objects.count(),
        "routines": Routine.objects.count(),
        "routine_sessions": RoutineSession.objects.count(),
        "routine_exercises": RoutineExercise.objects.count(),
        "assignments": UserRoutineAssignment.objects.count(),
        "evaluations": PhysicalEvaluation.objects.count(),
        "evaluation_results": EvaluationResult.objects.count(),
    }


def _run_query_test(query_func, description):
    """Ejecuta una consulta de prueba y mide tiempo y consultas."""
    from django.db import reset_queries

    reset_queries()
    start = time.perf_counter()
    try:
        result = query_func()
        elapsed = (time.perf_counter() - start) * 1000  # ms
        query_count = len(connection.queries)
        return {
            "description": description,
            "success": True,
            "time_ms": round(elapsed, 2),
            "query_count": query_count,
            "result_count": len(result) if hasattr(result, "__len__") else 1,
        }
    except Exception as e:
        elapsed = (time.perf_counter() - start) * 1000
        return {
            "description": description,
            "success": False,
            "time_ms": round(elapsed, 2),
            "query_count": len(connection.queries),
            "error": str(e),
        }


def _get_optimization_tests():
    """Ejecuta pruebas de consultas optimizadas."""
    tests = []

    # Test 1: Usuario con asignaciones y rutinas (select_related + prefetch)
    def test_user_assignments():
        return list(
            UserRoutineAssignment.objects.select_related(
                "routine", "trainer", "initial_evaluation", "final_evaluation"
            )
            .prefetch_related(
                "routine__sessions__routine_exercises__exercise",
                "routine__routine_exercises__exercise",
            )
            .filter(user_id=1)[:5]
        )

    tests.append(_run_query_test(test_user_assignments, "Asignaciones de usuario con relaciones"))

    # Test 2: Rutinas activas con ejercicios
    def test_active_routines():
        return list(
            Routine.objects.filter(is_active=True)
            .prefetch_related("sessions__routine_exercises__exercise", "routine_exercises__exercise")[:10]
        )

    tests.append(_run_query_test(test_active_routines, "Rutinas activas con sesiones y ejercicios"))

    # Test 3: Evaluaciones con resultados
    def test_evaluations():
        return list(
            PhysicalEvaluation.objects.select_related("user", "trainer")
            .prefetch_related("results")
            .filter(user_id=1)[:5]
        )

    tests.append(_run_query_test(test_evaluations, "Evaluaciones con resultados"))

    # Test 4: N+1 problemático (sin optimización)
    def test_n_plus_one():
        assignments = UserRoutineAssignment.objects.filter(user_id=1)[:5]
        for a in assignments:
            _ = a.routine.name
            _ = a.trainer.username
        return assignments

    tests.append(_run_query_test(test_n_plus_one, "N+1 sin optimización (comparativa)"))

    # Test 5: Asignaciones optimizadas (con select_related)
    def test_optimized():
        assignments = UserRoutineAssignment.objects.select_related("routine", "trainer").filter(user_id=1)[:5]
        for a in assignments:
            _ = a.routine.name
            _ = a.trainer.username
        return assignments

    tests.append(_run_query_test(test_optimized, "Optimizado con select_related"))

    return tests


@superuser_required
def db_diagnostic_view(request):
    """Panel de diagnóstico de base de datos (solo superusuarios)."""
    db_info = _get_db_info()
    migration_status = _get_migration_status()
    record_counts = _get_record_counts()
    optimization_tests = _get_optimization_tests()

    # Verificar índices implementados
    implemented_indexes = [
        "routine_active_name_idx (Routine: is_active, name)",
        "routine_session_order_idx (RoutineSession: routine, order)",
        "routine_ex_routine_order_idx (RoutineExercise: routine, order)",
        "routine_ex_session_order_idx (RoutineExercise: session, order)",
        "assignment_user_start_idx (UserRoutineAssignment: user, start_date)",
        "assignment_user_status_idx (UserRoutineAssignment: user, status)",
        "assignment_routine_idx (UserRoutineAssignment: routine)",
        "assignment_trainer_idx (UserRoutineAssignment: trainer)",
        "eval_user_conducted_idx (PhysicalEvaluation: user, conducted_at)",
        "eval_trainer_idx (PhysicalEvaluation: trainer)",
        "eval_type_idx (PhysicalEvaluation: evaluation_type)",
        "eval_result_eval_idx (EvaluationResult: evaluation)",
    ]

    context = {
        "db_info": db_info,
        "migration_status": migration_status,
        "record_counts": record_counts,
        "optimization_tests": optimization_tests,
        "implemented_indexes": implemented_indexes,
        "diagnosis_date": date.today(),
    }
    return render(request, "admin/db_diagnostic.html", context)