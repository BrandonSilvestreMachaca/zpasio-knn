"""Serialización y persistencia de borradores de personalización."""

import json

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError

from apps.profiles.models import Profile
from apps.routines.models import PersonalizedRoutinePlan, Routine

from .personalization import build_personalization_preview
from .routine_mapping import KNN_TO_ROUTINE_NAME_MAP, get_routine_by_knn_name


def _exercise_snapshot(row):
    exercise = row.exercise
    return {
        "exercise_id": exercise.pk,
        "name": exercise.name,
        "muscle_group": exercise.muscle_group,
        "difficulty": exercise.difficulty,
    }


def _exercise_key(row):
    return row.exercise.pk if row.exercise.pk is not None else row.exercise.name


def _prescription(row):
    counts = (row.order, row.sets, row.rest_seconds)
    measures = (row.repetitions, row.duration_seconds)
    present = [value for value in measures if value is not None]
    if (
        any(type(value) is not int or value < 0 for value in counts)
        or row.sets < 1
        or len(present) != 1
        or type(present[0]) is not int
        or present[0] < 1
    ):
        raise ValidationError("La propuesta contiene una prescripción incompleta o incoherente.")
    return {
        **_exercise_snapshot(row),
        "order": row.order,
        "sets": row.sets,
        "repetitions": row.repetitions,
        "duration_seconds": row.duration_seconds,
        "rest_seconds": row.rest_seconds,
        "unit": "repetitions" if row.repetitions is not None else "seconds",
    }


def serialize_personalization_preview(preview, *, routine, profile, category):
    """Copia la propuesta generada en el servidor a valores JSON independientes."""
    sessions = preview["sessions"]
    base_blocks = preview["base_blocks"]
    limits = (preview["available_days"], preview["base_days"], preview["available_minutes"])
    if (
        not sessions
        or not base_blocks
        or any(type(value) is not int or value < 1 for value in limits)
        or len(sessions) % len(base_blocks)
        or len(sessions) > min(limits[:2])
    ):
        raise ValidationError("La propuesta debe contener sesiones válidas que formen ciclos completos.")

    base_kinds = {
        row.session_id is None
        for block in base_blocks
        for row in block["exercises"]
    }
    if len(base_kinds) > 1:
        raise ValidationError("La propuesta mezcla ejercicios con y sin bloque.")

    excluded_keys = {_exercise_key(item["row"]) for item in preview["omitted"]}
    serialized_sessions = []
    for index, block in enumerate(sessions):
        original = base_blocks[index % len(base_blocks)]
        rows = block["exercises"]
        if any(_exercise_key(row) in excluded_keys for row in rows):
            raise ValidationError("Un ejercicio excluido aparece dentro de la propuesta.")
        expected = [
            row for row in original["exercises"] if _exercise_key(row) not in excluded_keys
        ]
        if not rows or block["name"] != original["name"] or list(rows) != expected:
            raise ValidationError("Los ejercicios y el orden deben corresponder a los bloques de la plantilla.")
        if len({row.session_id for row in rows}) != 1 or any(
            row.routine_id != routine.pk for row in rows
        ):
            raise ValidationError("Una sesión mezcla ejercicios de distintos bloques o rutinas.")
        serialized_sessions.append({
            "position": index + 1,
            "block_name": block["name"],
            "block_order": rows[0].session.order if rows[0].session_id is not None else 1,
            "exercises": [_prescription(row) for row in rows],
        })

    content = {
        "schema_version": 1,
        "rules_version": "personalization-v1",
        "context": {
            "routine_name": routine.name,
            "category": category,
            "available_days": preview["available_days"],
            "available_minutes": preview["available_minutes"],
            "experience_level": profile.experience_level,
            "goal": profile.goal,
            "base_days": preview["base_days"],
            "base_minutes": preview["base_minutes"],
        },
        "sessions": serialized_sessions,
        "exclusions": [
            {**_exercise_snapshot(item["row"]), "block_name": item["block"], "reason": item["reason"]}
            for item in preview["omitted"]
        ],
        "warnings": list(preview["warnings"]),
    }
    try:
        return json.loads(json.dumps(content, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValidationError("La propuesta contiene valores que no se pueden guardar como JSON.") from exc


def save_personalized_routine_draft(*, client_id, trainer_id, base_routine_id, category):
    """Guarda un borrador a partir de una categoría obtenida por el servidor."""
    user_model = get_user_model()
    client = user_model.objects.filter(pk=client_id, role=user_model.Role.USUARIO).first()
    trainer = user_model.objects.filter(pk=trainer_id, role=user_model.Role.ENTRENADOR).first()
    if client is None or trainer is None:
        raise ValidationError("Se requiere un cliente y un entrenador válidos.")

    base_routine = get_routine_by_knn_name(category)
    if (
        base_routine is None
        or base_routine.pk != base_routine_id
        or Routine.objects.filter(name=KNN_TO_ROUTINE_NAME_MAP[category], is_active=True)
        .exclude(pk=base_routine_id).exists()
    ):
        raise ValidationError("La categoría debe corresponder a una plantilla activa y única.")
    profile = Profile.objects.filter(user=client).first()
    preview = build_personalization_preview(base_routine, profile)
    content = serialize_personalization_preview(
        preview, routine=base_routine, profile=profile, category=category,
    )
    plan = PersonalizedRoutinePlan(
        client=client, trainer=trainer, base_routine=base_routine, content=content,
    )
    plan.full_clean()
    plan.save()
    return plan
