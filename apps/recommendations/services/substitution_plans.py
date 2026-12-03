"""Construcción y validación de propuestas v2 sin persistir ni asignar planes."""

import json
from dataclasses import dataclass
from datetime import datetime

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.utils.dateparse import parse_datetime
from django.utils.timezone import is_aware

from apps.exercises.models import Exercise
from apps.routines.models import Routine

from .personalization import LEVELS, build_personalization_preview
from .personalized_plan import _prescription
from .substitution_rule_store import load_authorized_rules, lock_equivalence_slots
from .substitution_rules import AuthorizationStatus, PILOT_CATEGORY, PILOT_RULES_VERSION


@dataclass(frozen=True)
class SubstitutionSelection:
    rule_id: str
    rule_version: int
    slot_id: int
    original_exercise_id: int
    substitute_exercise_id: int
    confirmed_equipment: tuple[str, ...]
    confirmed_conditions: tuple[str, ...]
    reason: str


def _aware_datetime(value):
    try:
        timestamp = parse_datetime(value) if isinstance(value, str) else value
    except ValueError:
        return None
    return timestamp if isinstance(timestamp, datetime) and is_aware(timestamp) else None


def _authorized_rule(rule_id, version, routine, row, selected_at, candidates):
    rules = [rule for rule in candidates if rule.rule_id == rule_id]
    if len(rules) != 1 or rules[0].status != AuthorizationStatus.AUTHORIZED:
        raise ValidationError("La regla de sustitución no existe o no está autorizada.")
    rule = rules[0]
    if type(version) is not int or rule.version != version:
        raise ValidationError("La versión de la regla de sustitución ha cambiado.")
    if (routine.pk, row.session_id, row.pk) != (rule.routine_id, rule.session_id, rule.original_slot_id):
        raise ValidationError("La regla no corresponde a la rutina, sesión o puesto original.")
    if row.exercise_id != rule.original_exercise_id or rule.original_exercise_id == rule.substitute_exercise_id:
        raise ValidationError("La dirección de la sustitución no está autorizada.")

    authorized_at = _aware_datetime(rule.authorized_at)
    user_model = get_user_model()
    if not (
        authorized_at and authorized_at <= selected_at
        and rule.variant.strip()
        and rule.preserved_function.strip()
        and rule.technical_reason.strip()
        and user_model.objects.filter(pk=rule.authorized_by_id, role=user_model.Role.ENTRENADOR).exists()
    ):
        raise ValidationError("La regla carece de los datos de autorización del entrenador.")
    return rule, authorized_at


def _eligible_prescription(rule, row, substitute, level):
    if substitute is None or not substitute.is_active:
        raise ValidationError("El ejercicio sustituto no existe o está inactivo.")
    if level not in LEVELS or substitute.difficulty not in LEVELS or LEVELS.index(substitute.difficulty) > LEVELS.index(level):
        raise ValidationError("El ejercicio sustituto supera el nivel de experiencia del cliente.")
    original = _prescription(row)
    if tuple(original[key] for key in ("sets", "repetitions", "duration_seconds", "rest_seconds")) != rule.authorized_prescription:
        raise ValidationError("La prescripción original no coincide con la autorizada para esta variante.")
    return original


def authorized_substitution_options(routine, row, level, selected_at):
    """Devuelve únicamente reglas vigentes y elegibles para el puesto excluido."""
    candidates = [
        rule for rule in load_authorized_rules(row.pk)
        if rule.status == AuthorizationStatus.AUTHORIZED and rule.original_slot_id == row.pk
    ]
    exercises = Exercise.objects.in_bulk(rule.substitute_exercise_id for rule in candidates)
    options = []
    for candidate in candidates:
        exercise = exercises.get(candidate.substitute_exercise_id)
        try:
            rule, _ = _authorized_rule(candidate.rule_id, candidate.version, routine, row, selected_at, candidates)
            _eligible_prescription(rule, row, exercise, level)
        except ValidationError:
            continue
        options.append((rule, exercise))
    return options


def _validate_selection(selection, routine, row, substitute, level, selected_at):
    rule, authorized_at = _authorized_rule(
        selection.rule_id, selection.rule_version, routine, row, selected_at, load_authorized_rules(row.pk),
    )
    if (selection.original_exercise_id, selection.substitute_exercise_id) != (
        rule.original_exercise_id, rule.substitute_exercise_id,
    ):
        raise ValidationError("La dirección de la sustitución no está autorizada.")
    original = _eligible_prescription(rule, row, substitute, level)
    if set(selection.confirmed_equipment) != set(rule.required_equipment):
        raise ValidationError("Confirma el equipamiento requerido por la regla.")
    if set(selection.confirmed_conditions) != set(rule.conditions):
        raise ValidationError("Confirma las condiciones de uso de la regla.")
    if not selection.reason.strip():
        raise ValidationError("Indica el motivo de la selección.")

    replacement = {
        **original,
        "exercise_id": substitute.pk,
        "name": substitute.name,
        "muscle_group": substitute.muscle_group,
        "difficulty": substitute.difficulty,
    }
    return replacement, {
        "slot_id": row.pk,
        "session_id": row.session_id,
        "rule_id": rule.rule_id,
        "rule_version": rule.version,
        "original": original,
        "substitute": replacement,
        "variant": rule.variant,
        "preserved_function": rule.preserved_function,
        "technical_reason": rule.technical_reason,
        "authorized_by_id": rule.authorized_by_id,
        "authorized_at": authorized_at.isoformat(),
        "reason": selection.reason.strip(),
        "confirmed_equipment": sorted(rule.required_equipment),
        "confirmed_conditions": sorted(rule.conditions),
    }


def serialize_substitution_plan(*, routine, profile, trainer, selections, selected_at, lock_rules=False):
    """Genera el JSON v2 a partir de elecciones expresas y del catálogo vigente."""
    selected_at = _aware_datetime(selected_at)
    if not trainer.pk or not trainer.is_entrenador or not selected_at:
        raise ValidationError("La selección requiere un entrenador y una fecha válida.")
    if not routine.pk or not routine.is_active or routine.name != PILOT_CATEGORY or (
        Routine.objects.filter(name=PILOT_CATEGORY, is_active=True).exclude(pk=routine.pk).exists()
    ):
        raise ValidationError("El piloto requiere una plantilla Full Body activa y única.")
    if not selections:
        raise ValidationError("El esquema v2 requiere al menos una sustitución explícita.")
    if any(
        not isinstance(selection.rule_id, str)
        or not isinstance(selection.reason, str)
        or any(
            not isinstance(items, tuple) or any(not isinstance(item, str) for item in items)
            for items in (selection.confirmed_equipment, selection.confirmed_conditions)
        )
        or any(
            type(value) is not int or value < 1
            for value in (selection.slot_id, selection.original_exercise_id, selection.substitute_exercise_id)
        )
        for selection in selections
    ):
        raise ValidationError("Los datos de la selección no son válidos.")
    by_slot = {selection.slot_id: selection for selection in selections}
    if len(by_slot) != len(selections):
        raise ValidationError("Un puesto no puede tener más de una sustitución.")
    if lock_rules:
        lock_equivalence_slots(by_slot.keys())

    preview = build_personalization_preview(routine, profile)
    days = preview["available_days"]
    minutes = preview["available_minutes"]
    if not (
        getattr(profile, "user_id", None) and getattr(profile, "goal", None)
        and getattr(profile, "experience_level", None) in LEVELS
        and type(days) is int and 1 <= days <= 7
        and type(minutes) is int and minutes > 0
        and 1 <= routine.days_per_week <= 7 and routine.estimated_duration_minutes > 0
    ):
        raise ValidationError("La plantilla y el perfil deben tener disponibilidad, nivel y objetivo válidos.")
    blocks = preview["base_blocks"]
    if len(blocks) != 1 or not blocks[0]["exercises"] or any(row.session_id is None for row in blocks[0]["exercises"]):
        raise ValidationError("El piloto Full Body requiere un único bloque explícito con ejercicios.")
    block = blocks[0]
    omitted = {item["row"].pk: item["reason"] for item in preview["omitted"]}
    if not by_slot.keys() <= omitted.keys():
        raise ValidationError("Solo se pueden sustituir puestos excluidos de esta plantilla.")

    substitutes = Exercise.objects.in_bulk(selection.substitute_exercise_id for selection in selections)
    exercises, substitutions = [], []
    for row in block["exercises"]:
        if row.pk in by_slot:
            selection = by_slot[row.pk]
            replacement, substitution = _validate_selection(
                selection, routine, row, substitutes.get(selection.substitute_exercise_id),
                profile.experience_level, selected_at,
            )
            exercises.append(replacement)
            substitutions.append({**substitution, "exclusion_reason": omitted[row.pk]})
        elif row.pk not in omitted:
            exercises.append(_prescription(row))

    if len({item["exercise_id"] for item in exercises}) != len(exercises):
        raise ValidationError("La propuesta repite un ejercicio dentro del bloque.")
    if {item["muscle_group"] for item in exercises} != {row.exercise.muscle_group for row in block["exercises"]}:
        raise ValidationError("La propuesta no conserva la cobertura muscular del bloque.")
    if by_slot.keys() != omitted.keys():
        raise ValidationError("Quedan puestos excluidos sin una sustitución autorizada.")
    minimum_seconds = sum(
        item["sets"] * (item["duration_seconds"] or 0) + (item["sets"] - 1) * item["rest_seconds"]
        for item in exercises
    )
    if minimum_seconds >= minutes * 60:
        raise ValidationError("La prescripción supera el tiempo disponible para el bloque.")

    warnings = []
    if profile.goal != routine.goal:
        warnings.append("El objetivo difiere del de la plantilla. Revisa la selección y el volumen.")
    if minutes < routine.estimated_duration_minutes:
        warnings.append("El tiempo disponible es menor que la estimación de la plantilla. Verifica la duración real antes de usar la propuesta.")
    content = {
        "schema_version": 2,
        "rules_version": PILOT_RULES_VERSION,
        "context": {
            "routine_id": routine.pk,
            "routine_name": routine.name,
            "category": PILOT_CATEGORY,
            "client_id": profile.user_id,
            "available_days": days,
            "available_minutes": minutes,
            "experience_level": profile.experience_level,
            "goal": profile.goal,
            "base_days": routine.days_per_week,
            "base_minutes": routine.estimated_duration_minutes,
        },
        "selection": {"trainer_id": trainer.pk, "selected_at": selected_at.isoformat()},
        "sessions": [
            {
                "position": position,
                "block_name": block["name"],
                "block_order": block["exercises"][0].session.order,
                "exercises": exercises,
            }
            for position in range(1, min(days, routine.days_per_week) + 1)
        ],
        "substitutions": substitutions,
        "exclusions": [],
        "warnings": warnings,
    }
    return json.loads(json.dumps(content, allow_nan=False))


def validate_substitution_plan(content, *, routine, profile, trainer, lock_rules=False):
    """Comprueba un borrador v2 regenerándolo con sus selecciones explícitas."""
    if not isinstance(content, dict) or type(content.get("schema_version")) is not int or content["schema_version"] != 2:
        raise ValidationError("Se esperaba una propuesta con esquema v2.")
    try:
        selections = [
            SubstitutionSelection(
                rule_id=item["rule_id"], rule_version=item["rule_version"],
                slot_id=item["slot_id"], original_exercise_id=item["original"]["exercise_id"],
                substitute_exercise_id=item["substitute"]["exercise_id"],
                confirmed_equipment=tuple(item["confirmed_equipment"]),
                confirmed_conditions=tuple(item["confirmed_conditions"]),
                reason=item["reason"],
            )
            for item in content["substitutions"]
        ]
        serialized = json.dumps(content, sort_keys=True, allow_nan=False)
        selected_at = content["selection"]["selected_at"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValidationError("El contenido de la propuesta v2 es incompleto o inválido.") from error

    current = serialize_substitution_plan(
        routine=routine, profile=profile, trainer=trainer, selections=selections, selected_at=selected_at,
        lock_rules=lock_rules,
    )
    if serialized != json.dumps(current, sort_keys=True, allow_nan=False):
        raise ValidationError("La propuesta v2 no coincide con las reglas, el perfil o el catálogo vigentes.")
