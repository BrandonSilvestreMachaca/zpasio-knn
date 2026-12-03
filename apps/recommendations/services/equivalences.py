"""Operaciones transaccionales de equivalencias, sin conexión al motor KNN."""

from uuid import UUID

from django.contrib.auth import get_user_model
from django.core.exceptions import PermissionDenied, ValidationError
from django.db import transaction
from django.utils import timezone

from apps.routines.models import Routine, RoutineExercise

from ..models import ExerciseEquivalenceEvent, ExerciseEquivalenceVersion
from .personalized_plan import _prescription
from .substitution_rules import PILOT_CATEGORY


def _trainer_with_permission(actor, action):
    if not getattr(actor, "is_authenticated", False):
        raise PermissionDenied("Se requiere un entrenador autenticado.")
    user_model = get_user_model()
    trainer = user_model.objects.filter(
        pk=getattr(actor, "pk", None), role=user_model.Role.ENTRENADOR, is_active=True,
    ).first()
    if trainer is None or not trainer.has_perm(f"recommendations.{action}_exercise_equivalence"):
        raise PermissionDenied("Se requiere un entrenador activo con el permiso de equivalencias correspondiente.")
    return trainer


def _required_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"Indica {label}.")
    return value.strip()


def _confirmed_requirements(values, label):
    if not isinstance(values, (list, tuple)):
        raise ValidationError(f"Especifica explícitamente {label}, aunque la lista esté vacía.")
    items = [_required_text(value, label) for value in values]
    if len(set(items)) != len(items):
        raise ValidationError(f"Elimina los elementos repetidos en {label}.")
    return items


def _validate_context(version):
    slot = version.original_slot
    routine = slot.routine
    if (
        routine.name != PILOT_CATEGORY or not routine.is_active
        or not slot.session_id or slot.session.routine_id != routine.pk
        or routine.sessions.count() != 1
        or routine.routine_exercises.filter(session__isnull=True).exists()
        or Routine.objects.filter(name=PILOT_CATEGORY, is_active=True).exclude(pk=routine.pk).exists()
    ):
        raise ValidationError("El puesto debe pertenecer al bloque explícito de una única plantilla Full Body activa.")
    if slot.exercise_id == version.substitute_id:
        raise ValidationError("El ejercicio sustituto debe ser diferente del original.")
    if not version.substitute.is_active:
        raise ValidationError("El ejercicio sustituto debe estar activo.")
    original = _prescription(slot)
    expected = tuple(original[key] for key in ("sets", "repetitions", "duration_seconds", "rest_seconds"))
    if version.authorized_prescription != expected:
        raise ValidationError("La prescripción debe coincidir exactamente con la del puesto original.")


def _record_event(version, action, previous_status, actor, reason):
    if action == ExerciseEquivalenceEvent.Action.PROPOSE:
        context = _slot_context(version.original_slot)
    else:
        context = version.events.get(action=ExerciseEquivalenceEvent.Action.PROPOSE).context
    event = ExerciseEquivalenceEvent(
        rule_version=version, action=action, from_status=previous_status,
        to_status=version.status, actor=actor, reason=reason, context=context,
    )
    event._persist(force_insert=True)


def _slot_context(slot):
    return {"routine_id": slot.routine_id, "session_id": slot.session_id, "original_exercise_id": slot.exercise_id}


def _locked_version(version_id):
    slot_id = ExerciseEquivalenceVersion.objects.values_list("original_slot_id", flat=True).get(pk=version_id)
    RoutineExercise.objects.select_for_update().get(pk=slot_id)
    return ExerciseEquivalenceVersion.objects.select_for_update().get(pk=version_id)


@transaction.atomic
def propose_equivalence(
    *, actor, rule_id, version, original_slot_id, substitute_id, variant,
    preserved_function, required_equipment, conditions, technical_reason, prescription, expected_context=None,
):
    """Registra una versión pendiente. Reenviar la misma propuesta es idempotente."""
    trainer = _trainer_with_permission(actor, "propose")
    try:
        rule_id = UUID(str(rule_id))
    except (TypeError, ValueError) as error:
        raise ValidationError("El identificador de la regla debe ser un UUID válido.") from error
    if type(version) is not int or version < 1:
        raise ValidationError("La versión debe ser un entero positivo.")
    if not isinstance(prescription, (list, tuple)) or len(prescription) != 4 or any(
        value is not None and type(value) is not int for value in prescription
    ):
        raise ValidationError("Indica una prescripción válida con sus cuatro campos.")
    sets, repetitions, duration_seconds, rest_seconds = prescription
    slot = RoutineExercise.objects.select_for_update().get(pk=original_slot_id)
    if expected_context is not None and _slot_context(slot) != expected_context:
        raise ValidationError("El ejercicio original o el contexto del puesto cambió desde la revisión.")
    fields = {
        "original_slot_id": slot.pk,
        "substitute_id": substitute_id,
        "variant": _required_text(variant, "la variante"),
        "preserved_function": _required_text(preserved_function, "la función preservada"),
        "required_equipment": _confirmed_requirements(required_equipment, "el equipamiento"),
        "conditions": _confirmed_requirements(conditions, "las condiciones"),
        "technical_reason": _required_text(technical_reason, "el motivo técnico"),
        "sets": sets,
        "repetitions": repetitions,
        "duration_seconds": duration_seconds,
        "rest_seconds": rest_seconds,
        "proposed_by_id": trainer.pk,
    }
    versions = ExerciseEquivalenceVersion.objects.filter(rule_id=rule_id)
    existing = versions.filter(version=version).first()
    if existing:
        if all(getattr(existing, key) == value for key, value in fields.items()):
            return existing
        raise ValidationError("Esta versión ya existe con otra propuesta.")
    latest = versions.order_by("-version").first()
    if latest:
        proposed_context = latest.events.get(action=ExerciseEquivalenceEvent.Action.PROPOSE).context
        if (
            (latest.original_slot_id, latest.substitute_id) != (slot.pk, substitute_id)
            or proposed_context != _slot_context(slot)
        ):
            raise ValidationError("Una regla conserva la dirección y el puesto original entre versiones.")
    if version != (latest.version + 1 if latest else 1):
        raise ValidationError("La versión debe continuar la secuencia de la regla.")

    proposal = ExerciseEquivalenceVersion(rule_id=rule_id, version=version, **fields)
    proposal.full_clean()
    _validate_context(proposal)
    proposal._persist(force_insert=True)
    _record_event(proposal, ExerciseEquivalenceEvent.Action.PROPOSE, "", trainer, proposal.technical_reason)
    return proposal


@transaction.atomic
def authorize_equivalence(*, actor, version_id, reason=None):
    trainer = _trainer_with_permission(actor, "authorize")
    version = _locked_version(version_id)
    if version.status == version.Status.AUTHORIZED:
        return version
    if version.status != version.Status.PENDING:
        raise ValidationError("Solo se puede autorizar una versión pendiente.")
    siblings = ExerciseEquivalenceVersion.objects.filter(rule_id=version.rule_id).exclude(pk=version.pk)
    if siblings.filter(status=version.Status.AUTHORIZED).exists():
        raise ValidationError("Revoca la versión autorizada antes de autorizar otra.")
    if siblings.filter(version__gt=version.version).exists():
        raise ValidationError("Hay una propuesta más reciente para esta regla.")
    _validate_context(version)
    proposed_context = version.events.get(action=ExerciseEquivalenceEvent.Action.PROPOSE).context
    if _slot_context(version.original_slot) != proposed_context:
        raise ValidationError("El ejercicio original o el contexto del puesto cambió desde la propuesta.")
    _required_text(version.variant, "la variante")
    _required_text(version.preserved_function, "la función preservada")
    _required_text(version.technical_reason, "el motivo técnico")
    _confirmed_requirements(version.required_equipment, "el equipamiento")
    _confirmed_requirements(version.conditions, "las condiciones")
    reason = version.technical_reason if reason is None else _required_text(reason, "el motivo de autorización")

    version.status = version.Status.AUTHORIZED
    version.authorized_by = trainer
    version.authorized_at = timezone.now()
    version.full_clean()
    version._persist(update_fields=("status", "authorized_by", "authorized_at"))
    _record_event(version, ExerciseEquivalenceEvent.Action.AUTHORIZE, version.Status.PENDING, trainer, reason)
    return version


@transaction.atomic
def revoke_equivalence(*, actor, version_id, reason):
    trainer = _trainer_with_permission(actor, "revoke")
    reason = _required_text(reason, "el motivo de revocación")
    version = _locked_version(version_id)
    if version.status == version.Status.REVOKED and (version.revoked_by_id, version.revocation_reason) == (trainer.pk, reason):
        return version
    if version.status != version.Status.AUTHORIZED:
        raise ValidationError("Solo se puede revocar una versión autorizada.")
    version.status = version.Status.REVOKED
    version.revoked_by = trainer
    version.revoked_at = timezone.now()
    version.revocation_reason = reason
    version.full_clean()
    version._persist(update_fields=("status", "revoked_by", "revoked_at", "revocation_reason"))
    _record_event(version, ExerciseEquivalenceEvent.Action.REVOKE, version.Status.AUTHORIZED, trainer, reason)
    return version
