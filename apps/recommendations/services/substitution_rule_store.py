"""Adaptador de versiones autorizadas al contrato del piloto Full Body."""

from django.db.models import Prefetch

from apps.routines.models import RoutineExercise

from ..models import ExerciseEquivalenceEvent, ExerciseEquivalenceVersion
from .substitution_rules import AuthorizationStatus, PILOT_CATEGORY, SubstitutionRule


def lock_equivalence_slots(slot_ids):
    """Comparte el bloqueo de puesto con proponer, autorizar y revocar."""
    list(RoutineExercise.objects.select_for_update().filter(pk__in=slot_ids).order_by("pk").values_list("pk", flat=True))


def load_authorized_rules(slot_id):
    versions = ExerciseEquivalenceVersion.objects.filter(
        original_slot_id=slot_id, status=ExerciseEquivalenceVersion.Status.AUTHORIZED,
        original_slot__routine__name=PILOT_CATEGORY, original_slot__routine__is_active=True,
        original_slot__session__isnull=False,
    ).select_related("original_slot", "original_slot__session").prefetch_related(Prefetch(
        "events", queryset=ExerciseEquivalenceEvent.objects.filter(action=ExerciseEquivalenceEvent.Action.PROPOSE),
        to_attr="proposal_events",
    )).order_by("pk")
    rules = []
    for version in versions:
        slot = version.original_slot
        context = {
            "routine_id": slot.routine_id, "session_id": slot.session_id, "original_exercise_id": slot.exercise_id,
        }
        if (
            slot.session.routine_id != slot.routine_id
            or len(version.proposal_events) != 1
            or version.proposal_events[0].context != context
        ):
            continue
        rules.append(SubstitutionRule(
            rule_id=str(version.rule_id), version=version.version, **context, original_slot_id=slot.pk,
            substitute_exercise_id=version.substitute_id, variant=version.variant,
            preserved_function=version.preserved_function, required_equipment=tuple(version.required_equipment),
            conditions=tuple(version.conditions), technical_reason=version.technical_reason,
            status=AuthorizationStatus.AUTHORIZED, authorized_by_id=version.authorized_by_id,
            authorized_at=version.authorized_at.isoformat() if version.authorized_at else None,
            authorized_prescription=version.authorized_prescription,
        ))
    return rules
