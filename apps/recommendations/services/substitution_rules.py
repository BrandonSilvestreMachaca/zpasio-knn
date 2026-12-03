"""Registro versionado de equivalencias dirigidas para el piloto Full Body."""

from dataclasses import dataclass
from enum import StrEnum


class AuthorizationStatus(StrEnum):
    PENDING = "pending"
    AUTHORIZED = "authorized"
    REVOKED = "revoked"


@dataclass(frozen=True)
class SubstitutionRule:
    rule_id: str
    version: int
    routine_id: int
    session_id: int
    original_slot_id: int
    original_exercise_id: int
    substitute_exercise_id: int
    variant: str
    preserved_function: str
    required_equipment: tuple[str, ...]
    conditions: tuple[str, ...]
    technical_reason: str
    status: AuthorizationStatus
    authorized_by_id: int | None
    authorized_at: str | None
    # Series, repeticiones, duración en segundos y descanso en segundos.
    authorized_prescription: tuple[int, int | None, int | None, int]


PILOT_CATEGORY = "Full Body"
PILOT_RULES_VERSION = "full-body-substitutions-v1"

