"""Construye una vista previa de solo lectura a partir de una rutina base."""

from apps.profiles.models import Profile


LEVELS = tuple(Profile.ExperienceLevel.values)


def build_personalization_preview(routine, profile):
    """Adapta frecuencia y selección usando las prescripciones del catálogo."""
    blocks = {
        session.pk: {"name": session.name, "exercises": []}
        for session in routine.sessions.order_by("order", "pk")
    }
    base_blocks = list(blocks.values())
    loose = {"name": "Sesión general", "exercises": []}
    for row in routine.routine_exercises.select_related("exercise").order_by("order", "pk"):
        blocks.get(row.session_id, loose)["exercises"].append(row)
    if loose["exercises"]:
        base_blocks.append(loose)

    preview = {
        "base_days": routine.days_per_week,
        "base_minutes": routine.estimated_duration_minutes,
        "available_days": getattr(profile, "available_days_per_week", None),
        "available_minutes": getattr(profile, "session_time_available_minutes", None),
        "base_blocks": base_blocks,
        "sessions": [],
        "omitted": [],
        "warnings": [],
    }
    warnings = preview["warnings"]
    days = preview["available_days"]
    minutes = preview["available_minutes"]
    level = getattr(profile, "experience_level", None)
    goal = getattr(profile, "goal", None)
    if days is None:
        warnings.append("Faltan los días disponibles por semana.")
    if minutes is None:
        warnings.append("Faltan los minutos disponibles por sesión.")
    if level not in LEVELS:
        warnings.append("Falta un nivel de experiencia válido.")
    if not goal:
        warnings.append("Falta el objetivo de entrenamiento.")
    if warnings:
        return preview

    if goal != routine.goal:
        warnings.append("El objetivo difiere del de la plantilla. Revisa la selección y el volumen.")
    if not base_blocks or (blocks and loose["exercises"]):
        warnings.append("La plantilla está vacía o contiene ejercicios sin sesión asignada en una rutina dividida.")
        return preview

    cycle_days = len(base_blocks)
    day_limit = min(days, routine.days_per_week)
    cycles = day_limit // cycle_days
    if not cycles:
        warnings.append(
            f"Se necesitan {cycle_days} días para cubrir un ciclo completo. "
            f"El límite entre la plantilla y la disponibilidad es de {day_limit}."
        )
        return preview
    if day_limit % cycle_days:
        warnings.append("Se usan ciclos completos para mantener la cobertura de todos los bloques.")

    if minutes < routine.estimated_duration_minutes:
        warnings.append(
            "El tiempo disponible es menor que la estimación de la plantilla. "
            "Verifica la duración real antes de usar la propuesta."
        )

    proposed_blocks = []
    blocked = False
    max_difficulty = LEVELS.index(level)
    for block in base_blocks:
        kept = []
        for row in block["exercises"]:
            exercise = row.exercise
            if not exercise.is_active:
                reason = "Ejercicio inactivo en el catálogo"
            elif exercise.difficulty not in LEVELS or LEVELS.index(exercise.difficulty) > max_difficulty:
                reason = "Dificultad fuera del nivel de experiencia registrado"
            else:
                kept.append(row)
                continue
            preview["omitted"].append({"block": block["name"], "row": row, "reason": reason})

        target_groups = {row.exercise.muscle_group for row in block["exercises"]}
        covered_groups = {row.exercise.muscle_group for row in kept}
        if not kept or target_groups - covered_groups:
            warnings.append(f'{block["name"]} requiere revisión para conservar los grupos de la plantilla.')
            blocked = True
            continue

        # Solo se conoce la duración de ejercicios cronometrados y descansos entre series.
        minimum_seconds = sum(
            row.sets * (row.duration_seconds or 0) + (row.sets - 1) * row.rest_seconds
            for row in kept
        )
        if minimum_seconds >= minutes * 60:
            warnings.append(f'{block["name"]} no cabe con la prescripción del catálogo en el tiempo disponible.')
            blocked = True
        proposed_blocks.append({"name": block["name"], "exercises": kept})

    if not blocked:
        preview["sessions"] = proposed_blocks * cycles
    return preview
