"""Modelos de la aplicación de recomendaciones KNN."""

from django.db import models
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db.models import F, Q


class RecommendationEvaluation(models.Model):
    """Evaluación de una recomendación KNN por parte del entrenador (1-5)."""

    class Meta:
        verbose_name = "Evaluación de recomendación"
        verbose_name_plural = "Evaluaciones de recomendaciones"

    RATING_CHOICES = [
        (1, "Muy mala"),
        (2, "Mala"),
        (3, "Regular"),
        (4, "Buena"),
        (5, "Muy buena"),
    ]

    recommendation = models.ForeignKey(
        "Recommendation",
        on_delete=models.CASCADE,
        related_name="evaluations",
    )
    evaluator = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="evaluation_given",
    )
    rating = models.IntegerField(choices=RATING_CHOICES)
    comment = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Evaluación {self.rating}/5 para {self.recommendation.user.username}"


class Recommendation(models.Model):
    """Representa una recomendación KNN generada."""

    class Meta:
        verbose_name = "Recomendación"
        verbose_name_plural = "Recomendaciones"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="recommendations",
    )
    recommended_routine_name = models.CharField("nombre de rutina", max_length=200)
    recommended_routine = models.CharField("rutina sugerida", max_length=200, blank=True)
    knn_peers_count = models.IntegerField("vecinos consultados", default=15)
    recommendation_mode = models.CharField(
        "modo recomendación",
        max_length = 50,
        default="adaptive_v2",
    )
    distance_avg = models.FloatField("distancia promedio", default=0.0)
    votes_distribution = models.JSONField("distribución de votos", default=dict)
    created_at = models.DateTimeField("fecha creación", auto_now_add=True)
    evaluated = models.BooleanField("evaluada", default=False)

    def __str__(self):
        return f"Recomendación para {self.user.username}: {self.recommended_routine_name}"


class EquivalenceQuerySet(models.QuerySet):
    def _reject_write(self, *args, **kwargs):
        raise ValidationError("Usa el servicio de equivalencias para cambiar estos registros.")

    update = bulk_create = bulk_update = delete = _reject_write


class EquivalenceRecord(models.Model):
    objects = EquivalenceQuerySet.as_manager()

    class Meta:
        abstract = True

    def save(self, *args, **kwargs):
        raise ValidationError("Usa el servicio de equivalencias para guardar estos registros.")

    def delete(self, *args, **kwargs):
        raise ValidationError("El historial de equivalencias no se elimina.")

    def _persist(self, **kwargs):
        """Escritura reservada a las operaciones transaccionales del servicio."""
        return super().save(**kwargs)


class ExerciseEquivalenceVersion(EquivalenceRecord):
    class Status(models.TextChoices):
        PENDING = "pending", "Pendiente"
        AUTHORIZED = "authorized", "Autorizada"
        REVOKED = "revoked", "Revocada"

    rule_id = models.UUIDField(editable=False)
    version = models.PositiveIntegerField()
    original_slot = models.ForeignKey("routines.RoutineExercise", on_delete=models.PROTECT)
    substitute = models.ForeignKey("exercises.Exercise", on_delete=models.PROTECT)
    variant = models.CharField(max_length=180)
    preserved_function = models.CharField(max_length=180)
    required_equipment = models.JSONField(default=list, blank=True)
    conditions = models.JSONField(default=list, blank=True)
    technical_reason = models.TextField()
    sets = models.PositiveIntegerField()
    repetitions = models.PositiveIntegerField(null=True, blank=True)
    duration_seconds = models.PositiveIntegerField(null=True, blank=True)
    rest_seconds = models.PositiveIntegerField()
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.PENDING, editable=False)
    proposed_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="+")
    created_at = models.DateTimeField(auto_now_add=True)
    authorized_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="+", null=True, blank=True,
    )
    authorized_at = models.DateTimeField(null=True, blank=True)
    revoked_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="+", null=True, blank=True,
    )
    revoked_at = models.DateTimeField(null=True, blank=True)
    revocation_reason = models.TextField(blank=True)

    class Meta:
        default_permissions = ("view",)
        permissions = (
            ("propose_exercise_equivalence", "Puede proponer equivalencias de ejercicios"),
            ("authorize_exercise_equivalence", "Puede autorizar equivalencias de ejercicios"),
            ("revoke_exercise_equivalence", "Puede revocar equivalencias de ejercicios"),
        )
        constraints = [
            models.UniqueConstraint(fields=("rule_id", "version"), name="exercise_equivalence_rule_version_uniq"),
            models.UniqueConstraint(
                fields=("rule_id",), condition=Q(status="authorized"), name="exercise_equivalence_one_authorized",
            ),
            models.CheckConstraint(
                condition=Q(version__gt=0, sets__gt=0) & (
                    Q(repetitions__isnull=False, repetitions__gt=0, duration_seconds__isnull=True)
                    | Q(repetitions__isnull=True, duration_seconds__isnull=False, duration_seconds__gt=0)
                ),
                name="exercise_equivalence_valid_prescription",
            ),
            models.CheckConstraint(
                condition=(
                    Q(status="pending", authorized_by__isnull=True, authorized_at__isnull=True,
                      revoked_by__isnull=True, revoked_at__isnull=True, revocation_reason="")
                    | Q(status="authorized", authorized_by__isnull=False, authorized_at__isnull=False,
                        revoked_by__isnull=True, revoked_at__isnull=True, revocation_reason="")
                    | (
                        Q(status="revoked", authorized_by__isnull=False, authorized_at__isnull=False,
                          revoked_by__isnull=False, revoked_at__isnull=False, revoked_at__gte=F("authorized_at"))
                        & ~Q(revocation_reason="")
                    )
                ),
                name="exercise_equivalence_status_metadata",
            ),
        ]

    @property
    def authorized_prescription(self):
        return self.sets, self.repetitions, self.duration_seconds, self.rest_seconds


class ExerciseEquivalenceEvent(EquivalenceRecord):
    class Action(models.TextChoices):
        PROPOSE = "propose", "Propuesta"
        AUTHORIZE = "authorize", "Autorización"
        REVOKE = "revoke", "Revocación"

    rule_version = models.ForeignKey(ExerciseEquivalenceVersion, on_delete=models.PROTECT, related_name="events")
    action = models.CharField(max_length=10, choices=Action.choices)
    from_status = models.CharField(max_length=10, choices=ExerciseEquivalenceVersion.Status.choices, blank=True)
    to_status = models.CharField(max_length=10, choices=ExerciseEquivalenceVersion.Status.choices)
    actor = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="+")
    created_at = models.DateTimeField(auto_now_add=True)
    reason = models.TextField()
    context = models.JSONField(default=dict)

    class Meta:
        default_permissions = ("view",)
        ordering = ("created_at", "pk")
        constraints = [
            models.UniqueConstraint(fields=("rule_version", "action"), name="exercise_equivalence_event_action_uniq"),
            models.CheckConstraint(
                condition=~Q(reason="") & (
                    Q(action="propose", from_status="", to_status="pending")
                    | Q(action="authorize", from_status="pending", to_status="authorized")
                    | Q(action="revoke", from_status="authorized", to_status="revoked")
                ),
                name="exercise_equivalence_event_transition",
            ),
        ]
