"""Modelos del módulo de seguimiento y evolución del entrenamiento de Zpasio."""

from datetime import timedelta

from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.utils import timezone
from django.utils.translation import gettext_lazy as _


class RoutineTracking(models.Model):
    """Seguimiento de una rutina asignada durante un periodo (inicialmente 30 días)."""

    class Status(models.TextChoices):
        EN_SEGUIMIENTO = "EN_SEGUIMIENTO", _("En seguimiento")
        EVALUACION_PENDIENTE = "EVALUACION_PENDIENTE", _("Evaluación pendiente")
        EVALUADO = "EVALUADO", _("Evaluado")
        RUTINA_MANTENIDA = "RUTINA_MANTENIDA", _("Rutina mantenida")
        RUTINA_AJUSTADA = "RUTINA_AJUSTADA", _("Rutina ajustada")
        REQUIERE_REVISION = "REQUIERE_REVISION", _("Requiere revisión")

    assignment = models.OneToOneField(
        "routines.UserRoutineAssignment",
        on_delete=models.PROTECT,
        related_name="tracking",
        verbose_name=_("asignación de rutina"),
        help_text=_("Asignación de rutina a la que pertenece este seguimiento."),
    )

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="routine_trackings",
        verbose_name=_("usuario"),
    )

    trainer = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="trackings_created",
        verbose_name=_("entrenador responsable"),
        help_text=_("Entrenador que supervisa este seguimiento."),
    )

    start_date = models.DateField(
        _("fecha de inicio"),
        help_text=_("Fecha en la que comienza el periodo de seguimiento."),
    )

    expected_evaluation_date = models.DateField(
        _("fecha prevista de evaluación"),
        editable=False,
        help_text=_("Calculada automáticamente (30 días desde el inicio)."),
    )

    planned_duration_days = models.PositiveIntegerField(
        _("duración prevista (días)"),
        default=30,
        validators=[MinValueValidator(1), MaxValueValidator(365)],
        help_text=_("Duración del periodo de seguimiento en días."),
    )

    status = models.CharField(
        _("estado"),
        max_length=30,
        choices=Status.choices,
        default=Status.EN_SEGUIMIENTO,
    )

    observations = models.TextField(
        _("observaciones"),
        blank=True,
        help_text=_("Observaciones generales del entrenador sobre el seguimiento."),
    )

    closed_at = models.DateTimeField(
        _("fecha de cierre"),
        null=True,
        blank=True,
        help_text=_("Fecha en la que se cerró el seguimiento."),
    )

    created_at = models.DateTimeField(_("creado"), auto_now_add=True)
    updated_at = models.DateTimeField(_("actualizado"), auto_now=True)

    class Meta:
        verbose_name = _("seguimiento de rutina")
        verbose_name_plural = _("seguimientos de rutina")
        ordering = ("-start_date", "-created_at")
        indexes = [
            models.Index(fields=("user", "start_date"), name="tracking_user_start_idx"),
            models.Index(fields=("trainer",), name="tracking_trainer_idx"),
            models.Index(fields=("status",), name="tracking_status_idx"),
            models.Index(fields=("trainer", "status"), name="tracking_trainer_status_idx"),
            models.Index(fields=("expected_evaluation_date",), name="tracking_expected_eval_idx"),
            models.Index(fields=("trainer", "expected_evaluation_date"), name="tracking_trainer_expected_idx"),
        ]

    def __str__(self):
        return f"Seguimiento de {self.user} — {self.assignment.routine.name} ({self.start_date})"

    def clean(self):
        super().clean()
        if self.trainer_id and getattr(self.trainer, "role", None) != "ENTRENADOR":
            raise ValidationError(
                {"trainer": _("El entrenador responsable debe tener rol ENTRENADOR.")}
            )
        if self.user_id and getattr(self.user, "role", None) != "USUARIO":
            raise ValidationError(
                {"user": _("El usuario debe tener rol USUARIO.")}
            )
        if self.assignment_id:
            if self.assignment.user_id != self.user_id:
                raise ValidationError(
                    {"assignment": _("La asignación debe pertenecer al mismo usuario.")}
                )
            if self.assignment.trainer_id != self.trainer_id:
                raise ValidationError(
                    {"assignment": _("La asignación debe pertenecer al mismo entrenador.")}
                )
        if self.expected_evaluation_date and self.start_date:
            expected = self.start_date + timedelta(days=self.planned_duration_days)
            if self.expected_evaluation_date != expected:
                raise ValidationError(
                    {
                        "expected_evaluation_date": _(
                            "La fecha prevista debe ser la fecha de inicio más la duración prevista."
                        )
                    }
                )

    def save(self, *args, **kwargs):
        if self.start_date and not self.expected_evaluation_date:
            self.expected_evaluation_date = self.start_date + timedelta(
                days=self.planned_duration_days
            )
        if self.status in (
            self.Status.EVALUADO,
            self.Status.RUTINA_MANTENIDA,
            self.Status.RUTINA_AJUSTADA,
            self.Status.REQUIERE_REVISION,
        ) and not self.closed_at:
            self.closed_at = timezone.now()
        super().save(*args, **kwargs)

    @property
    def days_elapsed(self) -> int:
        """Días transcurridos desde el inicio hasta hoy o hasta el cierre."""
        end = self.closed_at.date() if self.closed_at else timezone.now().date()
        delta = end - self.start_date
        return max(0, delta.days)

    @property
    def is_overdue(self) -> bool:
        """True si la fecha prevista de evaluación ya pasó y no está evaluado."""
        if self.status in (
            self.Status.EVALUADO,
            self.Status.RUTINA_MANTENIDA,
            self.Status.RUTINA_AJUSTADA,
            self.Status.REQUIERE_REVISION,
        ):
            return False
        return timezone.now().date() > self.expected_evaluation_date

    @property
    def progress_percentage(self) -> float | None:
        """Porcentaje de progreso del periodo (0-100)."""
        if self.planned_duration_days == 0:
            return None
        pct = (self.days_elapsed / self.planned_duration_days) * 100
        return round(min(100, max(0, pct)), 1)

    @property
    def planned_sessions(self) -> int:
        """Sesiones planificadas desde la asignación relacionada."""
        return self.assignment.planned_sessions or 0

    @property
    def completed_sessions(self) -> int:
        """Sesiones realizadas desde la asignación relacionada."""
        return self.assignment.completed_sessions or 0

    @property
    def adherence_percentage(self):
        """Porcentaje de adherencia desde la asignación relacionada."""
        return self.assignment.adherence_percentage

    @property
    def initial_evaluation(self):
        """Evaluación inicial desde la asignación relacionada."""
        return self.assignment.initial_evaluation

    @property
    def final_evaluation(self):
        """Evaluación final desde la asignación relacionada."""
        return self.assignment.final_evaluation


class ProgressRecord(models.Model):
    """Registro de evolución durante el periodo de seguimiento."""

    class RecordType(models.TextChoices):
        OBSERVACION = "OBSERVACION", _("Observación")
        RENDIMIENTO = "RENDIMIENTO", _("Rendimiento")
        INCIDENCIA = "INCIDENCIA", _("Incidencia")
        MEDICION = "MEDICION", _("Medición")
        OTRO = "OTRO", _("Otro")

    tracking = models.ForeignKey(
        RoutineTracking,
        on_delete=models.CASCADE,
        related_name="progress_records",
        verbose_name=_("seguimiento"),
    )

    recorded_at = models.DateTimeField(
        _("fecha del registro"),
        default=timezone.now,
    )

    record_type = models.CharField(
        _("tipo de registro"),
        max_length=20,
        choices=RecordType.choices,
        default=RecordType.OBSERVACION,
    )

    indicator = models.CharField(
        _("indicador"),
        max_length=120,
        blank=True,
        help_text=_("Nombre del indicador medido (ej. peso, plancha, flexiones)."),
    )

    value = models.DecimalField(
        _("valor"),
        max_digits=10,
        decimal_places=2,
        null=True,
        blank=True,
        help_text=_("Valor numérico del indicador (opcional)."),
    )

    unit = models.CharField(
        _("unidad"),
        max_length=30,
        blank=True,
        help_text=_("Unidad de medida (ej. kg, repeticiones, segundos)."),
    )

    observations = models.TextField(
        _("observaciones"),
        blank=True,
    )

    recorded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="progress_records_created",
        verbose_name=_("registrado por"),
    )

    class Meta:
        verbose_name = _("registro de progreso")
        verbose_name_plural = _("registros de progreso")
        ordering = ("-recorded_at",)
        indexes = [
            models.Index(fields=("tracking", "recorded_at"), name="progress_tracking_date_idx"),
            models.Index(fields=("record_type",), name="progress_type_idx"),
            models.Index(fields=("indicator", "unit", "recorded_at"), name="prog_ind_unit_date_idx"),
            models.Index(fields=("tracking", "indicator", "unit"), name="prog_track_ind_idx"),
        ]

    def __str__(self):
        return f"{self.get_record_type_display()} — {self.tracking} ({self.recorded_at:%d/%m/%Y})"

    def clean(self):
        super().clean()
        if self.recorded_by_id:
            if self.recorded_by_id != self.tracking.trainer_id:
                raise ValidationError(
                    {"recorded_by": _("Solo el entrenador del seguimiento puede registrar.")}
                )
        if self.value is not None and self.value < 0:
            raise ValidationError({"value": _("El valor no puede ser negativo.")})


class TrackingDecision(models.Model):
    """Decisión del entrenador al finalizar la evaluación de seguimiento."""

    class Decision(models.TextChoices):
        MANTENER = "MANTENER", _("Mantener rutina")
        AJUSTAR = "AJUSTAR", _("Ajustar rutina")
        REQUIERE_REVISION = "REQUIERE_REVISION", _("Requiere revisión")

    tracking = models.OneToOneField(
        RoutineTracking,
        on_delete=models.PROTECT,
        related_name="decision",
        verbose_name=_("seguimiento"),
    )

    final_evaluation = models.ForeignKey(
        "assessments.PhysicalEvaluation",
        on_delete=models.PROTECT,
        related_name="tracking_decisions",
        verbose_name=_("evaluación final"),
        help_text=_("Evaluación de seguimiento que motiva la decisión."),
    )

    decision = models.CharField(
        _("decisión"),
        max_length=30,
        choices=Decision.choices,
    )

    reason = models.TextField(
        _("motivo"),
        help_text=_("Justificación de la decisión tomada."),
    )

    previous_routine = models.ForeignKey(
        "routines.Routine",
        on_delete=models.PROTECT,
        related_name="decisions_as_previous",
        verbose_name=_("rutina anterior"),
    )

    new_routine = models.ForeignKey(
        "routines.Routine",
        on_delete=models.PROTECT,
        related_name="decisions_as_new",
        null=True,
        blank=True,
        verbose_name=_("nueva rutina"),
        help_text=_("Nueva rutina asignada si la decisión es AJUSTAR."),
    )

    new_knn_recommendation_requested = models.BooleanField(
        _("solicitar nueva recomendación KNN"),
        default=False,
        help_text=_("Si se solicita una nueva recomendación al algoritmo KNN."),
    )

    decided_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="tracking_decisions_made",
        verbose_name=_("decidido por"),
    )

    decided_at = models.DateTimeField(_("fecha de decisión"), auto_now_add=True)

    class Meta:
        verbose_name = _("decisión de seguimiento")
        verbose_name_plural = _("decisiones de seguimiento")
        ordering = ("-decided_at",)
        indexes = [
            models.Index(fields=("decided_by",), name="decision_trainer_idx"),
            models.Index(fields=("decision",), name="decision_type_idx"),
            models.Index(fields=("decided_by", "decision"), name="decision_trainer_type_idx"),
        ]

    def __str__(self):
        return f"{self.get_decision_display()} — {self.tracking} ({self.decided_at:%d/%m/%Y})"

    def clean(self):
        super().clean()
        if self.decided_by_id and getattr(self.decided_by, "role", None) != "ENTRENADOR":
            raise ValidationError(
                {"decided_by": _("La decisión debe tomarla un entrenador.")}
            )
        if self.tracking_id and self.tracking.trainer_id != self.decided_by_id:
            raise ValidationError(
                {"decided_by": _("Solo el entrenador del seguimiento puede decidir.")}
            )
        if self.final_evaluation_id and self.tracking_id:
            if self.final_evaluation.user_id != self.tracking.user_id:
                raise ValidationError(
                    {"final_evaluation": _("La evaluación final debe pertenecer al usuario del seguimiento.")}
                )
            if self.final_evaluation.evaluation_type != "SEGUIMIENTO":
                raise ValidationError(
                    {"final_evaluation": _("La evaluación debe ser de tipo SEGUIMIENTO.")}
                )
        if self.decision == self.Decision.AJUSTAR and not self.new_routine:
            raise ValidationError(
                {"new_routine": _("Si la decisión es AJUSTAR, debe indicar la nueva rutina.")}
            )
        if self.decision == self.Decision.MANTENER and self.new_routine:
            raise ValidationError(
                {"new_routine": _("Si la decisión es MANTENER, no debe haber nueva rutina.")}
            )
        if self.tracking_id and self.previous_routine_id != self.tracking.assignment.routine_id:
            raise ValidationError(
                {"previous_routine": _("La rutina anterior debe coincidir con la del seguimiento.")}
            )