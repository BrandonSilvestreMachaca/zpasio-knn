"""Formularios del módulo de seguimiento y evolución."""

from django import forms
from django.forms import inlineformset_factory
from django.utils.translation import gettext_lazy as _

from apps.assessments.forms import EvaluationResultFormSet as AssessmentsEvaluationResultFormSet
from apps.assessments.models import EvaluationResult, PhysicalEvaluation
from apps.routines.models import Routine

from .models import ProgressRecord, RoutineTracking, TrackingDecision


# Reutilizar el formset de evaluaciones que ya valida mínimo 1 resultado
EvaluationResultFormSet = AssessmentsEvaluationResultFormSet


class RoutineTrackingForm(forms.ModelForm):
    """Formulario para crear/editar un seguimiento."""

    class Meta:
        model = RoutineTracking
        fields = [
            "assignment",
            "start_date",
            "planned_duration_days",
            "observations",
        ]
        widgets = {
            "start_date": forms.DateInput(attrs={"type": "date"}),
            "planned_duration_days": forms.NumberInput(
                attrs={"min": "1", "max": "365"}
            ),
            "observations": forms.Textarea(attrs={"rows": 3}),
        }

    def __init__(self, *args, **kwargs):
        self.trainer = kwargs.pop("trainer", None)
        self.user = kwargs.pop("user", None)
        self.assignment_from_view = kwargs.pop("assignment", None)
        super().__init__(*args, **kwargs)

        if self.user:
            self.fields["assignment"].queryset = self.user.routine_assignments.filter(
                status__in=[
                    "ASIGNADA",
                    "EN_PROGRESO",
                ]
            ).select_related("routine", "trainer")
        else:
            self.fields["assignment"].queryset = (
                self.trainer.assignments_created.select_related("routine", "user")
            )

        # Si la asignación viene de la vista (URL), hacerla opcional y ocultarla
        if self.assignment_from_view:
            self.fields["assignment"].required = False
            self.fields["assignment"].widget = forms.HiddenInput()
            self.initial["assignment"] = self.assignment_from_view
        elif self.instance.pk and self.instance.assignment:
            self.fields["assignment"].widget = forms.HiddenInput()

    def clean(self):
        cleaned_data = super().clean()
        assignment = cleaned_data.get("assignment") or self.assignment_from_view
        if assignment and hasattr(assignment, "tracking"):
            if self.instance.pk != assignment.tracking.pk:
                self.add_error(
                    "assignment",
                    _("Esta asignación ya tiene un seguimiento asociado."),
                )
        return cleaned_data


class ProgressRecordForm(forms.ModelForm):
    """Formulario para registrar evolución durante el seguimiento."""

    class Meta:
        model = ProgressRecord
        fields = [
            "record_type",
            "indicator",
            "value",
            "unit",
            "observations",
            "recorded_at",
        ]
        widgets = {
            "recorded_at": forms.DateTimeInput(
                attrs={"type": "datetime-local"},
            ),
            "observations": forms.Textarea(attrs={"rows": 3}),
            "value": forms.NumberInput(attrs={"step": "0.01"}),
        }

    def __init__(self, *args, **kwargs):
        self.tracking = kwargs.pop("tracking", None)
        super().__init__(*args, **kwargs)
        if self.tracking:
            self.instance.tracking = self.tracking


class TrackingDecisionForm(forms.ModelForm):
    """Formulario para registrar la decisión del entrenador."""

    class Meta:
        model = TrackingDecision
        fields = [
            "final_evaluation",
            "decision",
            "reason",
            "new_routine",
            "new_knn_recommendation_requested",
            "previous_routine",
        ]
        widgets = {
            "reason": forms.Textarea(
                attrs={"rows": 4, "placeholder": _("Justifique su decisión...")}
            ),
            "new_routine": forms.Select(attrs={"class": "form-select"}),
            "previous_routine": forms.HiddenInput(),
        }

    def __init__(self, *args, **kwargs):
        self.tracking = kwargs.pop("tracking", None)
        super().__init__(*args, **kwargs)

        if self.tracking:
            self.fields["final_evaluation"].queryset = (
                self.tracking.user.physical_evaluations.filter(
                    evaluation_type="SEGUIMIENTO"
                ).select_related("trainer")
            )
            self.fields["previous_routine"].initial = self.tracking.assignment.routine
            self.fields["new_routine"].queryset = Routine.objects.filter(
                is_active=True
            ).order_by("name")

        # La decisión AJUSTAR requiere nueva rutina
        self.fields["new_routine"].required = False

    def clean(self):
        cleaned_data = super().clean()
        decision = cleaned_data.get("decision")
        new_routine = cleaned_data.get("new_routine")

        if decision == TrackingDecision.Decision.AJUSTAR and not new_routine:
            self.add_error(
                "new_routine",
                _("Debe seleccionar una nueva rutina si decide AJUSTAR."),
            )
        if decision == TrackingDecision.Decision.MANTENER and new_routine:
            self.add_error(
                "new_routine",
                _("Si decide MANTENER, no debe seleccionar una nueva rutina."),
            )
        return cleaned_data


class PhysicalEvaluationFollowUpForm(forms.ModelForm):
    """Formulario para crear una evaluación de seguimiento (tipo SEGUIMIENTO)."""

    class Meta:
        model = PhysicalEvaluation
        fields = ["observations"]
        widgets = {
            "observations": forms.Textarea(attrs={"rows": 3}),
        }

    def __init__(self, *args, **kwargs):
        self.user = kwargs.pop("user", None)
        self.trainer = kwargs.pop("trainer", None)
        super().__init__(*args, **kwargs)

    def save(self, commit=True):
        evaluation = super().save(commit=False)
        evaluation.user = self.user
        evaluation.trainer = self.trainer
        evaluation.evaluation_type = PhysicalEvaluation.EvaluationType.SEGUIMIENTO
        if commit:
            evaluation.save()
        return evaluation