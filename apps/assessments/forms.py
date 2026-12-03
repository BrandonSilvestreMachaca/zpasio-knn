"""Formularios del módulo de evaluaciones físicas."""

from django import forms
from django.forms import inlineformset_factory
from django.utils.translation import gettext_lazy as _

from .models import EvaluationResult, PhysicalEvaluation


class EvaluationListFilterForm(forms.Form):
    search = forms.CharField(
        label=_("Buscar cliente"),
        required=False,
        widget=forms.TextInput(attrs={"type": "search"}),
    )
    evaluation_type = forms.ChoiceField(
        label=_("Tipo de evaluación"),
        choices=[("", _("Todos los tipos")), *PhysicalEvaluation.EvaluationType.choices],
        required=False,
    )
    date_from = forms.DateField(
        label=_("Fecha desde"), required=False, input_formats=["%Y-%m-%d"],
        widget=forms.DateInput(attrs={"type": "date"}),
    )
    date_to = forms.DateField(
        label=_("Fecha hasta"), required=False, input_formats=["%Y-%m-%d"],
        widget=forms.DateInput(attrs={"type": "date"}),
    )

    def clean_search(self):
        return " ".join(self.cleaned_data["search"].split())

    def clean(self):
        cleaned_data = super().clean()
        date_from = cleaned_data.get("date_from")
        date_to = cleaned_data.get("date_to")
        if date_from and date_to and date_from > date_to:
            self.add_error("date_to", _("La fecha hasta debe ser igual o posterior a la fecha desde."))
        return cleaned_data


class EvaluationForm(forms.ModelForm):
    """Datos generales de la evaluación (solo entrenador)."""

    class Meta:
        model = PhysicalEvaluation
        fields = ("evaluation_type", "observations")
        widgets = {
            "observations": forms.Textarea(attrs={"rows": 4}),
        }


class BaseEvaluationResultFormSet(forms.BaseInlineFormSet):
    """Los resultados son pruebas objetivas con valor y unidad."""

    def clean(self):
        super().clean()
        if any(self.errors):
            return

        valid_results = [
            form
            for form in self.forms
            if hasattr(form, "cleaned_data")
            and not form.cleaned_data.get("DELETE")
            and form.cleaned_data.get("test_name")
        ]
        if not valid_results:
            raise forms.ValidationError(
                _("La evaluación debe incluir al menos una prueba.")
            )
        for form in valid_results:
            value = form.cleaned_data.get("value")
            if value is not None and value < 0:
                form.add_error(
                    "value",
                    _("El resultado no puede ser negativo."),
                )


EvaluationResultFormSet = inlineformset_factory(
    PhysicalEvaluation,
    EvaluationResult,
    formset=BaseEvaluationResultFormSet,
    fields=("test_name", "value", "unit", "notes"),
    extra=4,
    can_delete=False,
    min_num=1,
    validate_min=False,
)
