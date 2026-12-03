"""Formularios del módulo de gestión de ejercicios."""

from django import forms
from django.utils.translation import gettext_lazy as _

from .models import Exercise


class ExerciseListFilterForm(forms.Form):
    search = forms.CharField(
        label=_("Buscar ejercicio"),
        required=False,
        widget=forms.TextInput(attrs={"type": "search"}),
    )
    muscle_group = forms.ChoiceField(
        label=_("Grupo muscular"),
        choices=[("", _("Todos los grupos")), *Exercise.MuscleGroup.choices],
        required=False,
    )
    difficulty = forms.ChoiceField(
        label=_("Dificultad"),
        choices=[("", _("Todas las dificultades")), *Exercise.Difficulty.choices],
        required=False,
    )
    status = forms.ChoiceField(
        label=_("Estado"),
        choices=[("", _("Todos los estados")), ("active", _("Activos")), ("inactive", _("Inactivos"))],
        required=False,
    )

    def clean_search(self):
        return " ".join(self.cleaned_data["search"].split())


class ExerciseForm(forms.ModelForm):
    """Formulario de creación y edición de ejercicios (solo entrenador)."""

    class Meta:
        model = Exercise
        fields = ("name", "description", "muscle_group", "difficulty", "is_active")
        widgets = {
            "description": forms.Textarea(attrs={"rows": 4}),
        }

    def clean_name(self):
        name = (self.cleaned_data.get("name") or "").strip()
        if not name:
            raise forms.ValidationError(_("El nombre del ejercicio es obligatorio."))
        return name
