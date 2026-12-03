"""Revisión manual del piloto Full Body, separada del guardado v1."""

from django import forms
from django.contrib import messages
from django.contrib.auth import get_user_model
from django.core import signing
from django.core.exceptions import ValidationError
from django.db import transaction
from django.http import HttpResponseBadRequest
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_http_methods

from apps.accounts.permissions import entrenador_required
from apps.routines.models import PersonalizedRoutinePlan, Routine

from .services.personalization import build_personalization_preview
from .services.substitution_plans import (
    SubstitutionSelection,
    authorized_substitution_options,
    serialize_substitution_plan,
)
from .services.substitution_rules import PILOT_CATEGORY

REVIEW_TOKEN_SALT = "recommendations.full-body-substitution-review"

FULL_BODY_FUNCTIONS = {
    "sentadilla": "Trabajo compuesto de piernas",
    "press banca": "Empuje horizontal",
    "press de banca": "Empuje horizontal",
    "remo con barra": "Tracción horizontal",
    "press militar": "Empuje vertical",
    "curl con barra": "Flexión de codo",
    "plancha": "Estabilización isométrica del tronco",
}


class SubstitutionReviewForm(forms.Form):
    def __init__(self, *, routine, preview, level, selected_at, data=None):
        super().__init__(data)
        self.slots = {}
        self.blocks = []
        excluded = {item["row"].pk: item["reason"] for item in preview["omitted"]}
        for block in preview["base_blocks"]:
            rows = []
            for row in block["exercises"]:
                slot = {
                    "row": row,
                    "function": FULL_BODY_FUNCTIONS.get(row.exercise.name.casefold()),
                    "exclusion": excluded.get(row.pk),
                }
                if slot["exclusion"]:
                    self._add_slot(slot, routine, level, selected_at)
                    self.slots[row.pk] = slot
                rows.append(slot)
            self.blocks.append({"name": block["name"], "slots": rows})
        self.can_submit = (
            len(self.blocks) == 1
            and bool(self.slots)
            and all(slot["options"] and slot["row"].session_id for slot in self.slots.values())
        )

    def _add_slot(self, slot, routine, level, selected_at):
        row = slot["row"]
        options = authorized_substitution_options(routine, row, level, selected_at)
        slot["options"] = options
        if not options:
            return
        choices = {
            f"{rule.rule_id}:{rule.version}": (rule, exercise)
            for rule, exercise in options
        }
        field = f"slot_{row.pk}"
        self.fields[field] = forms.ChoiceField(
            label="Alternativa autorizada",
            choices=[("", "Selecciona una alternativa")] + [
                (key, f"{exercise.name} · {rule.variant}")
                for key, (rule, exercise) in choices.items()
            ],
        )
        self.fields[f"{field}_confirmed"] = forms.BooleanField(
            label="Confirmo el equipamiento y las condiciones de la alternativa elegida.",
        )
        self.fields[f"{field}_reason"] = forms.CharField(label="Motivo de la elección", max_length=500)
        slot["choices"] = choices
        slot["fields"] = [self[field], self[f"{field}_confirmed"], self[f"{field}_reason"]]

    def clean(self):
        cleaned = super().clean()
        if not self.can_submit:
            raise ValidationError("La propuesta permanece bloqueada. Revisa las exclusiones y el contexto.")
        if set(self.data) - self.fields.keys() - {"csrfmiddlewaretoken"} or any(
            len(self.data.getlist(field)) > 1 for field in self.fields
        ):
            raise ValidationError("La selección contiene parámetros inesperados o repetidos.")
        return cleaned

    def selections(self):
        for slot_id, slot in self.slots.items():
            field = f"slot_{slot_id}"
            rule, _ = slot["choices"][self.cleaned_data[field]]
            yield SubstitutionSelection(
                rule_id=rule.rule_id, rule_version=rule.version, slot_id=slot_id,
                original_exercise_id=rule.original_exercise_id,
                substitute_exercise_id=rule.substitute_exercise_id,
                confirmed_equipment=rule.required_equipment,
                confirmed_conditions=rule.conditions,
                reason=self.cleaned_data[f"{field}_reason"],
            )


@entrenador_required
@require_http_methods(["GET", "POST"])
def substitution_review_view(request, username):
    user_model = get_user_model()
    client = get_object_or_404(user_model, username=username, role=user_model.Role.USUARIO)
    try:
        origin = signing.loads(request.GET.get("token", ""), salt=REVIEW_TOKEN_SALT, max_age=1800)
    except signing.BadSignature:
        return HttpResponseBadRequest("La referencia de revisión no es válida o ha caducado.")
    if (origin["client_id"], origin["trainer_id"], origin["category"]) != (
        client.pk, request.user.pk, PILOT_CATEGORY,
    ):
        return HttpResponseBadRequest("La revisión no corresponde a este cliente, entrenador o categoría.")
    routine = get_object_or_404(Routine, pk=origin["base_routine_id"], name=PILOT_CATEGORY, is_active=True)
    if Routine.objects.filter(name=PILOT_CATEGORY, is_active=True).exclude(pk=routine.pk).exists():
        return HttpResponseBadRequest("La revisión requiere una única plantilla Full Body activa.")

    profile = getattr(client, "profile", None)
    selected_at = timezone.now()
    preview = build_personalization_preview(routine, profile)
    form = SubstitutionReviewForm(
        routine=routine, preview=preview, level=getattr(profile, "experience_level", None),
        selected_at=selected_at, data=request.POST if request.method == "POST" else None,
    )
    if request.method == "POST" and form.is_valid():
        try:
            with transaction.atomic():
                content = serialize_substitution_plan(
                    routine=routine, profile=profile, trainer=request.user,
                    selections=list(form.selections()), selected_at=selected_at, lock_rules=True,
                )
                plan = PersonalizedRoutinePlan(
                    client=client, trainer=request.user, base_routine=routine, content=content,
                )
                plan.full_clean()
                plan.save()
        except ValidationError as error:
            form.add_error(None, " ".join(error.messages))
        else:
            messages.success(request, "Borrador personalizado guardado. Revisa las sesiones antes de aprobar.")
            return redirect("recommendations:personalized_plan_detail", pk=plan.pk)

    return render(request, "recommendations/substitution_review.html", {
        "client": client, "preview": preview, "form": form,
    })
