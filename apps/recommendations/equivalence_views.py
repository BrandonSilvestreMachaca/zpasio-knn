"""Interfaz de administración de equivalencias Full Body."""

from functools import wraps
from uuid import uuid4

from django import forms
from django.contrib import messages
from django.core import signing
from django.core.exceptions import ValidationError
from django.db.models import OuterRef, Q, Subquery
from django.http import HttpResponseBadRequest, HttpResponseForbidden
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from apps.accounts.permissions import entrenador_required
from apps.exercises.models import Exercise
from apps.routines.models import Routine, RoutineExercise

from .models import ExerciseEquivalenceEvent, ExerciseEquivalenceVersion
from .services.equivalences import authorize_equivalence, propose_equivalence, revoke_equivalence
from .services.substitution_rules import PILOT_CATEGORY

PROPOSE = "recommendations.propose_exercise_equivalence"
AUTHORIZE = "recommendations.authorize_exercise_equivalence"
REVOKE = "recommendations.revoke_exercise_equivalence"
READ = ("recommendations.view_exerciseequivalenceversion", PROPOSE, AUTHORIZE, REVOKE)
PROPOSAL_SALT = "recommendations.equivalence-proposal"


def equivalence_access(*permissions):
    def decorate(view):
        @entrenador_required
        @wraps(view)
        def checked(request, *args, **kwargs):
            if not request.user.is_active or not any(request.user.has_perm(perm) for perm in permissions):
                return HttpResponseForbidden()
            return view(request, *args, **kwargs)
        return checked
    return decorate


class EquivalenceFilters(forms.Form):
    status = forms.ChoiceField(
        label="Estado", required=False,
        choices=[("", "Todos"), *ExerciseEquivalenceVersion.Status.choices],
    )
    exercise = forms.CharField(label="Ejercicio original o sustituto", required=False, max_length=120)


class SlotChoice(forms.ModelChoiceField):
    def label_from_instance(self, slot):
        return f"{slot.session.name} · Puesto {slot.order} · {slot.exercise.name}"


class PairForm(forms.Form):
    slot = SlotChoice(label="Puesto original", queryset=RoutineExercise.objects.none())
    substitute = forms.ModelChoiceField(label="Ejercicio sustituto", queryset=Exercise.objects.none())

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        routines = list(Routine.objects.filter(name=PILOT_CATEGORY, is_active=True)[:2])
        if len(routines) == 1 and routines[0].sessions.count() == 1:
            self.fields["slot"].queryset = routines[0].routine_exercises.filter(
                session__routine=routines[0],
            ).select_related("exercise", "session").order_by("order", "pk")
        self.fields["substitute"].queryset = Exercise.objects.filter(is_active=True).order_by("name", "pk")

    def clean(self):
        cleaned = super().clean()
        slot, substitute = cleaned.get("slot"), cleaned.get("substitute")
        if slot and substitute and slot.exercise_id == substitute.pk:
            self.add_error("substitute", "El sustituto debe ser distinto del ejercicio original.")
        return cleaned


class ProposalForm(forms.Form):
    reference = forms.CharField(widget=forms.HiddenInput)
    variant = forms.CharField(label="Variante concreta", max_length=180)
    preserved_function = forms.CharField(label="Función preservada", max_length=180)
    required_equipment = forms.CharField(
        label="Equipamiento requerido", required=False, max_length=2000,
        widget=forms.Textarea(attrs={"rows": 2}), help_text="Un elemento por línea.",
    )
    conditions = forms.CharField(
        label="Condiciones de uso", required=False, max_length=2000,
        widget=forms.Textarea(attrs={"rows": 2}), help_text="Una condición por línea.",
    )
    technical_reason = forms.CharField(label="Motivo técnico", max_length=2000, widget=forms.Textarea(attrs={"rows": 3}))
    preserve_prescription = forms.BooleanField(label="Confirmo que se puede conservar íntegramente la prescripción mostrada.")


class TransitionForm(forms.Form):
    reason = forms.CharField(label="Motivo", max_length=2000, widget=forms.Textarea(attrs={"rows": 3}))


def _versions():
    return ExerciseEquivalenceVersion.objects.select_related(
        "original_slot__routine", "original_slot__session", "original_slot__exercise",
        "substitute", "proposed_by", "authorized_by", "revoked_by",
    )


@equivalence_access(*READ)
@require_GET
def equivalence_list_view(request):
    filters = EquivalenceFilters(request.GET)
    versions = _versions().order_by("-created_at", "-pk")
    if filters.is_valid():
        if filters.cleaned_data["status"]:
            versions = versions.filter(status=filters.cleaned_data["status"])
        if filters.cleaned_data["exercise"]:
            term = filters.cleaned_data["exercise"]
            versions = versions.filter(Q(original_slot__exercise__name__icontains=term) | Q(substitute__name__icontains=term))
    else:
        versions = versions.none()
    last_event = ExerciseEquivalenceEvent.objects.filter(rule_version_id=OuterRef("pk")).order_by("-created_at", "-pk")
    versions = versions.annotate(
        last_action=Subquery(last_event.values("action")[:1]),
        last_action_at=Subquery(last_event.values("created_at")[:1]),
    )
    return render(request, "recommendations/equivalence_list.html", {"versions": versions, "filters": filters})


def _render_detail(request, version, *, action=None, form=None):
    events = list(version.events.select_related("actor"))
    original_id = events[0].context.get("original_exercise_id") if events else None
    original = Exercise.objects.filter(pk=original_id).first() if original_id else version.original_slot.exercise
    return render(request, "recommendations/equivalence_detail.html", {
        "version": version, "events": events, "original": original, "original_id": original_id,
        "authorize_form": form if action == "authorize" else TransitionForm(),
        "revoke_form": form if action == "revoke" else TransitionForm(),
    })


@equivalence_access(*READ)
@require_GET
def equivalence_detail_view(request, pk):
    return _render_detail(request, get_object_or_404(_versions(), pk=pk))


def _signed_context(slot, substitute):
    return {
        "slot": slot.pk, "session": slot.session_id, "routine": slot.routine_id,
        "exercise": slot.exercise_id, "substitute": substitute.pk,
        "prescription": [slot.sets, slot.repetitions, slot.duration_seconds, slot.rest_seconds],
    }


def _valid_fields(request, form):
    return not (set(request.POST) - form.fields.keys() - {"csrfmiddlewaretoken"}) and all(
        len(request.POST.getlist(field)) <= 1 for field in form.fields
    )


@equivalence_access(PROPOSE)
@require_http_methods(["GET", "POST"])
def equivalence_propose_view(request, pk=None):
    previous = get_object_or_404(_versions(), pk=pk) if pk is not None else None
    pair_form = None
    slot = substitute = form = None
    if request.method == "POST":
        form = ProposalForm(request.POST)
        if not _valid_fields(request, form):
            return HttpResponseBadRequest("La propuesta contiene parámetros inesperados o repetidos.")
        try:
            reference = signing.loads(request.POST.get("reference", ""), salt=PROPOSAL_SALT, max_age=1800)
        except signing.BadSignature:
            return HttpResponseBadRequest("La referencia de la propuesta no es válida o ha caducado.")
        if (reference["actor"], reference["previous"]) != (request.user.pk, pk):
            return HttpResponseBadRequest("La referencia no corresponde a este entrenador o versión.")
        context = reference["context"]
        slot = get_object_or_404(RoutineExercise.objects.select_related("exercise", "session", "routine"), pk=context["slot"])
        substitute = get_object_or_404(Exercise, pk=context["substitute"])
        if form.is_valid():
            if _signed_context(slot, substitute) != context:
                form.add_error(None, "El puesto o su prescripción cambió. Vuelve a revisar la propuesta.")
            else:
                data = form.cleaned_data
                try:
                    proposal = propose_equivalence(
                        actor=request.user, rule_id=reference["rule_id"], version=reference["version"],
                        original_slot_id=slot.pk, substitute_id=substitute.pk,
                        variant=data["variant"], preserved_function=data["preserved_function"],
                        technical_reason=data["technical_reason"], prescription=context["prescription"],
                        required_equipment=[line.strip() for line in data["required_equipment"].splitlines() if line.strip()],
                        conditions=[line.strip() for line in data["conditions"].splitlines() if line.strip()],
                        expected_context={
                            "routine_id": context["routine"], "session_id": context["session"],
                            "original_exercise_id": context["exercise"],
                        },
                    )
                except ValidationError as error:
                    form.add_error(None, " ".join(error.messages))
                else:
                    messages.success(request, "Propuesta registrada.")
                    return redirect("recommendations:equivalence_detail", pk=proposal.pk)
    else:
        if previous:
            slot, substitute = previous.original_slot, previous.substitute
            latest = ExerciseEquivalenceVersion.objects.filter(rule_id=previous.rule_id).latest("version")
            rule_id, version = str(previous.rule_id), latest.version + 1
            initial = {
                "variant": previous.variant, "preserved_function": previous.preserved_function,
                "required_equipment": "\n".join(previous.required_equipment),
                "conditions": "\n".join(previous.conditions), "technical_reason": previous.technical_reason,
            }
        else:
            pair_form = PairForm(request.GET or None)
            if pair_form.is_valid():
                slot, substitute = pair_form.cleaned_data["slot"], pair_form.cleaned_data["substitute"]
            rule_id, version, initial = str(uuid4()), 1, {}
        if slot and substitute:
            initial["reference"] = signing.dumps({
                "actor": request.user.pk, "previous": pk, "context": _signed_context(slot, substitute),
                "rule_id": rule_id, "version": version,
            }, salt=PROPOSAL_SALT)
            form = ProposalForm(initial=initial)
    return render(request, "recommendations/equivalence_propose.html", {
        "pair_form": pair_form, "form": form, "slot": slot, "substitute": substitute, "previous": previous,
    })


def _transition(request, pk, action, operation):
    version = get_object_or_404(_versions(), pk=pk)
    form = TransitionForm(request.POST)
    if not _valid_fields(request, form):
        return HttpResponseBadRequest("La solicitud contiene parámetros inesperados o repetidos.")
    if form.is_valid():
        try:
            operation(actor=request.user, version_id=pk, reason=form.cleaned_data["reason"])
        except ValidationError as error:
            form.add_error(None, " ".join(error.messages))
        else:
            messages.success(request, "Autorización registrada." if action == "authorize" else "Revocación registrada.")
            return redirect("recommendations:equivalence_detail", pk=pk)
    return _render_detail(request, version, action=action, form=form)


@equivalence_access(AUTHORIZE)
@require_POST
def equivalence_authorize_view(request, pk):
    return _transition(request, pk, "authorize", authorize_equivalence)


@equivalence_access(REVOKE)
@require_POST
def equivalence_revoke_view(request, pk):
    return _transition(request, pk, "revoke", revoke_equivalence)
