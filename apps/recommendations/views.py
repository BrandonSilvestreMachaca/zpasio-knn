"""Vistas de la aplicación de recomendaciones KNN."""

import json
from pathlib import Path

from django.contrib import messages
from django.contrib.auth import get_user_model
from django.core import signing
from django.core.exceptions import ValidationError
from django.db import transaction
from django.http import HttpResponseBadRequest
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from apps.accounts.permissions import entrenador_required
from apps.routines.forms import UserRoutineAssignmentForm
from apps.routines.models import PersonalizedRoutinePlan, Routine

from .knn_adaptive_integration import recommend_routine
from .services import get_routine_by_knn_name
from .services.personalization import build_personalization_preview
from .services.personalized_plan import save_personalized_routine_draft, serialize_personalization_preview
from .services.substitution_plans import validate_substitution_plan
from .services.substitution_rules import PILOT_CATEGORY
from .substitution_review import REVIEW_TOKEN_SALT

User = get_user_model()
PREVIEW_TOKEN_SALT = "recommendations.personalized-routine-preview"


@entrenador_required
def model_performance_view(request):
    """Presenta resultados publicados sin ejecutar el recomendador."""
    source = Path(__file__).with_name("model_performance.json")
    with source.open(encoding="utf-8") as report:
        data = json.load(report)

    fixed = data["fixed"]
    matrix = fixed["matrix"]
    classes = []
    for index, label in enumerate(fixed["labels"]):
        support = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        correct = matrix[index][index]
        classes.append({
            "label": label,
            "support": support,
            "predicted": predicted,
            "precision": 100 * correct / predicted if predicted else 0,
            "recall": 100 * correct / support if support else 0,
            "f1": 200 * correct / (predicted + support) if predicted + support else 0,
        })

    return render(request, "recommendations/model_performance.html", {
        "fixed": fixed,
        "experimental": data["experimental"],
        "classes": classes,
        "matrix_rows": zip(fixed["labels"], matrix),
    })


@entrenador_required
def recommendation_generate_view(request, username):
    """Genera una recomendación KNN para un cliente (solo entrenadores)."""
    client = get_object_or_404(User, username=username, role=User.Role.USUARIO)

    adaptive = request.GET.get("adaptive", "").lower() in ("0", "false", "no")

    user_features = {}
    profile = getattr(client, "profile", None)
    physical_data = getattr(client, "physical_data", None)

    if profile:
        # edad: calculada desde birth_date mediante profile.age
        if profile.age is not None:
            user_features["edad"] = profile.age

        # sexo / género
        if profile.gender:
            user_features["sexo"] = profile.gender

        # objetivo
        if profile.goal:
            user_features["objetivo"] = profile.goal

        # experiencia
        if profile.experience_level:
            user_features["experiencia"] = profile.experience_level

        # días disponibles
        if profile.available_days_per_week is not None:
            user_features["dias_disponibles"] = profile.available_days_per_week

        # minutos de sesión
        if profile.session_time_available_minutes is not None:
            user_features["tiempo_sesion_minutos"] = profile.session_time_available_minutes

        # frecuencia previa semanal
        if profile.previous_training_days_per_week is not None:
            user_features["frecuencia_previa"] = profile.previous_training_days_per_week

    if physical_data:
        # IMC calculado automáticamente desde peso y altura
        if physical_data.bmi is not None:
            user_features["imc"] = float(physical_data.bmi)

        # porcentaje de grasa corporal
        if physical_data.body_fat_percentage is not None:
            user_features["porcentaje_grasa"] = float(physical_data.body_fat_percentage)

    try:
        result = recommend_routine(user_data=user_features, force_adaptive=not adaptive)
    except FileNotFoundError as e:
        result = {
            "success": False,
            "error": "model_missing",
            "message": f"Archivo del modelo o dataset no encontrado: {e}",
        }
    except RuntimeError as e:
        result = {
            "success": False,
            "error": "model_error",
            "message": f"Error cargando el modelo: {e}",
        }

    matched_routine = None
    personalization = None
    personalization_warning = None
    preview_token = None
    substitution_review_token = None
    if result.get("success") and result.get("recommended_routine"):
        matched_routine = get_routine_by_knn_name(result["recommended_routine"])
        if matched_routine is None:
            personalization_warning = "No hay una plantilla activa para esta estructura."
        elif Routine.objects.filter(
            name=matched_routine.name, is_active=True
        ).exclude(pk=matched_routine.pk).exists():
            personalization_warning = "Hay varias plantillas activas con el mismo nombre. Revisa el catálogo."
        else:
            personalization = build_personalization_preview(matched_routine, profile)
            origin = {
                "client_id": client.pk,
                "trainer_id": request.user.pk,
                "base_routine_id": matched_routine.pk,
                "category": result["recommended_routine"],
            }
            if personalization["sessions"]:
                preview_token = signing.dumps(origin, salt=PREVIEW_TOKEN_SALT)
            if origin["category"] == PILOT_CATEGORY and personalization["omitted"]:
                substitution_review_token = signing.dumps(origin, salt=REVIEW_TOKEN_SALT)
    elif profile is None:
        personalization_warning = "Falta el perfil del cliente para generar una propuesta."

    context = {
        "client": client,
        "result": result,
        "features": user_features,
        "matched_routine": matched_routine,
        "personalization": personalization,
        "personalization_warning": personalization_warning,
        "preview_token": preview_token,
        "substitution_review_token": substitution_review_token,
        "saved_drafts": PersonalizedRoutinePlan.objects.filter(
            client_id=client.pk, trainer_id=request.user.pk, status=PersonalizedRoutinePlan.Status.DRAFT,
        ).order_by("-created_at"),
    }
    return render(request, "recommendations/recommendation_detail.html", context)


@entrenador_required
@require_POST
def personalized_plan_save_view(request, username):
    """Guarda un borrador desde una referencia emitida por la vista KNN."""
    client = get_object_or_404(User, username=username, role=User.Role.USUARIO)
    try:
        preview = signing.loads(
            request.POST.get("preview_token", ""), salt=PREVIEW_TOKEN_SALT, max_age=1800,
        )
    except signing.BadSignature:
        return HttpResponseBadRequest("La vista previa no es válida o ha caducado.")
    if preview["trainer_id"] != request.user.pk or preview["client_id"] != client.pk:
        return HttpResponseBadRequest("La vista previa no corresponde a este entrenador o cliente.")

    try:
        plan = save_personalized_routine_draft(
            client_id=client.pk, trainer_id=request.user.pk,
            base_routine_id=preview["base_routine_id"], category=preview["category"],
        )
    except ValidationError as error:
        messages.error(request, " ".join(error.messages))
        return redirect("profiles:client_detail", username=client.username)
    messages.success(request, "Borrador personalizado guardado.")
    return redirect("recommendations:personalized_plan_detail", pk=plan.pk)


def _owned_plans(trainer):
    return PersonalizedRoutinePlan.objects.filter(trainer=trainer).select_related(
        "client", "trainer", "base_routine", "approved_by",
    )


def _assignment_form_for_plan(plan, data=None):
    return UserRoutineAssignmentForm(
        data, user=plan.client, trainer=plan.trainer, fixed_routine=plan.base_routine,
        initial={"start_date": timezone.localdate()},
    )


def _approval_issues(plan, *, lock_rules=False):
    if not isinstance(plan.content, dict):
        return ["El contenido del borrador no es válido."]
    if not plan.content.get("sessions") or not plan.base_routine.is_active:
        return ["El borrador debe tener sesiones y una rutina base activa."]
    profile = getattr(plan.client, "profile", None)
    if plan.content.get("schema_version") == 2 or "substitutions" in plan.content:
        try:
            validate_substitution_plan(
                plan.content, routine=plan.base_routine, profile=profile, trainer=plan.trainer,
                lock_rules=lock_rules,
            )
        except ValidationError as error:
            return error.messages
        return []
    preview = build_personalization_preview(plan.base_routine, profile)
    if not preview["sessions"]:
        return preview["warnings"] + [
            f'{item["row"].exercise.name}: {item["reason"]}'
            for item in preview["omitted"]
        ]
    try:
        current = serialize_personalization_preview(
            preview, routine=plan.base_routine, profile=profile,
            category=plan.content.get("context", {}).get("category"),
        )
    except ValidationError as error:
        return error.messages
    if current["sessions"] != plan.content["sessions"]:
        return ["Las sesiones de la propuesta han cambiado. Genera y revisa un nuevo borrador."]
    return []


def _render_plan(request, plan, form=None, approval_issues=()):
    return render(request, "recommendations/personalized_plan_detail.html", {
        "plan": plan,
        "form": form,
        "approval_issues": approval_issues,
        "client": plan.client,
        "title": "Revisar rutina personalizada",
        "submit_label": "Aprobar y asignar",
        "form_action": reverse("recommendations:personalized_plan_assign", args=[plan.pk]),
    })


@entrenador_required
@require_GET
def personalized_plan_detail_view(request, pk):
    plan = get_object_or_404(_owned_plans(request.user), pk=pk)
    if plan.status == PersonalizedRoutinePlan.Status.DRAFT and not plan.assignment_id:
        issues = _approval_issues(plan)
        if issues:
            return _render_plan(request, plan, approval_issues=issues)
        return _render_plan(request, plan, _assignment_form_for_plan(plan))
    return _render_plan(request, plan)


@entrenador_required
@require_POST
def personalized_plan_assign_view(request, pk):
    form = None
    try:
        with transaction.atomic():
            plan = get_object_or_404(
                _owned_plans(request.user).select_for_update(of=("self",)), pk=pk,
            )
            if plan.assignment_id:
                return redirect("routines:assignment_detail", pk=plan.assignment_id)
            if plan.status != PersonalizedRoutinePlan.Status.DRAFT:
                return HttpResponseBadRequest("Solo se pueden asignar propuestas en borrador.")
            issues = _approval_issues(plan, lock_rules=True)
            if issues:
                return _render_plan(request, plan, approval_issues=issues)
            form = _assignment_form_for_plan(plan, request.POST)
            if form.is_valid():
                assignment = form.save()
                plan.assignment = assignment
                plan.approved_by = request.user
                plan.approved_at = timezone.now()
                plan.status = PersonalizedRoutinePlan.Status.ASSIGNED
                plan.full_clean()
                plan.save(update_fields=("assignment", "approved_by", "approved_at", "status", "updated_at"))
                messages.success(request, "Rutina personalizada aprobada y asignada.")
                return redirect("routines:assignment_detail", pk=assignment.pk)
    except ValidationError as error:
        if form is None:
            raise
        plan.refresh_from_db()
        form.add_error(None, " ".join(error.messages))
    return _render_plan(request, plan, form)
