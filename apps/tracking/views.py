"""Vistas del módulo de seguimiento y evolución del entrenamiento."""

from datetime import date, datetime
from calendar import monthrange

from django.contrib import messages
from django.contrib.auth import get_user_model
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.db.models import Count, Q, Max
from django.http import HttpResponseForbidden
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.utils.translation import gettext_lazy as _

from apps.accounts.permissions import entrenador_required
from apps.assessments.models import PhysicalEvaluation
from apps.routines.models import PersonalizedRoutinePlan, Routine, UserRoutineAssignment

from .forms import (
    EvaluationResultFormSet,
    PhysicalEvaluationFollowUpForm,
    ProgressRecordForm,
    RoutineTrackingForm,
    TrackingDecisionForm,
)
from .models import ProgressRecord, RoutineTracking, TrackingDecision

User = get_user_model()


# =============================================================================
# Panel del Entrenador: Listado y Dashboard
# =============================================================================


@entrenador_required
def tracking_dashboard_view(request):
    """Panel general de seguimientos para el entrenador con indicadores completos."""
    trainer = request.user
    today = date.today()
    
    # Base queryset para el entrenador
    trackings = RoutineTracking.objects.filter(trainer=trainer).select_related(
        "user", "assignment__routine"
    )
    
    # Asignaciones del entrenador
    assignments = UserRoutineAssignment.objects.filter(trainer=trainer).select_related(
        "user", "routine"
    )
    
    # Usuarios únicos asignados al entrenador
    assigned_users = User.objects.filter(
        routine_assignments__trainer=trainer,
        role=User.Role.USUARIO
    ).distinct()
    
    # Evaluaciones pendientes (seguimientos en estado EVALUACION_PENDIENTE)
    pending_evaluations = trackings.filter(
        status=RoutineTracking.Status.EVALUACION_PENDIENTE
    ).count()
    
    # Seguimientos activos (en progreso o evaluación pendiente)
    active_trackings = trackings.filter(
        status__in=[
            RoutineTracking.Status.EN_SEGUIMIENTO,
            RoutineTracking.Status.EVALUACION_PENDIENTE,
        ]
    ).count()
    
    # Decisiones por tipo
    decisions = TrackingDecision.objects.filter(
        tracking__trainer=trainer
    ).select_related("tracking")
    
    rutinas_mantenidas = decisions.filter(
        decision=TrackingDecision.Decision.MANTENER
    ).count()
    
    rutinas_ajustadas = decisions.filter(
        decision=TrackingDecision.Decision.AJUSTAR
    ).count()
    
    requieren_revision = decisions.filter(
        decision=TrackingDecision.Decision.REQUIERE_REVISION
    ).count()
    
    # Usuarios que requieren revisión (tienen tracking en REQUIERE_REVISION sin decisión posterior)
    users_requiring_review = User.objects.filter(
        routine_trackings__trainer=trainer,
        routine_trackings__status=RoutineTracking.Status.REQUIERE_REVISION,
        role=User.Role.USUARIO
    ).distinct().count()
    
    # Actividad registrada durante el mes actual (registros de progreso)
    month_start = today.replace(day=1)
    month_end = today.replace(day=monthrange(today.year, today.month)[1])
    
    activity_this_month = ProgressRecord.objects.filter(
        tracking__trainer=trainer,
        recorded_at__date__gte=month_start,
        recorded_at__date__lte=month_end
    ).count()
    
    # Seguimientos vencidos
    overdue = trackings.filter(
        expected_evaluation_date__lt=today,
        status__in=[
            RoutineTracking.Status.EN_SEGUIMIENTO,
            RoutineTracking.Status.EVALUACION_PENDIENTE,
        ],
    ).order_by("expected_evaluation_date")
    
    for t in overdue:
        t.overdue_days = t.days_elapsed - t.planned_duration_days
    
    # Estadísticas para las tarjetas
    stats = {
        "usuarios_asignados": assigned_users.count(),
        "seguimientos_activos": active_trackings,
        "evaluaciones_pendientes": pending_evaluations,
        "rutinas_mantenidas": rutinas_mantenidas,
        "rutinas_ajustadas": rutinas_ajustadas,
        "requieren_revision": users_requiring_review,
        "actividad_mes": activity_this_month,
    }
    
    context = {
        "stats": stats,
        "overdue": overdue,
        "recent_trackings": trackings.order_by("-start_date")[:10],
        "all_trackings": trackings,
        "today": today,
        "month_name": today.strftime("%B %Y").capitalize(),
    }
    return render(request, "tracking/dashboard.html", context)


# =============================================================================
# Análisis Mensual de Evolución
# =============================================================================


@entrenador_required
def monthly_analysis_view(request):
    """Panel de análisis mensual de evolución con 4 gráficos y comparación."""
    from collections import defaultdict
    from decimal import Decimal
    
    trainer = request.user
    today = date.today()
    
    # Parámetros de filtro
    selected_user_id = request.GET.get("user")
    selected_year = int(request.GET.get("year", today.year))
    selected_month = int(request.GET.get("month", today.month))
    selected_tracking_id = request.GET.get("tracking")
    compare_previous = request.GET.get("compare") == "1"
    
    # Validar mes/año
    if selected_month < 1 or selected_month > 12:
        selected_month = today.month
    if selected_year < 2020 or selected_year > today.year + 1:
        selected_year = today.year
    
    # Usuarios del entrenador
    users = User.objects.filter(
        routine_assignments__trainer=trainer,
        role=User.Role.USUARIO
    ).distinct().order_by("first_name", "last_name")
    
    # Trackings del usuario seleccionado (si hay usuario)
    trackings = RoutineTracking.objects.none()
    if selected_user_id:
        trackings = RoutineTracking.objects.filter(
            trainer=trainer,
            user_id=selected_user_id
        ).select_related("assignment__routine").order_by("-start_date")
    
    # Indicadores clave para los 4 gráficos
    KEY_INDICATORS = [
        ("Peso sentadilla", "kg"),
        ("Peso press banca", "kg"),
        ("Sentadillas máximas", "repeticiones"),
        ("Plancha", "segundos"),
    ]
    
    # Preparar datos para los gráficos
    charts_data = []
    comparison_data = None
    trend_data = None
    available_indicators = []
    
    # Determinar el tracking a usar (explícito o auto-seleccionado)
    effective_tracking_id = selected_tracking_id
    if selected_user_id and not selected_tracking_id:
        # Auto-seleccionar el tracking más relevante para el mes
        month_start = date(selected_year, selected_month, 1)
        month_end = date(selected_year, selected_month, monthrange(selected_year, selected_month)[1])
        
        user_trackings = RoutineTracking.objects.filter(
            trainer=trainer,
            user_id=selected_user_id,
            start_date__lte=month_end,
        ).filter(
            Q(expected_evaluation_date__gte=month_start) | Q(expected_evaluation_date__isnull=True)
        ).select_related("assignment__routine").order_by("start_date")
        
        # Si no hay trackings en el mes exacto, buscar el más cercano
        if not user_trackings.exists():
            user_trackings = RoutineTracking.objects.filter(
                trainer=trainer,
                user_id=selected_user_id
            ).select_related("assignment__routine").order_by("-start_date")[:1]
        
        if user_trackings.exists():
            effective_tracking_id = str(user_trackings.first().pk)
    
    if selected_user_id and effective_tracking_id:
        try:
            tracking = RoutineTracking.objects.get(
                pk=effective_tracking_id,
                trainer=trainer,
                user_id=selected_user_id
            )
            
            # Obtener todos los trackings del usuario para este mes (puede haber varios)
            month_start = date(selected_year, selected_month, 1)
            month_end = date(selected_year, selected_month, monthrange(selected_year, selected_month)[1])
            
            user_trackings = RoutineTracking.objects.filter(
                trainer=trainer,
                user_id=selected_user_id,
                start_date__lte=month_end,
            ).filter(
                Q(expected_evaluation_date__gte=month_start) | Q(expected_evaluation_date__isnull=True)
            ).select_related("assignment__routine").order_by("start_date")
            
            # Si no hay trackings en el mes exacto, buscar el más cercano
            if not user_trackings.exists():
                user_trackings = RoutineTracking.objects.filter(
                    trainer=trainer,
                    user_id=selected_user_id
                ).select_related("assignment__routine").order_by("-start_date")[:1]
            
            # Recopilar todos los indicadores disponibles para este usuario
            all_progress = ProgressRecord.objects.filter(
                tracking__trainer=trainer,
                tracking__user_id=selected_user_id,
                recorded_at__date__gte=month_start,
                recorded_at__date__lte=month_end,
                indicator__isnull=False,
                value__isnull=False
            ).exclude(indicator="").exclude(unit="").order_by("indicator", "unit", "recorded_at")
            
            # Agrupar indicadores disponibles
            indicator_groups = defaultdict(list)
            for pr in all_progress:
                key = f"{pr.indicator}|{pr.unit}"
                indicator_groups[key].append({
                    "date": pr.recorded_at.date(),
                    "value": float(pr.value),
                    "unit": pr.unit,
                    "indicator": pr.indicator,
                })
            
            available_indicators = [
                {"name": k.split("|")[0], "unit": k.split("|")[1], "count": len(v)}
                for k, v in indicator_groups.items()
            ]
            
            # Seleccionar indicadores para los 4 gráficos (priorizar los clave)
            # Siempre incluir los 4 indicadores clave, aunque no tengan datos en este mes
            selected_indicators = []
            used_keys = set()
            
            for key_name, key_unit in KEY_INDICATORS:
                found = False
                for ind in available_indicators:
                    if ind["name"].lower() == key_name.lower() and ind["unit"] == key_unit:
                        key = f"{ind['name']}|{ind['unit']}"
                        if key not in used_keys:
                            selected_indicators.append(ind)
                            used_keys.add(key)
                            found = True
                            break
                if not found:
                    # Agregar indicador clave aunque no tenga datos en este mes
                    selected_indicators.append({"name": key_name, "unit": key_unit, "count": 0})
                    used_keys.add(f"{key_name}|{key_unit}")
            
            # Completar con otros indicadores si faltan (hasta 4)
            for ind in available_indicators:
                if len(selected_indicators) >= 4:
                    break
                key = f"{ind['name']}|{ind['unit']}"
                if key not in used_keys:
                    selected_indicators.append(ind)
                    used_keys.add(key)
            
            # Generar datos para cada gráfico
            for idx, ind in enumerate(selected_indicators[:4]):
                key = f"{ind['name']}|{ind['unit']}"
                records = indicator_groups.get(key, [])
                
                if records:
                    records_sorted = sorted(records, key=lambda x: x["date"])
                    first = records_sorted[0]
                    last = records_sorted[-1]
                    
                    total_diff = round(last["value"] - first["value"], 2)
                    pct_change = None
                    if first["value"] != 0:
                        pct_change = round((total_diff / abs(first["value"])) * 100, 1)
                    
                    chart_data = {
                        "id": f"chart-{idx+1}",
                        "indicator": ind["name"],
                        "unit": ind["unit"],
                        "labels": [r["date"].strftime("%d/%m") for r in records_sorted],
                        "values": [r["value"] for r in records_sorted],
                        "first_value": first["value"],
                        "first_date": first["date"].strftime("%d/%m/%Y"),
                        "last_value": last["value"],
                        "last_date": last["date"].strftime("%d/%m/%Y"),
                        "total_diff": total_diff,
                        "pct_change": pct_change,
                        "count": len(records_sorted),
                        "has_data": True,
                    }
                else:
                    chart_data = {
                        "id": f"chart-{idx+1}",
                        "indicator": ind["name"],
                        "unit": ind["unit"],
                        "labels": [],
                        "values": [],
                        "first_value": None,
                        "first_date": None,
                        "last_value": None,
                        "last_date": None,
                        "total_diff": None,
                        "pct_change": None,
                        "count": 0,
                        "has_data": False,
                    }
                charts_data.append(chart_data)
            
            # Comparación con mes anterior
            if compare_previous:
                prev_month = selected_month - 1
                prev_year = selected_year
                if prev_month == 0:
                    prev_month = 12
                    prev_year -= 1
                
                prev_month_start = date(prev_year, prev_month, 1)
                prev_month_end = date(prev_year, prev_month, monthrange(prev_year, prev_month)[1])
                
                prev_month_name = date(prev_year, prev_month, 1).strftime("%B %Y").capitalize()
                
                comparison_data = []
                for idx, chart in enumerate(charts_data):
                    if not chart["has_data"]:
                        comparison_data.append({
                            "indicator": chart["indicator"],
                            "unit": chart["unit"],
                            "current_value": None,
                            "previous_value": None,
                            "diff": None,
                            "pct_change": None,
                            "current_count": 0,
                            "previous_count": 0,
                            "insufficient": True,
                        })
                        continue
                    
                    # Obtener valor representativo del mes anterior (último registro del mes anterior)
                    prev_records = ProgressRecord.objects.filter(
                        tracking__trainer=trainer,
                        tracking__user_id=selected_user_id,
                        indicator=chart["indicator"],
                        unit=chart["unit"],
                        recorded_at__date__gte=prev_month_start,
                        recorded_at__date__lte=prev_month_end,
                        value__isnull=False
                    ).order_by("recorded_at")
                    
                    current_records = ProgressRecord.objects.filter(
                        tracking__trainer=trainer,
                        tracking__user_id=selected_user_id,
                        indicator=chart["indicator"],
                        unit=chart["unit"],
                        recorded_at__date__gte=month_start,
                        recorded_at__date__lte=month_end,
                        value__isnull=False
                    ).order_by("recorded_at")
                    
                    prev_last = prev_records.last()
                    current_last = current_records.last()
                    
                    if prev_last and current_last:
                        prev_val = float(prev_last.value)
                        curr_val = float(current_last.value)
                        diff = round(curr_val - prev_val, 2)
                        pct = None
                        if prev_val != 0:
                            pct = round((diff / abs(prev_val)) * 100, 1)
                        
                        comparison_data.append({
                            "indicator": chart["indicator"],
                            "unit": chart["unit"],
                            "current_value": curr_val,
                            "previous_value": prev_val,
                            "diff": diff,
                            "pct_change": pct,
                            "current_count": current_records.count(),
                            "previous_count": prev_records.count(),
                            "insufficient": False,
                            "routine_changed": _check_routine_change(trainer, selected_user_id, month_start, prev_month_start),
                            "previous_month_name": prev_month_name,
                        })
                    else:
                        comparison_data.append({
                            "indicator": chart["indicator"],
                            "unit": chart["unit"],
                            "current_value": float(current_last.value) if current_last else None,
                            "previous_value": float(prev_last.value) if prev_last else None,
                            "diff": None,
                            "pct_change": None,
                            "current_count": current_records.count(),
                            "previous_count": prev_records.count(),
                            "insufficient": True,
                            "routine_changed": _check_routine_change(trainer, selected_user_id, month_start, prev_month_start),
                            "previous_month_name": prev_month_name,
                        })
            
            # Tendencia multi-mes (últimos 6 meses)
            trend_data = []
            for chart in charts_data:
                if not chart["has_data"]:
                    continue
                
                monthly_values = []
                for i in range(6):
                    m = selected_month - i
                    y = selected_year
                    while m <= 0:
                        m += 12
                        y -= 1
                    
                    m_start = date(y, m, 1)
                    m_end = date(y, m, monthrange(y, m)[1])
                    
                    records = ProgressRecord.objects.filter(
                        tracking__trainer=trainer,
                        tracking__user_id=selected_user_id,
                        indicator=chart["indicator"],
                        unit=chart["unit"],
                        recorded_at__date__gte=m_start,
                        recorded_at__date__lte=m_end,
                        value__isnull=False
                    ).order_by("recorded_at")
                    
                    if records.exists():
                        last_val = float(records.last().value)
                        monthly_values.append({
                            "month": f"{m:02d}/{y}",
                            "value": last_val,
                            "count": records.count(),
                        })
                    else:
                        monthly_values.append({
                            "month": f"{m:02d}/{y}",
                            "value": None,
                            "count": 0,
                        })
                
                monthly_values.reverse()
                trend_data.append({
                    "indicator": chart["indicator"],
                    "unit": chart["unit"],
                    "monthly_values": monthly_values,
                })
                
        except RoutineTracking.DoesNotExist:
            pass
    
    context = {
        "users": users,
        "trackings": trackings,
        "selected_user_id": int(selected_user_id) if selected_user_id else None,
        "selected_year": selected_year,
        "selected_month": selected_month,
        "selected_tracking_id": int(effective_tracking_id) if effective_tracking_id else None,
        "compare_previous": compare_previous,
        "charts_data": charts_data,
        "comparison_data": comparison_data,
        "trend_data": trend_data,
        "available_indicators": available_indicators,
        "key_indicators": KEY_INDICATORS,
        "month_name": date(selected_year, selected_month, 1).strftime("%B %Y").capitalize(),
        "today": today,
        "available_years": [str(y) for y in range(2024, today.year + 2)],
        "available_months": [str(m) for m in range(1, 13)],
    }
    return render(request, "tracking/monthly_analysis.html", context)


def _check_routine_change(trainer, user_id, current_month_start, prev_month_start):
    """Verifica si hubo cambio de rutina entre meses."""
    current_tracking = RoutineTracking.objects.filter(
        trainer=trainer,
        user_id=user_id,
        start_date__lte=current_month_start,
    ).filter(
        Q(expected_evaluation_date__gte=current_month_start) | Q(expected_evaluation_date__isnull=True)
    ).select_related("assignment__routine").first()
    
    prev_tracking = RoutineTracking.objects.filter(
        trainer=trainer,
        user_id=user_id,
        start_date__lte=prev_month_start,
    ).filter(
        Q(expected_evaluation_date__gte=prev_month_start) | Q(expected_evaluation_date__isnull=True)
    ).select_related("assignment__routine").first()
    
    if current_tracking and prev_tracking:
        return current_tracking.assignment.routine_id != prev_tracking.assignment.routine_id
    return False


@entrenador_required
def tracking_list_view(request):
    """Listado de seguimientos con filtros avanzados."""
    from django.core.paginator import Paginator
    
    trackings = (
        RoutineTracking.objects.filter(trainer=request.user)
        .select_related("user", "assignment__routine", "trainer")
        .order_by("-start_date")
    )
    
    # Filtros
    status_filter = request.GET.get("status")
    if status_filter:
        trackings = trackings.filter(status=status_filter)
    
    user_filter = request.GET.get("user")
    if user_filter:
        trackings = trackings.filter(user_id=user_filter)
    
    routine_filter = request.GET.get("routine")
    if routine_filter:
        trackings = trackings.filter(assignment__routine_id=routine_filter)
    
    date_from = request.GET.get("date_from")
    if date_from:
        trackings = trackings.filter(start_date__gte=date_from)
    
    date_to = request.GET.get("date_to")
    if date_to:
        trackings = trackings.filter(start_date__lte=date_to)
    
    search = request.GET.get("search")
    if search:
        trackings = trackings.filter(
            Q(user__username__icontains=search)
            | Q(user__first_name__icontains=search)
            | Q(user__last_name__icontains=search)
            | Q(assignment__routine__name__icontains=search)
        )
    
    # Paginación
    paginator = Paginator(trackings, 20)
    page_number = request.GET.get("page")
    page_obj = paginator.get_page(page_number)
    
    # Opciones para filtros
    users = User.objects.filter(
        routine_assignments__trainer=request.user,
        role=User.Role.USUARIO
    ).distinct().order_by("first_name", "last_name")
    
    routines = Routine.objects.filter(
        user_assignments__trainer=request.user
    ).distinct().order_by("name")
    
    context = {
        "page_obj": page_obj,
        "trackings": page_obj.object_list,
        "status_choices": RoutineTracking.Status.choices,
        "current_status": status_filter,
        "search_query": search or "",
        "users": users,
        "routines": routines,
        "current_user": user_filter,
        "current_routine": routine_filter,
        "date_from": date_from or "",
        "date_to": date_to or "",
    }
    return render(request, "tracking/tracking_list.html", context)


@entrenador_required
def tracking_create_view(request, assignment_pk):
    """Crear un seguimiento a partir de una asignación existente."""
    assignment = get_object_or_404(
        UserRoutineAssignment.objects.select_related("user", "routine", "trainer"),
        pk=assignment_pk,
        trainer=request.user,
    )

    # Verificar que no exista ya un seguimiento
    if hasattr(assignment, "tracking"):
        messages.warning(
            request, _("Esta asignación ya tiene un seguimiento asociado.")
        )
        return redirect("tracking:detail", pk=assignment.tracking.pk)

    if request.method == "POST":
        form = RoutineTrackingForm(
            request.POST, trainer=request.user, user=assignment.user, assignment=assignment
        )
        if form.is_valid():
            with transaction.atomic():
                tracking = form.save(commit=False)
                tracking.assignment = assignment
                tracking.user = assignment.user
                tracking.trainer = request.user
                tracking.save()
            messages.success(request, _("Seguimiento iniciado correctamente."))
            return redirect("tracking:detail", pk=tracking.pk)
    else:
        form = RoutineTrackingForm(
            trainer=request.user,
            user=assignment.user,
            assignment=assignment,
            initial={
                "start_date": date.today(),
            },
        )

    context = {
        "form": form,
        "assignment": assignment,
        "title": _("Iniciar seguimiento"),
    }
    return render(request, "tracking/tracking_form.html", context)


# =============================================================================
# Detalle del Seguimiento (Entrenador)
# =============================================================================


@login_required
def tracking_detail_view(request, pk):
    """Detalle completo del seguimiento."""
    tracking = get_object_or_404(
        RoutineTracking.objects.select_related(
            "user",
            "trainer",
            "assignment__routine",
            "assignment__initial_evaluation",
            "assignment__final_evaluation",
            "decision__final_evaluation",
            "decision__new_routine",
            "decision__previous_routine",
        ).prefetch_related("progress_records"),
        pk=pk,
    )

    # Control de permisos
    if not request.user.is_entrenador and tracking.user_id != request.user.pk:
        return HttpResponseForbidden()

    if request.user.is_entrenador and tracking.trainer_id != request.user.pk:
        return HttpResponseForbidden()

    # Obtener evaluaciones
    initial_eval = tracking.initial_evaluation
    final_eval = tracking.final_evaluation

    # Preparar comparación si existe evaluación final
    comparison = None
    if initial_eval and final_eval:
        comparison = build_evaluation_comparison(initial_eval, final_eval)

    # Obtener registros de progreso
    progress_records = tracking.progress_records.all()

    # Preparar evolución de registros de progreso
    progress_evolution = build_progress_evolution(progress_records)

    # Determinar acciones disponibles para el entrenador
    can_record_progress = (
        request.user.is_entrenador
        and tracking.status
        in [
            RoutineTracking.Status.EN_SEGUIMIENTO,
            RoutineTracking.Status.EVALUACION_PENDIENTE,
        ]
    )

    can_create_evaluation = (
        request.user.is_entrenador
        and tracking.status
        in [
            RoutineTracking.Status.EN_SEGUIMIENTO,
            RoutineTracking.Status.EVALUACION_PENDIENTE,
        ]
        and not tracking.final_evaluation
    )

    can_decide = (
        request.user.is_entrenador
        and tracking.final_evaluation
        and tracking.status == RoutineTracking.Status.EVALUACION_PENDIENTE
        and not hasattr(tracking, "decision")
    )

    context = {
        "tracking": tracking,
        "initial_evaluation": initial_eval,
        "final_evaluation": final_eval,
        "comparison": comparison,
        "progress_evolution": progress_evolution,
        "progress_records": progress_records,
        "decision": getattr(tracking, "decision", None),
        "can_record_progress": can_record_progress,
        "can_create_evaluation": can_create_evaluation,
        "can_decide": can_decide,
        "is_trainer_view": request.user.is_entrenador,
    }
    return render(request, "tracking/tracking_detail.html", context)


@entrenador_required
def tracking_update_status_view(request, pk):
    """Actualizar estado del seguimiento (acción del entrenador)."""
    tracking = get_object_or_404(RoutineTracking, pk=pk, trainer=request.user)

    if request.method == "POST":
        new_status = request.POST.get("status")
        if new_status in RoutineTracking.Status.values:
            tracking.status = new_status
            tracking.save(update_fields=["status", "updated_at"])
            messages.success(request, _("Estado actualizado correctamente."))
        else:
            messages.error(request, _("Estado inválido."))
    return redirect("tracking:detail", pk=tracking.pk)


# =============================================================================
# Registro de Progreso (Entrenador)
# =============================================================================


@entrenador_required
def progress_record_create_view(request, tracking_pk):
    """Agregar un registro de evolución al seguimiento."""
    tracking = get_object_or_404(RoutineTracking, pk=tracking_pk, trainer=request.user)

    if request.method == "POST":
        form = ProgressRecordForm(request.POST, tracking=tracking)
        if form.is_valid():
            record = form.save(commit=False)
            record.tracking = tracking
            record.recorded_by = request.user
            record.save()
            messages.success(request, _("Registro de progreso agregado."))
            return redirect("tracking:detail", pk=tracking.pk)
    else:
        form = ProgressRecordForm(tracking=tracking)

    context = {
        "form": form,
        "tracking": tracking,
        "title": _("Agregar registro de progreso"),
    }
    return render(request, "tracking/progress_record_form.html", context)


# =============================================================================
# Evaluación de Seguimiento (Entrenador)
# =============================================================================


@entrenador_required
def followup_evaluation_create_view(request, tracking_pk):
    """Registrar evaluación de seguimiento (tipo SEGUIMIENTO)."""
    tracking = get_object_or_404(RoutineTracking, pk=tracking_pk, trainer=request.user)

    if tracking.final_evaluation:
        messages.warning(request, _("Este seguimiento ya tiene una evaluación de seguimiento."))
        return redirect("tracking:detail", pk=tracking.pk)

    if request.method == "POST":
        form = PhysicalEvaluationFollowUpForm(
            request.POST, user=tracking.user, trainer=request.user
        )
        formset = EvaluationResultFormSet(request.POST, instance=PhysicalEvaluation())

        if form.is_valid() and formset.is_valid():
            with transaction.atomic():
                evaluation = form.save()
                formset.instance = evaluation
                formset.save()

                # Actualizar asignación y seguimiento
                tracking.assignment.final_evaluation = evaluation
                tracking.assignment.save(update_fields=["final_evaluation"])

                tracking.status = RoutineTracking.Status.EVALUACION_PENDIENTE
                tracking.save(update_fields=["status", "updated_at"])

            messages.success(request, _("Evaluación de seguimiento registrada."))
            return redirect("tracking:detail", pk=tracking.pk)
    else:
        form = PhysicalEvaluationFollowUpForm(user=tracking.user, trainer=request.user)
        formset = EvaluationResultFormSet(instance=PhysicalEvaluation())

    context = {
        "form": form,
        "formset": formset,
        "tracking": tracking,
        "title": _("Registrar evaluación de seguimiento"),
    }
    return render(request, "tracking/followup_evaluation_form.html", context)


# =============================================================================
# Decisión del Entrenador
# =============================================================================


@entrenador_required
def tracking_decision_create_view(request, tracking_pk):
    """Registrar la decisión del entrenador tras la evaluación de seguimiento."""
    tracking = get_object_or_404(RoutineTracking, pk=tracking_pk, trainer=request.user)

    if not tracking.final_evaluation:
        messages.error(request, _("Debe registrar la evaluación de seguimiento primero."))
        return redirect("tracking:detail", pk=tracking.pk)

    if hasattr(tracking, "decision"):
        messages.warning(request, _("Este seguimiento ya tiene una decisión registrada."))
        return redirect("tracking:detail", pk=tracking.pk)

    if request.method == "POST":
        form = TrackingDecisionForm(request.POST, tracking=tracking)
        if form.is_valid():
            with transaction.atomic():
                decision = form.save(commit=False)
                decision.tracking = tracking
                decision.decided_by = request.user
                decision.previous_routine = tracking.assignment.routine
                decision.save()

                # Actualizar estado del seguimiento según decisión
                status_map = {
                    TrackingDecision.Decision.MANTENER: RoutineTracking.Status.RUTINA_MANTENIDA,
                    TrackingDecision.Decision.AJUSTAR: RoutineTracking.Status.RUTINA_AJUSTADA,
                    TrackingDecision.Decision.REQUIERE_REVISION: RoutineTracking.Status.REQUIERE_REVISION,
                }
                tracking.status = status_map.get(decision.decision, tracking.status)
                tracking.save(update_fields=["status", "updated_at"])

            messages.success(request, _("Decisión registrada correctamente."))
            return redirect("tracking:detail", pk=tracking.pk)
    else:
        form = TrackingDecisionForm(tracking=tracking)

    context = {
        "form": form,
        "tracking": tracking,
        "title": _("Registrar decisión de seguimiento"),
    }
    return render(request, "tracking/tracking_decision_form.html", context)


# =============================================================================
# Nuevo Periodo de Seguimiento (Entrenador)
# =============================================================================


@entrenador_required
@transaction.atomic
def tracking_new_period_view(request, tracking_pk):
    """Iniciar un nuevo periodo de seguimiento (manteniendo la misma rutina)."""
    periods = RoutineTracking.objects.all()
    if request.method == "POST":
        periods = periods.select_for_update()
    tracking = get_object_or_404(periods, pk=tracking_pk, trainer=request.user)

    # Solo permitir si la decisión fue MANTENER
    if not hasattr(tracking, "decision") or tracking.decision.decision != TrackingDecision.Decision.MANTENER:
        messages.error(
            request,
            _("Solo se puede iniciar un nuevo periodo si la decisión fue MANTENER."),
        )
        return redirect("tracking:detail", pk=tracking.pk)

    if request.method == "POST":
        # La renovación ya registra el seguimiento de origen en esta observación.
        continuation = "Continuación del seguimiento previo (ID: {}).".format(tracking.pk)
        existing_period = RoutineTracking.objects.filter(
            user_id=tracking.user_id, trainer=request.user, observations=continuation,
        ).order_by("pk").first()
        if existing_period:
            return redirect("tracking:detail", pk=existing_period.pk)

        source_assignment = tracking.assignment
        source_plan = getattr(source_assignment, "personalized_plan", None)
        start_date = date.today()
        new_assignment = UserRoutineAssignment.objects.create(
            user=tracking.user,
            routine=source_assignment.routine,
            trainer=request.user,
            start_date=start_date,
            status=UserRoutineAssignment.Status.EN_PROGRESO,
            planned_sessions=tracking.planned_sessions,
            completed_sessions=0,
            observations=_("Nuevo periodo iniciado tras decisión de mantener rutina."),
        )
        if (
            source_plan
            and source_plan.status == PersonalizedRoutinePlan.Status.ASSIGNED
            and source_plan.approved_by_id
            and source_plan.approved_at
        ):
            renewed_plan = PersonalizedRoutinePlan(
                assignment=new_assignment,
                client_id=source_plan.client_id,
                trainer_id=source_plan.trainer_id,
                base_routine_id=source_plan.base_routine_id,
                status=source_plan.status,
                content=source_plan.content,
                approved_by_id=source_plan.approved_by_id,
                approved_at=source_plan.approved_at,
            )
            renewed_plan.full_clean()
            renewed_plan.save()

        new_tracking = RoutineTracking.objects.create(
            assignment=new_assignment,
            user=tracking.user,
            trainer=request.user,
            start_date=start_date,
            observations=continuation,
        )

        messages.success(request, _("Nuevo periodo de seguimiento iniciado."))
        return redirect("tracking:detail", pk=new_tracking.pk)

    context = {
        "tracking": tracking,
        "title": _("Iniciar nuevo periodo de seguimiento"),
    }
    return render(request, "tracking/tracking_new_period.html", context)


# =============================================================================
# Panel del Usuario: Mi Progreso
# =============================================================================


@login_required
def my_progress_view(request):
    """Panel del usuario: muestra su seguimiento activo o historial."""
    # Buscar seguimiento activo
    active_tracking = (
        RoutineTracking.objects.filter(user=request.user)
        .select_related(
            "assignment__routine",
            "assignment__trainer",
            "decision__new_routine",
        )
        .prefetch_related("progress_records")
        .filter(
            status__in=[
                RoutineTracking.Status.EN_SEGUIMIENTO,
                RoutineTracking.Status.EVALUACION_PENDIENTE,
                RoutineTracking.Status.EVALUADO,
            ]
        )
        .order_by("-start_date")
        .first()
    )

    # Si no hay activo, buscar el más reciente
    if not active_tracking:
        active_tracking = (
            RoutineTracking.objects.filter(user=request.user)
            .select_related("assignment__routine", "decision__new_routine")
            .order_by("-start_date")
            .first()
        )

    # Obtener evaluaciones si existe seguimiento
    initial_eval = None
    final_eval = None
    comparison = None
    progress_records = []
    progress_evolution = []

    if active_tracking:
        initial_eval = active_tracking.initial_evaluation
        final_eval = active_tracking.final_evaluation
        progress_records = list(active_tracking.progress_records.all())

        if initial_eval and final_eval:
            comparison = build_evaluation_comparison(initial_eval, final_eval)
        
        progress_evolution = build_progress_evolution(progress_records)

    context = {
        "tracking": active_tracking,
        "initial_evaluation": initial_eval,
        "final_evaluation": final_eval,
        "comparison": comparison,
        "progress_evolution": progress_evolution,
        "progress_records": progress_records,
        "decision": getattr(active_tracking, "decision", None) if active_tracking else None,
        "has_active": active_tracking is not None,
    }
    return render(request, "tracking/my_progress.html", context)


# =============================================================================
# Funciones auxiliares
# =============================================================================


def build_evaluation_comparison(initial_eval: PhysicalEvaluation, final_eval: PhysicalEvaluation):
    """Construye una comparación entre dos evaluaciones."""
    initial_results = {r.test_name: r for r in initial_eval.results.all()}
    final_results = {r.test_name: r for r in final_eval.results.all()}

    all_tests = set(initial_results.keys()) | set(final_results.keys())

    comparison = []
    for test_name in sorted(all_tests):
        initial = initial_results.get(test_name)
        final = final_results.get(test_name)

        if not initial or not final:
            # Solo existe en una de las dos
            comparison.append(
                {
                    "test_name": test_name,
                    "initial_value": str(initial.value) if initial else None,
                    "initial_unit": initial.unit if initial else None,
                    "final_value": str(final.value) if final else None,
                    "final_unit": final.unit if final else None,
                    "difference": None,
                    "pct_change": None,
                    "interpretation": _("Información insuficiente para determinar la evolución"),
                    "comparable": False,
                }
            )
            continue

        # Verificar unidades compatibles
        if initial.unit != final.unit:
            comparison.append(
                {
                    "test_name": test_name,
                    "initial_value": str(initial.value),
                    "initial_unit": initial.unit,
                    "final_value": str(final.value),
                    "final_unit": final.unit,
                    "difference": None,
                    "pct_change": None,
                    "interpretation": _("Unidades incompatibles para comparar"),
                    "comparable": False,
                }
            )
            continue

        try:
            init_val = float(initial.value)
            final_val = float(final.value)
            diff = final_val - init_val

            if init_val != 0:
                pct = round((diff / abs(init_val)) * 100, 1)
            else:
                pct = None

            # Interpretación genérica (el entrenador decide según objetivo)
            if pct is not None:
                if diff > 0:
                    interpretation = _("Aumento de {:.1f}%").format(pct)
                elif diff < 0:
                    interpretation = _("Disminución de {:.1f}%").format(abs(pct))
                else:
                    interpretation = _("Sin cambios")
            else:
                interpretation = _("Cambio absoluto (base 0)")

            comparison.append(
                {
                    "test_name": test_name,
                    "initial_value": str(initial.value),
                    "initial_unit": initial.unit,
                    "final_value": str(final.value),
                    "final_unit": final.unit,
                    "difference": round(diff, 2),
                    "pct_change": pct,
                    "interpretation": interpretation,
                    "comparable": True,
                }
            )
        except (ValueError, TypeError):
            comparison.append(
                {
                    "test_name": test_name,
                    "initial_value": str(initial.value),
                    "initial_unit": initial.unit,
                    "final_value": str(final.value),
                    "final_unit": final.unit,
                    "difference": None,
                    "pct_change": None,
                    "interpretation": _("Valores no numéricos, no comparables"),
                    "comparable": False,
                }
            )

    return comparison


def build_progress_evolution(progress_records):
    """
    Construye datos de evolución a partir de registros de progreso.
    
    Agrupa registros por indicador y unidad, ordenados cronológicamente.
    Retorna un dict con clave 'indicador|unidad' para separar por unidades.
    """
    from collections import defaultdict
    
    # Filtrar solo registros con valor numérico e indicador
    valid_records = [
        r for r in progress_records
        if r.indicator and r.value is not None
    ]
    
    # Agrupar por indicador + unidad (clave compuesta)
    grouped = defaultdict(list)
    for record in valid_records:
        key = f"{record.indicator}|{record.unit}" if record.unit else record.indicator
        grouped[key].append({
            "date": record.recorded_at,
            "value": float(record.value),
            "unit": record.unit,
            "indicator": record.indicator,
            "record_type": record.record_type,
            "observations": record.observations,
        })
    
    # Ordenar cada grupo por fecha
    for key in grouped:
        grouped[key].sort(key=lambda x: x["date"])
    
    # Construir resultado estructurado
    evolution = []
    for key, records in grouped.items():
        if not records:
            continue
        
        first = records[0]
        last = records[-1]
        
        # Calcular diferencia total
        total_diff = round(last["value"] - first["value"], 2)
        pct_change = None
        if first["value"] != 0:
            pct_change = round((total_diff / abs(first["value"])) * 100, 1)
        
        evolution.append({
            "indicator": first["indicator"],
            "unit": first["unit"],
            "records": records,
            "first_record": first,
            "last_record": last,
            "total_records": len(records),
            "total_difference": total_diff,
            "pct_change": pct_change,
            "chart_data": {
                "labels": [r["date"].strftime("%d/%m/%Y") for r in records],
                "values": [r["value"] for r in records],
            }
        })
    
    # Ordenar por indicador para consistencia
    evolution.sort(key=lambda x: x["indicator"].lower())
    
    return evolution
