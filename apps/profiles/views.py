"""Vistas de perfil e IMC de Zpasio."""

from django.contrib import messages
from django.contrib.auth import get_user_model
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.db.models import Q, Value
from django.db.models.functions import Concat
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.translation import gettext_lazy as _

from apps.accounts.forms import TrainerClientRegisterForm
from apps.accounts.permissions import entrenador_required
from .forms import PhysicalDataForm, ProfileForm
from .models import PhysicalData, Profile

User = get_user_model()


@login_required
def profile_detail_view(request):
    """Muestra el perfil del usuario autenticado (con datos físicos e IMC)."""
    profile, _ = Profile.objects.get_or_create(user=request.user)
    physical_data = getattr(request.user, "physical_data", None)
    routine_assignments = (
        request.user.routine_assignments.select_related("routine", "trainer", "initial_evaluation", "final_evaluation")
        .order_by("-start_date")
    )

    context = {
        "profile": profile,
        "physical_data": physical_data,
        "routine_assignments": routine_assignments,
    }
    return render(request, "profiles/profile_detail.html", context)


@login_required
@transaction.atomic
def profile_edit_view(request):
    """Edición de datos personales del usuario autenticado."""
    profile, _created = Profile.objects.get_or_create(user=request.user)

    if request.method == "POST":
        form = ProfileForm(request.POST, instance=profile)
        if form.is_valid():
            form.save()
            messages.success(request, _("Perfil actualizado correctamente."))
            return redirect("profiles:detail")
    else:
        form = ProfileForm(instance=profile)

    return render(request, "profiles/profile_edit.html", {"form": form})


@login_required
@transaction.atomic
def physical_data_edit_view(request):
    """Edición de datos físicos del usuario autenticado."""
    physical_data = getattr(request.user, "physical_data", None)

    if request.method == "POST":
        form = PhysicalDataForm(request.POST, instance=physical_data)
        if form.is_valid():
            obj = form.save(commit=False)
            obj.user = request.user
            obj.save()
            messages.success(request, _("Datos físicos actualizados correctamente."))
            return redirect("profiles:detail")
    else:
        form = PhysicalDataForm(instance=physical_data)

    return render(request, "profiles/physical_data_edit.html", {"form": form})


@entrenador_required
def entrenador_client_list_view(request):
    """Lista de usuarios/clientes visible para el entrenador."""
    clients = User.objects.filter(role=User.Role.USUARIO).order_by("username")
    search_query = " ".join(request.GET.get("search", "").split())
    if search_query:
        matches = (
            Q(first_name__icontains=search_query)
            | Q(last_name__icontains=search_query)
            | Q(username__icontains=search_query)
            | Q(email__icontains=search_query)
        )
        if " " in search_query:
            clients = clients.alias(search_full_name=Concat("first_name", Value(" "), "last_name"))
            matches |= Q(search_full_name__icontains=search_query)
        clients = clients.filter(matches)
    return render(
        request,
        "profiles/client_list.html",
        {"clients": clients, "search_query": search_query},
    )


@entrenador_required
def entrenador_client_detail_view(request, username):
    """Detalle del perfil de un cliente (solo para el entrenador)."""
    client = get_object_or_404(User, username=username, role=User.Role.USUARIO)
    profile = getattr(client, "profile", None)
    physical_data = getattr(client, "physical_data", None)
    evaluations = (
        client.physical_evaluations.select_related("trainer")
        .prefetch_related("results")
    )
    routine_assignments = (
        client.routine_assignments.select_related("routine", "trainer", "initial_evaluation", "final_evaluation")
        .order_by("-start_date")
    )

    context = {
        "client": client,
        "profile": profile,
        "physical_data": physical_data,
        "evaluations": evaluations,
        "routine_assignments": routine_assignments,
    }
    return render(request, "profiles/client_detail.html", context)


@login_required
def entrenador_client_register_view(request):
    """Permite a un entrenador registrar un nuevo cliente."""
    if request.method == "POST":
        form = TrainerClientRegisterForm(request.POST)
        if form.is_valid():
            user = form.save(request.user)
            messages.success(
                request,
                _("Cliente registrado correctamente. Nombre: {username}").format(
                    username=user.username
                ),
            )
            return redirect("profiles:client_list")
    else:
        form = TrainerClientRegisterForm()

    return render(
        request,
        "profiles/client_register_form.html",
        {"form": form},
    )
