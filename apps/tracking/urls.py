"""URLs del módulo de seguimiento y evolución."""

from django.urls import path

from . import views

app_name = "tracking"

urlpatterns = [
    # Panel del entrenador
    path("", views.tracking_dashboard_view, name="dashboard"),
    path("lista/", views.tracking_list_view, name="list"),
    path("analisis-mensual/", views.monthly_analysis_view, name="monthly_analysis"),
    path(
        "nuevo/<int:assignment_pk>/",
        views.tracking_create_view,
        name="create",
    ),
    path("<int:pk>/", views.tracking_detail_view, name="detail"),
    path(
        "<int:pk>/estado/",
        views.tracking_update_status_view,
        name="update_status",
    ),
    # Registro de progreso
    path(
        "<int:tracking_pk>/progreso/nuevo/",
        views.progress_record_create_view,
        name="progress_create",
    ),
    # Evaluación de seguimiento
    path(
        "<int:tracking_pk>/evaluacion/nueva/",
        views.followup_evaluation_create_view,
        name="evaluation_create",
    ),
    # Decisión del entrenador
    path(
        "<int:tracking_pk>/decision/nueva/",
        views.tracking_decision_create_view,
        name="decision_create",
    ),
    # Nuevo periodo
    path(
        "<int:tracking_pk>/nuevo-periodo/",
        views.tracking_new_period_view,
        name="new_period",
    ),
    # Panel del usuario
    path("mi-progreso/", views.my_progress_view, name="my_progress"),
]