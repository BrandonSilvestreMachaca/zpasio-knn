"""Configuración de URLs del proyecto Zpasio."""

from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("apps.accounts.urls")),
    path("perfil/", include("apps.profiles.urls")),
    path("ejercicios/", include("apps.exercises.urls")),
    path("rutinas/", include("apps.routines.urls")),
    path("evaluaciones/", include("apps.assessments.urls")),
    path("tracking/", include("apps.tracking.urls")),
    path("recomendaciones/", include("apps.recommendations.urls")),
]