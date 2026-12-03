"""URLs de la aplicación de recomendaciones."""

from django.urls import path

from . import equivalence_views, views
from .substitution_review import substitution_review_view

app_name = "recommendations"

urlpatterns = [
    path("modelo/rendimiento/", views.model_performance_view, name="model_performance"),
    path("equivalencias/full-body/", equivalence_views.equivalence_list_view, name="equivalence_list"),
    path("equivalencias/full-body/nueva/", equivalence_views.equivalence_propose_view, name="equivalence_propose"),
    path("equivalencias/full-body/<int:pk>/", equivalence_views.equivalence_detail_view, name="equivalence_detail"),
    path("equivalencias/full-body/<int:pk>/nueva-version/", equivalence_views.equivalence_propose_view, name="equivalence_new_version"),
    path("equivalencias/full-body/<int:pk>/autorizar/", equivalence_views.equivalence_authorize_view, name="equivalence_authorize"),
    path("equivalencias/full-body/<int:pk>/revocar/", equivalence_views.equivalence_revoke_view, name="equivalence_revoke"),
    path("propuestas/<int:pk>/", views.personalized_plan_detail_view, name="personalized_plan_detail"),
    path("propuestas/<int:pk>/asignar/", views.personalized_plan_assign_view, name="personalized_plan_assign"),
    path("<str:username>/guardar-propuesta/", views.personalized_plan_save_view, name="personalized_plan_save"),
    path("<str:username>/revisar-sustituciones/", substitution_review_view, name="substitution_review"),
    path(
        "<str:username>/",
        views.recommendation_generate_view,
        name="generate",
    ),
]
