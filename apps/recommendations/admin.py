"""Admin del módulo de recomendaciones."""

from django.contrib import admin

from .models import Recommendation, RecommendationEvaluation


@admin.register(Recommendation)
class RecommendationAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "recommended_routine_name",
        "knn_peers_count",
        "recommendation_mode",
        "created_at",
        "evaluated",
    )
    list_filter = ("recommendation_mode", "evaluated", "created_at")
    search_fields = ("user__username", "recommended_routine_name")
    date_hierarchy = "created_at"
    ordering = ("-created_at",)


@admin.register(RecommendationEvaluation)
class RecommendationEvaluationAdmin(admin.ModelAdmin):
    list_display = (
        "recommendation",
        "evaluator",
        "rating",
        "created_at",
    )
    list_filter = ("rating", "created_at")
    search_fields = (
        "recommendation__user__username",
        "evaluator__username",
    )
    raw_id_fields = ("recommendation", "evaluator")
    date_hierarchy = "created_at"
    ordering = ("-created_at",)