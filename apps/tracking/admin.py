"""Admin del módulo de seguimiento."""

from django.contrib import admin

from .models import ProgressRecord, RoutineTracking, TrackingDecision


@admin.register(RoutineTracking)
class RoutineTrackingAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "user",
        "assignment",
        "trainer",
        "start_date",
        "expected_evaluation_date",
        "status",
        "progress_percentage",
    )
    list_filter = ("status", "trainer", "start_date")
    search_fields = ("user__username", "user__first_name", "user__last_name", "assignment__routine__name")
    readonly_fields = ("created_at", "updated_at", "expected_evaluation_date", "progress_percentage")
    date_hierarchy = "start_date"
    ordering = ("-start_date",)


@admin.register(ProgressRecord)
class ProgressRecordAdmin(admin.ModelAdmin):
    list_display = ("id", "tracking", "record_type", "indicator", "value", "unit", "recorded_by", "recorded_at")
    list_filter = ("record_type", "recorded_at")
    search_fields = ("tracking__user__username", "indicator")
    readonly_fields = ("created_at", "updated_at") if hasattr(ProgressRecord, "created_at") else ()
    date_hierarchy = "recorded_at"
    ordering = ("-recorded_at",)


@admin.register(TrackingDecision)
class TrackingDecisionAdmin(admin.ModelAdmin):
    list_display = ("id", "tracking", "decision", "previous_routine", "new_routine", "decided_by", "decided_at")
    list_filter = ("decision", "decided_at")
    search_fields = ("tracking__user__username", "reason")
    readonly_fields = ("decided_at",)
    date_hierarchy = "decided_at"
    ordering = ("-decided_at",)