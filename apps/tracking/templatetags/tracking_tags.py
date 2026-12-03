"""Etiquetas de plantilla personalizadas para el módulo tracking."""

from django import template
from django.template.defaultfilters import slugify as django_slugify
from django.utils.text import slugify

register = template.Library()


@register.filter
def filter_evaluaciones_pendientes(trackings_queryset):
    """Filtra seguimientos que están en estado EVALUACION_PENDIENTE."""
    from apps.tracking.models import RoutineTracking
    return trackings_queryset.filter(status=RoutineTracking.Status.EVALUACION_PENDIENTE)


@register.filter
def get_user_name(users_queryset, user_id):
    """Obtiene el nombre completo de un usuario por ID."""
    try:
        user = users_queryset.get(pk=user_id)
        return user.full_name or user.username
    except Exception:
        return ""


@register.filter
def slugify_custom(value):
    """Slugify personalizado para usar en IDs de JavaScript."""
    return slugify(value).replace('-', '_')


@register.filter
def chart_data_id(prefix, counter):
    """Construye un ID para json_script: prefix + counter."""
    return f"{prefix}{counter}"