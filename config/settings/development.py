import os

from .base import *  # noqa: F401, F403

ALLOWED_HOSTS = ["localhost", "127.0.0.1"]

# Motor de base de datos activo: "postgresql" o "sqlite"
DJANGO_DB_ENGINE = os.environ.get("DB_ENGINE", "sqlite")

if DJANGO_DB_ENGINE == "postgresql":
    # Usa la configuración PostgreSQL de base.py (cargada desde .env)
    # No es necesario sobrescribir DATABASES; base.py ya la tiene configurada.
    pass
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / "db.sqlite3",
        }
    }