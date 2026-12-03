"""Valida el lote sintético de la defensa sin conectarse a una base de datos."""

import json
from datetime import date
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from apps.profiles.forms import PhysicalDataForm, ProfileForm
from apps.profiles.models import PhysicalData


class Command(BaseCommand):
    help = "Previsualiza y valida los 15 perfiles ficticios del lote defensa01."
    requires_system_checks = []

    def add_arguments(self, parser):
        parser.add_argument(
            "--reference-date",
            type=date.fromisoformat,
            default=date.today(),
            help="Fecha de referencia para las edades en formato AAAA-MM-DD.",
        )

    def handle(self, *args, **options):
        source = Path(__file__).with_name("demo_defensa01.json")
        with source.open(encoding="utf-8") as manifest:
            batch = json.load(manifest)
        clients = batch["profiles"]
        expected_names = {f"demo_defensa01_cliente_{n:02d}" for n in range(1, 16)}
        if (
            batch["batch"] != "defensa01"
            or batch["synthetic"] is not True
            or len(clients) != 15
            or {client["username"] for client in clients} != expected_names
        ):
            raise CommandError("El manifiesto no corresponde al lote sintético defensa01.")

        reference = options["reference_date"]
        rows = []
        for client in clients:
            username = client["username"]
            age = client["age"]
            if age < 18 or client["email"] != f"{username}@example.invalid":
                raise CommandError(f"{username}: edad o correo DEMO inválido.")
            # El 1 de enero permite mantener la edad declarada en la fecha de referencia.
            birth_date = date(reference.year - age, 1, 1)
            profile = ProfileForm({**client["profile"], "birth_date": birth_date})
            physical = PhysicalDataForm(client["physical_data"])
            if not profile.is_valid() or not physical.is_valid():
                raise CommandError(f"{username}: {profile.errors.as_text()} {physical.errors.as_text()}")
            bmi = PhysicalData.calculate_bmi(
                physical.cleaned_data["weight_kg"], physical.cleaned_data["height_cm"]
            )
            rows.append(f"{username} · {age} años · nacimiento {birth_date} · IMC {bmi}")

        self.stdout.write("DEMO SINTÉTICA defensa01 · previsualización sin persistencia")
        for row in rows:
            self.stdout.write(row)
        self.stdout.write(self.style.SUCCESS(f"{len(rows)} perfiles validados."))
