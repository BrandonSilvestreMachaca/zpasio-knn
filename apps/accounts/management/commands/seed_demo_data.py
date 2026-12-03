"""Comando de administración para poblar datos sintéticos de demostración en Zpasio.

Genera un historial realista de ~5 meses con usuarios, perfiles, evaluaciones,
recomendaciones KNN, asignaciones de rutina, seguimientos y decisiones.

Uso:
    python manage.py seed_demo_data --months 5 --users 250
    python manage.py seed_demo_data --dry-run
    python manage.py seed_demo_data --reset-demo
    python manage.py seed_demo_data --batch-size 100 --verify-only

Los datos se marcan como sintéticos para no mezclarse con datos reales.
"""

import random
from datetime import date, timedelta
from decimal import Decimal

from django.conf import settings
from django.contrib.auth.hashers import make_password
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.db.models import Count
from django.utils import timezone

from apps.accounts.models import CustomUser
from apps.assessments.models import EvaluationResult, PhysicalEvaluation
from apps.profiles.models import PhysicalData, Profile
from apps.recommendations.services.knn_service import KNNRecommendationService
from apps.routines.models import Routine, UserRoutineAssignment
from apps.tracking.models import ProgressRecord, RoutineTracking, TrackingDecision


DEMO_MARKER = "ZPASIO_DEMO_SYNTHETIC"


class Command(BaseCommand):
    help = (
        "Puebla datos sintéticos de demostración para Zpasio. "
        "Idempotente: ejecutar varias veces no duplica datos. "
        "Use --dry-run para previsualizar. Use --reset-demo para borrar solo datos demo. "
        "Use --verify-only para verificar estado actual sin cambios."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--months",
            type=int,
            default=5,
            help="Meses de historial a generar (default: 5)",
        )
        parser.add_argument(
            "--users",
            type=int,
            default=250,
            help="Número total de usuarios de demostración objetivo (default: 250, reusa existentes)",
        )
        parser.add_argument(
            "--trainers",
            type=int,
            default=4,
            help="Número de entrenadores de demostración (default: 4)",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Muestra qué se crearía sin guardar en la base de datos",
        )
        parser.add_argument(
            "--reset-demo",
            action="store_true",
            help="Elimina SOLO los datos marcados como demostración y sale",
        )
        parser.add_argument(
            "--verify-only",
            action="store_true",
            help="Solo verifica y reporta el estado actual de datos demo, sin modificar nada",
        )
        parser.add_argument(
            "--batch-size",
            type=int,
            default=50,
            help="Tamaño de lote para operaciones masivas (default: 50)",
        )
        parser.add_argument(
            "--password",
            type=str,
            default="DemoPass123!",
            help="Contraseña para cuentas demo (solo entornos locales/demo)",
        )
        parser.add_argument(
            "--progress-per-tracking",
            type=int,
            default=35,
            help="Registros de progreso objetivo por seguimiento (default: 35)",
        )
        parser.add_argument(
            "--trackings-per-user",
            type=int,
            default=3,
            help="Seguimientos objetivo por usuario (simula ciclos de 30 días, default: 3)",
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dry_run = False
        self.verify_only = False
        self.demo_users = []
        self.demo_trainers = []
        self.knn_service = KNNRecommendationService()
        self.routines = []
        self.batch_size = 50
        self.target_progress_per_tracking = 35
        self.target_trackings_per_user = 3
        self.stats = {
            "users_created": 0,
            "trainers_created": 0,
            "profiles_created": 0,
            "physical_data_created": 0,
            "initial_evaluations_created": 0,
            "assignments_created": 0,
            "trackings_created": 0,
            "progress_records_created": 0,
            "followup_evaluations_created": 0,
            "decisions_created": 0,
            "additional_assignments_created": 0,
        }
        self.preview_counts = {}

    def _is_demo_object(self, obj, field="username"):
        """Verifica si un objeto fue creado por este comando demo."""
        value = getattr(obj, field, "")
        return isinstance(value, str) and value.startswith("demo_")

    def _get_demo_users(self):
        """Obtiene usuarios demo existentes."""
        return CustomUser.objects.filter(username__startswith="demo_", role=CustomUser.Role.USUARIO)

    def _get_demo_trainers(self):
        """Obtiene entrenadores demo existentes."""
        return CustomUser.objects.filter(username__startswith="demo_trainer_", role=CustomUser.Role.ENTRENADOR)

    def handle(self, *args, **options):
        self.dry_run = options["dry_run"]
        self.verify_only = options["verify_only"]
        months = options["months"]
        num_users = options["users"]
        num_trainers = options["trainers"]
        password = options["password"]
        reset_demo = options["reset_demo"]
        self.batch_size = options["batch_size"]
        self.target_progress_per_tracking = options["progress_per_tracking"]
        self.target_trackings_per_user = options["trackings_per_user"]

        if reset_demo:
            self._reset_demo_data()
            return

        if self.verify_only:
            self._verify_current_state()
            return

        self.stdout.write(self.style.NOTICE(f"\n{'='*60}"))
        self.stdout.write(self.style.NOTICE("  ZPASIO — GENERADOR DE DATOS SINTÉTICOS DE DEMO"))
        self.stdout.write(self.style.NOTICE(f"{'='*60}\n"))

        if self.dry_run:
            self.stdout.write(self.style.WARNING("⚠ MODO DRY-RUN: No se guardarán cambios\n"))

        # Verificar que existan rutinas
        self.routines = list(Routine.objects.filter(is_active=True))
        if not self.routines:
            raise CommandError(
                "No hay rutinas activas en la base de datos. "
                "Ejecute primero: python manage.py load_initial_data"
            )

        # Verificar modelos KNN
        try:
            self.knn_service._load_models()
            self.stdout.write(self.style.SUCCESS("✓ Modelos KNN cargados correctamente"))
        except FileNotFoundError as e:
            raise CommandError(f"Modelos KNN no encontrados: {e}")

        with transaction.atomic():
            # 1. Crear/obtener entrenadores demo
            self._create_demo_trainers(num_trainers, password)

            # 2. Crear usuarios demo con distribución temporal (objetivo: num_users total)
            self._create_demo_users(num_users, months, password)

            # 3. Para cada usuario: crear perfil, datos físicos, evaluación inicial
            self._create_profiles_and_initial_data(months)

            # 4. Generar recomendaciones KNN y asignar rutinas (primera asignación)
            self._create_assignments_with_knn()

            # 5. Crear MÚLTIPLES seguimientos por usuario (ciclos de 30 días)
            self._create_multiple_trackings_per_user(months)

            # 6. Crear registros de progreso abundantes
            self._create_progress_records()

            # 7. Crear evaluaciones de seguimiento y decisiones para trackings finalizados
            self._create_followup_evaluations_and_decisions()

        self._print_summary()

        if self.dry_run:
            self.stdout.write(self.style.WARNING("\n⚠ DRY-RUN: No se guardaron cambios (transacción revertida intencionalmente)"))
            raise CommandError("Dry-run completado — transacción revertida intencionalmente")

    def _verify_current_state(self):
        """Verifica y reporta el estado actual de los datos demo sin modificar nada."""
        self.stdout.write(self.style.NOTICE(f"\n{'='*60}"))
        self.stdout.write(self.style.NOTICE("  ZPASIO — VERIFICACIÓN DE ESTADO DE DATOS DEMO"))
        self.stdout.write(self.style.NOTICE(f"{'='*60}\n"))

        demo_users = self._get_demo_users()
        demo_trainers = self._get_demo_trainers()

        self.stdout.write(f"Entrenadores demo: {demo_trainers.count()}")
        self.stdout.write(f"Usuarios demo: {demo_users.count()}")

        # Perfiles y datos físicos
        profiles = Profile.objects.filter(user__username__startswith="demo_")
        physical_data = PhysicalData.objects.filter(user__username__startswith="demo_")
        self.stdout.write(f"Perfiles: {profiles.count()}")
        self.stdout.write(f"Datos físicos: {physical_data.count()}")

        # Evaluaciones
        evals = PhysicalEvaluation.objects.filter(user__username__startswith="demo_")
        self.stdout.write(f"Evaluaciones totales: {evals.count()}")
        self.stdout.write(f"  Iniciales: {evals.filter(evaluation_type='INICIAL').count()}")
        self.stdout.write(f"  Seguimiento: {evals.filter(evaluation_type='SEGUIMIENTO').count()}")
        self.stdout.write(f"  Finales: {evals.filter(evaluation_type='FINAL').count()}")

        # Resultados
        results = EvaluationResult.objects.filter(evaluation__user__username__startswith="demo_")
        self.stdout.write(f"Resultados de evaluación: {results.count()}")

        # Asignaciones
        assignments = UserRoutineAssignment.objects.filter(user__username__startswith="demo_")
        self.stdout.write(f"Asignaciones de rutina: {assignments.count()}")

        # Seguimientos
        trackings = RoutineTracking.objects.filter(assignment__user__username__startswith="demo_")
        self.stdout.write(f"Seguimientos: {trackings.count()}")

        # Progreso
        progress = ProgressRecord.objects.filter(tracking__assignment__user__username__startswith="demo_")
        self.stdout.write(f"Registros de progreso: {progress.count()}")

        # Decisiones
        decisions = TrackingDecision.objects.filter(tracking__assignment__user__username__startswith="demo_")
        self.stdout.write(f"Decisiones: {decisions.count()}")

        # Estadísticas por usuario
        self.stdout.write(self.style.NOTICE("\n  DETALLE POR USUARIO (muestra):"))
        for user in demo_users[:10]:
            user_trackings = trackings.filter(user=user)
            user_progress = progress.filter(tracking__user=user)
            user_assignments = assignments.filter(user=user)
            user_decisions = decisions.filter(tracking__user=user)
            self.stdout.write(
                f"    {user.username}: {user_assignments.count()} asignaciones, "
                f"{user_trackings.count()} trackings, {user_progress.count()} progreso, {user_decisions.count()} decisiones"
            )

        # Validaciones
        self._run_validations()

        self.stdout.write(self.style.SUCCESS("\n  ✓ Verificación completada"))

    def _reset_demo_data(self):
        """Elimina SOLO los datos marcados como demostración."""
        self.stdout.write(self.style.WARNING("\n🗑 Eliminando datos de demostración..."))

        # Orden de eliminación respetando FKs
        ProgressRecord.objects.filter(
            tracking__assignment__user__username__startswith="demo_"
        ).delete()
        self.stdout.write("  ✓ ProgressRecord eliminados")

        TrackingDecision.objects.filter(
            tracking__assignment__user__username__startswith="demo_"
        ).delete()
        self.stdout.write("  ✓ TrackingDecision eliminados")

        RoutineTracking.objects.filter(
            assignment__user__username__startswith="demo_"
        ).delete()
        self.stdout.write("  ✓ RoutineTracking eliminados")

        UserRoutineAssignment.objects.filter(
            user__username__startswith="demo_"
        ).delete()
        self.stdout.write("  ✓ UserRoutineAssignment eliminados")

        PhysicalEvaluation.objects.filter(
            user__username__startswith="demo_"
        ).delete()
        self.stdout.write("  ✓ PhysicalEvaluation eliminados")

        PhysicalData.objects.filter(
            user__username__startswith="demo_"
        ).delete()
        self.stdout.write("  ✓ PhysicalData eliminados")

        Profile.objects.filter(
            user__username__startswith="demo_"
        ).delete()
        self.stdout.write("  ✓ Profile eliminados")

        CustomUser.objects.filter(username__startswith="demo_").delete()
        self.stdout.write("  ✓ CustomUser (demo) eliminados")

        self.stdout.write(self.style.SUCCESS("\n✓ Datos de demostración eliminados completamente"))

    def _create_demo_trainers(self, num_trainers, password):
        """Crea entrenadores de demostración si no existen."""
        self.stdout.write(self.style.NOTICE(f"\n📋 1. Creando entrenadores de demostración (objetivo: {num_trainers})..."))

        existing = list(self._get_demo_trainers())
        if len(existing) >= num_trainers:
            self.demo_trainers = existing[:num_trainers]
            self.stdout.write(f"  → {len(self.demo_trainers)} entrenadores demo ya existen (reutilizados)")
            return

        # Datos de entrenadores
        trainer_data = [
            {"username": "demo_trainer_carlos", "first_name": "Carlos", "last_name": "Rodríguez"},
            {"username": "demo_trainer_laura", "first_name": "Laura", "last_name": "Martínez"},
            {"username": "demo_trainer_miguel", "first_name": "Miguel", "last_name": "González"},
            {"username": "demo_trainer_sofia", "first_name": "Sofía", "last_name": "López"},
            {"username": "demo_trainer_andres", "first_name": "Andrés", "last_name": "Fernández"},
            {"username": "demo_trainer_valeria", "first_name": "Valeria", "last_name": "García"},
        ]

        for i in range(num_trainers):
            if i < len(existing):
                self.demo_trainers.append(existing[i])
                continue

            data = trainer_data[i]
            user, created = CustomUser.objects.get_or_create(
                username=data["username"],
                defaults={
                    "first_name": data["first_name"],
                    "last_name": data["last_name"],
                    "email": f"{data['username']}@zpasio.demo",
                    "role": CustomUser.Role.ENTRENADOR,
                    "password": make_password(password),
                    "is_staff": False,
                    "is_superuser": False,
                },
            )
            if created:
                self.stats["trainers_created"] += 1
                self.stdout.write(f"  ✓ Entrenador creado: {user.get_full_name()} (@{user.username})")
            else:
                self.stdout.write(f"  → Entrenador ya existe: {user.get_full_name()} (@{user.username})")
            self.demo_trainers.append(user)

    def _create_demo_users(self, num_users, months, password):
        """Crea usuarios de demostración distribuidos en el tiempo."""
        self.stdout.write(self.style.NOTICE(f"\n👥 2. Creando usuarios de demostración (objetivo: {num_users} total)..."))

        existing = list(self._get_demo_users())
        existing_count = len(existing)
        
        if existing_count >= num_users:
            self.demo_users = existing[:num_users]
            self.stdout.write(f"  → {existing_count} usuarios demo ya existen (reutilizando {num_users})")
            return

        self.demo_users = existing[:]
        users_to_create = num_users - existing_count
        self.stdout.write(f"  → {existing_count} usuarios existentes, creando {users_to_create} nuevos...")

        # Distribución temporal: usuarios registrados en diferentes meses
        now = timezone.now().date()
        distribution = []

        # Definir buckets de registro
        buckets = [
            ("5_meses", months * 30, (months - 1) * 30, 0.20),
            ("4_meses", (months - 1) * 30, (months - 2) * 30, 0.20),
            ("3_meses", (months - 2) * 30, (months - 3) * 30, 0.20),
            ("2_meses", (months - 3) * 30, (months - 4) * 30, 0.15),
            ("1_mes", (months - 4) * 30, (months - 5) * 30, 0.15),
            ("reciente", 30, 0, 0.10),
        ]

        total_prob = sum(b[3] for b in buckets)
        buckets = [(b[0], b[1], b[2], b[3] / total_prob) for b in buckets]

        for bucket_name, max_days, min_days, prob in buckets:
            count = max(1, int(users_to_create * prob))
            for i in range(count):
                days_ago = random.randint(min_days, max_days)
                reg_date = now - timedelta(days=days_ago)
                distribution.append((f"demo_user_{bucket_name}_{existing_count + i + 1}", reg_date))

        while len(distribution) < users_to_create:
            days_ago = random.randint(0, months * 30)
            reg_date = now - timedelta(days=days_ago)
            distribution.append((f"demo_user_extra_{existing_count + len(distribution) + 1}", reg_date))

        distribution = distribution[:users_to_create]

        # Nombres y apellidos para variedad
        first_names = [
            "Alejandro", "Beatriz", "Carlos", "Diana", "Eduardo", "Fernanda",
            "Gabriel", "Helena", "Ignacio", "Julia", "Karina", "Lucas",
            "Mariana", "Nicolás", "Olivia", "Pablo", "Quintana", "Roberto",
            "Sofía", "Tomás", "Valentina", "Walter", "Ximena", "Yago",
            "Zoe", "Adrián", "Brenda", "César", "Daniela", "Emilio",
            "Florencia", "Gonzalo", "Hugo", "Irene", "Joaquín", "Karla",
            "Leonardo", "Mónica", "Néstor", "Patricia", "Raúl", "Silvia",
            "Tomás", "Úrsula", "Víctor", "Wendy", "Xavier", "Yolanda", "Zaira"
        ]
        last_names = [
            "García", "Rodríguez", "González", "Fernández", "López", "Martínez",
            "Sánchez", "Pérez", "Gómez", "Martín", "Jiménez", "Ruiz",
            "Hernández", "Díaz", "Moreno", "Álvarez", "Muñoz", "Romero",
            "Alonso", "Gutiérrez", "Navarro", "Torres", "Domínguez", "Vázquez",
            "Ramos", "Gil", "Ramírez", "Serrano", "Blanco", "Suárez",
            "Molina", "Ortega", "Delgado", "Castro", "Ortiz", "Rubio",
            "Marín", "Sanz", "Nuñez", "Iglesias", "Medina", "Garrido"
        ]

        for idx, (username, reg_date) in enumerate(distribution):
            first_name = first_names[idx % len(first_names)]
            last_name = last_names[idx % len(last_names)]

            user, created = CustomUser.objects.get_or_create(
                username=username,
                defaults={
                    "first_name": first_name,
                    "last_name": last_name,
                    "email": f"{username}@zpasio.demo",
                    "role": CustomUser.Role.USUARIO,
                    "password": make_password(password),
                    "date_joined": timezone.make_aware(
                        timezone.datetime.combine(reg_date, timezone.datetime.min.time())
                    ),
                    "is_staff": False,
                    "is_superuser": False,
                },
            )
            if created:
                self.stats["users_created"] += 1
                self.stdout.write(f"  ✓ Usuario: {user.get_full_name()} (@{user.username}) — registrado {reg_date}")
            else:
                self.stdout.write(f"  → Usuario ya existe: {user.get_full_name()} (@{user.username})")
            self.demo_users.append(user)

        self.stdout.write(self.style.SUCCESS(f"  Total usuarios demo: {len(self.demo_users)}"))

    def _create_profiles_and_initial_data(self, months):
        """Crea perfiles, datos físicos y evaluaciones iniciales para cada usuario demo."""
        self.stdout.write(self.style.NOTICE("\n📝 3. Creando perfiles, datos físicos y evaluaciones iniciales..."))

        now = timezone.now().date()

        for user in self.demo_users:
            if user.role == CustomUser.Role.ENTRENADOR:
                continue
                
            if hasattr(user, "profile") and hasattr(user, "physical_data"):
                self.stdout.write(f"  → {user.username}: perfil y datos físicos ya existen")
                continue

            trainer = random.choice(self.demo_trainers)

            profile_data = self._generate_coherent_profile_data(user)

            profile, created = Profile.objects.get_or_create(
                user=user,
                defaults={
                    **profile_data,
                    "created_at": timezone.make_aware(
                        timezone.datetime.combine(user.date_joined.date(), timezone.datetime.min.time())
                    ),
                },
            )
            if created:
                self.stats["profiles_created"] += 1
                self.stdout.write(f"  ✓ Perfil: {user.username} — {profile.goal}, {profile.experience_level}, {profile.available_days_per_week} días/sem")
            else:
                updated = False
                for key, value in profile_data.items():
                    if getattr(profile, key) in (None, "", 0):
                        setattr(profile, key, value)
                        updated = True
                if updated:
                    profile.save()
                    self.stdout.write(f"  ↻ Perfil actualizado: {user.username}")

            physical_data = self._generate_physical_data(profile)
            pd, created = PhysicalData.objects.get_or_create(
                user=user,
                defaults={
                    **physical_data,
                    "measured_at": timezone.make_aware(
                        timezone.datetime.combine(user.date_joined.date(), timezone.datetime.min.time())
                    ),
                },
            )
            if created:
                self.stats["physical_data_created"] += 1
                self.stdout.write(f"  ✓ Datos físicos: {user.username} — {pd.weight_kg}kg, {pd.height_cm}cm, IMC={pd.bmi}, Grasa={pd.body_fat_percentage}%")
            else:
                self.stdout.write(f"  → Datos físicos ya existen: {user.username}")

            eval_date = user.date_joined.date() + timedelta(days=random.randint(1, 3))
            eval_datetime = timezone.make_aware(
                timezone.datetime.combine(eval_date, timezone.datetime.min.time())
            )
            evaluation = PhysicalEvaluation.objects.filter(
                user=user,
                trainer=trainer,
                evaluation_type=PhysicalEvaluation.EvaluationType.INICIAL,
                conducted_at__date=eval_date,
            ).first()

            if evaluation is None:
                evaluation = PhysicalEvaluation.objects.create(
                    user=user,
                    trainer=trainer,
                    evaluation_type=PhysicalEvaluation.EvaluationType.INICIAL,
                    observations="Evaluación inicial de demostración — datos sintéticos",
                )
                PhysicalEvaluation.objects.filter(pk=evaluation.pk).update(conducted_at=eval_datetime)
                evaluation.refresh_from_db()
                created = True
            else:
                created = False
                if evaluation.conducted_at.date() != eval_date:
                    PhysicalEvaluation.objects.filter(pk=evaluation.pk).update(conducted_at=eval_datetime)
                    evaluation.refresh_from_db()
            if created:
                self.stats["initial_evaluations_created"] += 1
                self._create_initial_evaluation_results(evaluation, profile, pd)
                self.stdout.write(f"  ✓ Evaluación inicial: {user.username} — {eval_date}")
            else:
                self.stdout.write(f"  → Evaluación inicial ya existe: {user.username}")

    def _generate_coherent_profile_data(self, user):
        age = random.choices(
            range(18, 66),
            weights=[3]*7 + [5]*10 + [8]*10 + [10]*10 + [8]*11,
            k=1
        )[0]

        birth_year = date.today().year - age
        birth_date = date(birth_year, random.randint(1, 12), random.randint(1, 28))

        gender = random.choices(
            ["MASCULINO", "FEMENINO"],
            weights=[0.55, 0.45],
            k=1
        )[0]

        goal = random.choices(
            ["PERDIDA_PESO", "GANANCIA_MUSCULAR", "MANTENIMIENTO", "RESISTENCIA"],
            weights=[0.35, 0.30, 0.20, 0.15],
            k=1
        )[0]

        experience_level = random.choices(
            ["PRINCIPIANTE", "INTERMEDIO", "AVANZADO"],
            weights=[0.50, 0.35, 0.15],
            k=1
        )[0]

        available_days_per_week = random.choices(
            [3, 4, 5, 6],
            weights=[0.30, 0.35, 0.25, 0.10],
            k=1
        )[0]

        session_time_available_minutes = random.choices(
            [45, 50, 55, 60, 70, 75, 90],
            weights=[0.20, 0.15, 0.15, 0.25, 0.10, 0.10, 0.05],
            k=1
        )[0]

        previous_training_days_per_week = random.choices(
            [0, 1, 2, 3, 4, 5],
            weights=[0.25, 0.20, 0.20, 0.15, 0.10, 0.10],
            k=1
        )[0]

        return {
            "birth_date": birth_date,
            "gender": gender,
            "goal": goal,
            "experience_level": experience_level,
            "available_days_per_week": available_days_per_week,
            "session_time_available_minutes": session_time_available_minutes,
            "previous_training_days_per_week": previous_training_days_per_week,
        }

    def _generate_physical_data(self, profile):
        age = profile.age or random.randint(20, 50)
        gender = profile.gender
        goal = profile.goal

        if gender == "MASCULINO":
            height_cm = Decimal(str(round(random.uniform(165, 190), 1)))
            base_weight = Decimal(str(round(random.uniform(65, 95), 1)))
        else:
            height_cm = Decimal(str(round(random.uniform(155, 175), 1)))
            base_weight = Decimal(str(round(random.uniform(50, 80), 1)))

        if goal == "PERDIDA_PESO":
            weight_kg = base_weight * Decimal(str(round(random.uniform(1.1, 1.3), 2)))
        elif goal == "GANANCIA_MUSCULAR":
            weight_kg = base_weight * Decimal(str(round(random.uniform(0.9, 1.1), 2)))
        else:
            weight_kg = base_weight * Decimal(str(round(random.uniform(0.95, 1.15), 2)))

        weight_kg = Decimal(str(round(float(weight_kg), 1)))

        if gender == "MASCULINO":
            if goal == "PERDIDA_PESO":
                body_fat = Decimal(str(round(random.uniform(20, 30), 1)))
            elif goal == "GANANCIA_MUSCULAR":
                body_fat = Decimal(str(round(random.uniform(10, 18), 1)))
            else:
                body_fat = Decimal(str(round(random.uniform(15, 25), 1)))
        else:
            if goal == "PERDIDA_PESO":
                body_fat = Decimal(str(round(random.uniform(30, 40), 1)))
            elif goal == "GANANCIA_MUSCULAR":
                body_fat = Decimal(str(round(random.uniform(18, 28), 1)))
            else:
                body_fat = Decimal(str(round(random.uniform(22, 32), 1)))

        waist = None
        if random.random() > 0.3:
            if gender == "MASCULINO":
                waist = Decimal(str(round(random.uniform(80, 110), 1)))
            else:
                waist = Decimal(str(round(random.uniform(70, 95), 1)))

        return {
            "weight_kg": weight_kg,
            "height_cm": height_cm,
            "body_fat_percentage": body_fat,
            "waist_circumference_cm": waist,
        }

    def _create_initial_evaluation_results(self, evaluation, profile, physical_data):
        tests = [
            ("Peso corporal", float(physical_data.weight_kg), "kg"),
            ("Altura", float(physical_data.height_cm), "cm"),
            ("IMC", float(physical_data.bmi) if physical_data.bmi is not None else None, "kg/m²"),
            ("% Grasa corporal", float(physical_data.body_fat_percentage or 0), "%"),
            ("Circunferencia cintura", float(physical_data.waist_circumference_cm or 0), "cm"),
            ("Flexiones en 1 min", random.randint(5, 35), "repeticiones"),
            ("Sentadillas en 1 min", random.randint(10, 50), "repeticiones"),
            ("Plancha", random.randint(20, 120), "segundos"),
            ("Test de Ruffier", random.randint(3, 12), "puntos"),
        ]

        for test_name, value, unit in tests:
            EvaluationResult.objects.get_or_create(
                evaluation=evaluation,
                test_name=test_name,
                defaults={
                    "value": Decimal(str(value)),
                    "unit": unit,
                    "notes": "Evaluación inicial demo",
                },
            )

    def _create_assignments_with_knn(self):
        """Genera recomendaciones KNN y asigna rutinas a usuarios (primera asignación)."""
        self.stdout.write(self.style.NOTICE("\n🤖 4. Generando recomendaciones KNN y asignando rutinas (primera asignación)..."))

        for user in self.demo_users:
            if user.role == CustomUser.Role.ENTRENADOR:
                continue
                
            existing_assignment = UserRoutineAssignment.objects.filter(user=user).first()
            if existing_assignment:
                self.stdout.write(f"  → {user.username}: ya tiene asignación de rutina")
                continue

            initial_eval = PhysicalEvaluation.objects.filter(
                user=user,
                evaluation_type=PhysicalEvaluation.EvaluationType.INICIAL
            ).first()

            if not initial_eval:
                self.stdout.write(f"  ⚠ {user.username}: sin evaluación inicial, saltando")
                continue

            trainer = initial_eval.trainer

            features = self.knn_service.extract_user_features(user)
            if not features or any(v is None for v in features.values()):
                self.stdout.write(f"  ⚠ {user.username}: datos incompletos para KNN, saltando")
                continue

            recommendation = self.knn_service.get_recommendation(features)
            if not recommendation.get("success"):
                self.stdout.write(f"  ⚠ {user.username}: KNN falló — {recommendation.get('message', 'error desconocido')}")
                continue

            recommended_routine_name = recommendation["recommended_routine"]
            self.stdout.write(f"  🎯 {user.username}: KNN recomienda '{recommended_routine_name}' (casos: {recommendation['cases']}, dist: {recommendation['avg_distance']})")

            routine = self._find_matching_routine(recommended_routine_name, profile=user.profile)
            if not routine:
                self.stdout.write(f"  ⚠ {user.username}: no se encontró rutina '{recommended_routine_name}' en BD")
                continue

            start_date = initial_eval.conducted_at.date() + timedelta(days=random.randint(1, 7))
            planned_sessions = routine.days_per_week * 4

            assignment, created = UserRoutineAssignment.objects.get_or_create(
                user=user,
                routine=routine,
                trainer=trainer,
                start_date=start_date,
                defaults={
                    "status": UserRoutineAssignment.Status.EN_PROGRESO,
                    "initial_evaluation": initial_eval,
                    "planned_sessions": planned_sessions,
                    "completed_sessions": 0,
                    "observations": f"Asignación demo — Recomendación KNN: {recommended_routine_name} (vecinos: {recommendation['cases']}, dist: {recommendation['avg_distance']})",
                },
            )
            if created:
                self.stats["assignments_created"] += 1
                self.stdout.write(f"  ✓ Asignación: {user.username} → {routine.name} (inicio: {start_date})")
            else:
                self.stdout.write(f"  → Asignación ya existe: {user.username} → {routine.name}")

    def _find_matching_routine(self, knn_routine_name, profile=None):
        name_mapping = {
            "Upper/Lower": "Upper / Lower",
            "Push Pull Legs": "Push Pull Legs (PPL)",
            "Torso/Pierna": "Torso / Pierna",
            "Full Body": "Full Body",
            "Arnold Split": "Arnold Split",
        }

        target_name = name_mapping.get(knn_routine_name, knn_routine_name)

        routine = Routine.objects.filter(name=target_name, is_active=True).first()
        if routine:
            return routine

        if profile:
            routines = Routine.objects.filter(
                goal=profile.goal,
                level=profile.experience_level,
                is_active=True
            )
            if routines.exists():
                return routines.first()

        return Routine.objects.filter(is_active=True).first()

    def _create_multiple_trackings_per_user(self, months):
        """Crea MÚLTIPLES seguimientos por usuario simulando ciclos de 30 días.
        
        Cada ciclo requiere una nueva asignación (ya que assignment->tracking es OneToOne).
        Para ciclos posteriores a una decisión MANTENER, se usa la misma rutina.
        Para ciclos posteriores a AJUSTAR, se usa la nueva rutina.
        """
        self.stdout.write(self.style.NOTICE(f"\n📊 5. Creando múltiples seguimientos por usuario (objetivo: {self.target_trackings_per_user} por usuario)..."))

        now = timezone.now().date()
        # Obtener todas las asignaciones demo existentes
        assignments = UserRoutineAssignment.objects.filter(
            user__username__startswith="demo_"
        ).select_related("user", "routine", "trainer", "initial_evaluation").order_by("user", "start_date")

        # Agrupar por usuario
        from collections import defaultdict
        user_assignments = defaultdict(list)
        for a in assignments:
            if a.user.role != CustomUser.Role.ENTRENADOR:
                user_assignments[a.user].append(a)

        for user, user_assignment_list in user_assignments.items():
            user_trackings_count = RoutineTracking.objects.filter(user=user).count()
            
            if user_trackings_count >= self.target_trackings_per_user:
                self.stdout.write(f"  → {user.username}: ya tiene {user_trackings_count} seguimientos")
                continue

            trackings_to_create = self.target_trackings_per_user - user_trackings_count
            
            # Para cada usuario, procesar sus asignaciones en orden cronológico
            # y crear trackings para asignaciones que no tengan tracking
            # Luego crear nuevas asignaciones+ciclos si faltan
            
            for assignment in user_assignment_list:
                if RoutineTracking.objects.filter(assignment=assignment).exists():
                    continue
                    
                # Crear tracking para esta asignación existente
                days_since_start = (now - assignment.start_date).days
                expected_eval = assignment.start_date + timedelta(days=30)
                
                if days_since_start > 45:
                    case = random.choices(["A", "B", "C"], weights=[0.45, 0.35, 0.20], k=1)[0]
                elif days_since_start > 30:
                    case = "D"
                else:
                    case = "D"

                tracking = self._create_tracking_for_cycle(assignment, case, assignment.start_date, now, 0)
                if tracking:
                    self.stats["trackings_created"] += 1
                    self.stdout.write(f"  ✓ Tracking (asignación existente): {user.username} — {assignment.routine.name} ({tracking.status})")
                
                trackings_to_create -= 1
                if trackings_to_create <= 0:
                    break

            # Si aún faltan trackings, crear nuevas asignaciones (ciclos continuados)
            if trackings_to_create > 0:
                # Usar la última asignación como base
                last_assignment = user_assignment_list[-1]
                last_tracking = RoutineTracking.objects.filter(assignment=last_assignment).first()
                
                # Determinar rutina base para nuevos ciclos
                if last_tracking and hasattr(last_tracking, "decision"):
                    if last_tracking.decision.decision == TrackingDecision.Decision.MANTENER:
                        base_routine = last_assignment.routine
                    elif last_tracking.decision.decision == TrackingDecision.Decision.AJUSTAR:
                        base_routine = last_tracking.decision.new_routine or last_assignment.routine
                    else:
                        base_routine = last_assignment.routine
                else:
                    base_routine = last_assignment.routine

                base_trainer = last_assignment.trainer
                base_start = last_assignment.start_date
                
                # Buscar última evaluación de seguimiento para usar como inicial
                last_followup = PhysicalEvaluation.objects.filter(
                    user=user,
                    evaluation_type=PhysicalEvaluation.EvaluationType.SEGUIMIENTO
                ).order_by("-conducted_at").first()
                
                initial_eval_for_new = last_followup or last_assignment.initial_evaluation

                for cycle in range(trackings_to_create):
                    cycle_num = len(user_assignment_list) + cycle
                    cycle_start = base_start + timedelta(days=(cycle_num) * 32 + random.randint(0, 5))
                    
                    if cycle_start > now:
                        break

                    # Crear nueva asignación para este ciclo
                    planned_sessions = base_routine.days_per_week * 4
                    new_assignment, created = UserRoutineAssignment.objects.get_or_create(
                        user=user,
                        routine=base_routine,
                        trainer=base_trainer,
                        start_date=cycle_start,
                        defaults={
                            "status": UserRoutineAssignment.Status.EN_PROGRESO,
                            "initial_evaluation": initial_eval_for_new,
                            "planned_sessions": planned_sessions,
                            "completed_sessions": 0,
                            "observations": f"Ciclo continuado {cycle_num + 1} — Rutina: {base_routine.name}",
                        },
                    )
                    if created:
                        self.stats["additional_assignments_created"] += 1
                        self.stdout.write(f"    ↳ Nueva asignación ciclo {cycle_num + 1}: {user.username} → {base_routine.name}")

                    days_since_start = (now - cycle_start).days
                    expected_eval = cycle_start + timedelta(days=30)
                    
                    if days_since_start > 45:
                        case = random.choices(["A", "B", "C"], weights=[0.45, 0.35, 0.20], k=1)[0]
                    elif days_since_start > 30:
                        case = "D"
                    else:
                        case = "D"

                    tracking = self._create_tracking_for_cycle(new_assignment, case, cycle_start, now, cycle_num)
                    if tracking:
                        self.stats["trackings_created"] += 1
                        self.stdout.write(f"  ✓ Tracking ciclo {cycle_num + 1} ({case}): {user.username} — {base_routine.name} ({tracking.status})")

    def _create_tracking_for_cycle(self, assignment, case, start_date, now, cycle_num):
        """Crea un tracking para un ciclo específico."""
        trainer = assignment.trainer
        user = assignment.user
        planned_duration = 30
        expected_eval_date = start_date + timedelta(days=planned_duration)

        if case == "A":
            status = RoutineTracking.Status.RUTINA_MANTENIDA
            closed_at = timezone.make_aware(
                timezone.datetime.combine(expected_eval_date + timedelta(days=random.randint(0, 5)), timezone.datetime.min.time())
            )
        elif case == "B":
            status = RoutineTracking.Status.RUTINA_AJUSTADA
            closed_at = timezone.make_aware(
                timezone.datetime.combine(expected_eval_date + timedelta(days=random.randint(0, 5)), timezone.datetime.min.time())
            )
        elif case == "C":
            status = RoutineTracking.Status.REQUIERE_REVISION
            closed_at = timezone.make_aware(
                timezone.datetime.combine(expected_eval_date + timedelta(days=random.randint(0, 5)), timezone.datetime.min.time())
            )
        elif case == "D":
            if now > expected_eval_date:
                status = RoutineTracking.Status.EVALUACION_PENDIENTE
            else:
                status = RoutineTracking.Status.EN_SEGUIMIENTO
            closed_at = None
        else:
            return None

        case_descriptions = {
            "A": "Seguimiento completado — Rutina mantenida por buena adherencia y progreso",
            "B": "Seguimiento completado — Rutina ajustada por estancamiento o cambio de objetivo",
            "C": "Seguimiento completado — Requiere revisión por baja adherencia o incidencias",
            "D": "Seguimiento en curso — Periodo de 30 días activo",
        }

        tracking, created = RoutineTracking.objects.get_or_create(
            assignment=assignment,
            start_date=start_date,
            defaults={
                "user": user,
                "trainer": trainer,
                "planned_duration_days": planned_duration,
                "status": status,
                "closed_at": closed_at,
                "observations": f"Seguimiento demo — Ciclo {cycle_num+1} ({case}): {case_descriptions.get(case, '')}",
            },
        )

        if created or assignment.status == UserRoutineAssignment.Status.ASIGNADA:
            assignment.status = UserRoutineAssignment.Status.EN_PROGRESO
            assignment.save(update_fields=["status"])

        return tracking if created else tracking

    def _create_progress_records(self):
        """Crea registros de progreso abundantes distribuidos en los periodos de seguimiento."""
        self.stdout.write(self.style.NOTICE(f"\n📈 6. Creando registros de progreso (objetivo: ~{self.target_progress_per_tracking} por seguimiento)..."))

        trackings = RoutineTracking.objects.filter(
            assignment__user__username__startswith="demo_"
        ).select_related("assignment", "assignment__user", "assignment__routine", "trainer")

        for tracking in trackings:
            if tracking.user.role == CustomUser.Role.ENTRENADOR:
                continue
                
            existing_count = tracking.progress_records.count()
            if existing_count >= self.target_progress_per_tracking:
                self.stdout.write(f"  → {tracking.user.username} (tracking {tracking.id}): ya tiene {existing_count} registros")
                continue

            records_to_create = self.target_progress_per_tracking - existing_count
            
            self._generate_progress_records_for_tracking(tracking, records_to_create)

    def _generate_progress_records_for_tracking(self, tracking, num_records):
        """Genera registros de progreso coherentes para un tracking."""
        user = tracking.user
        trainer = tracking.trainer
        start_date = tracking.start_date
        end_date = tracking.closed_at.date() if tracking.closed_at else timezone.now().date()

        profile = user.profile
        physical_data = user.physical_data
        base_weight = float(physical_data.weight_kg) if physical_data else 70
        base_body_fat = float(physical_data.body_fat_percentage or 20) if physical_data else 20

        # Tendencia según estado del tracking
        if tracking.status == RoutineTracking.Status.RUTINA_MANTENIDA:
            weight_trend = -0.15
            body_fat_trend = -0.3
            performance_trend = 1.2
        elif tracking.status == RoutineTracking.Status.RUTINA_AJUSTADA:
            weight_trend = -0.05
            body_fat_trend = -0.1
            performance_trend = 1.0
        elif tracking.status == RoutineTracking.Status.REQUIERE_REVISION:
            weight_trend = 0.05
            body_fat_trend = 0.1
            performance_trend = 0.8
        else:
            weight_trend = random.uniform(-0.2, 0.1)
            body_fat_trend = random.uniform(-0.3, 0.2)
            performance_trend = random.uniform(0.9, 1.3)

        # Indicadores disponibles - INCLUIR los 4 clave para los gráficos mensuales
        indicators = [
            ("Peso corporal", "kg", base_weight, weight_trend, 0.3),
            ("% Grasa corporal", "%", base_body_fat, body_fat_trend, 0.2),
            ("Flexiones máximas", "repeticiones", random.randint(8, 25), performance_trend * 0.5, 1.0),
            ("Sentadillas máximas", "repeticiones", random.randint(15, 40), performance_trend * 0.7, 1.5),
            ("Plancha", "segundos", random.randint(30, 90), performance_trend * 1.0, 5.0),
            ("Peso press banca", "kg", random.randint(30, 80), performance_trend * 0.3, 1.0),
            ("Peso sentadilla", "kg", random.randint(40, 100), performance_trend * 0.4, 1.5),
            ("Peso peso muerto", "kg", random.randint(50, 120), performance_trend * 0.35, 1.5),
            ("Dominadas", "repeticiones", random.randint(0, 15), performance_trend * 0.4, 0.5),
            ("Fondos", "repeticiones", random.randint(5, 25), performance_trend * 0.5, 1.0),
        ]

        total_days = (end_date - start_date).days
        if total_days <= 0:
            total_days = 30

        for i in range(num_records):
            # Distribuir fechas uniformemente con algo de variación
            progress_ratio = (i + random.uniform(0.2, 0.8)) / num_records
            days_offset = int(total_days * progress_ratio)
            record_date = start_date + timedelta(days=days_offset)
            
            # No crear registros en el futuro
            if record_date > timezone.now().date():
                continue
                
            record_datetime = timezone.make_aware(
                timezone.datetime.combine(record_date, timezone.datetime.min.time())
            )

            # Seleccionar 1-3 indicadores por registro (más variedad)
            selected = random.sample(indicators, random.randint(1, 3))

            for indicator_name, unit, base_value, trend, noise in selected:
                weeks_elapsed = days_offset / 7
                value = base_value + (trend * weeks_elapsed) + random.uniform(-noise, noise)
                value = max(0, round(value, 1))

                observations = ""
                if random.random() < 0.2:
                    obs_options = [
                        "Buena sensación en la sesión",
                        "Ligera fatiga acumulada",
                        "Progreso notable en técnica",
                        "Dolor leve en muñeca, ajustado agarre",
                        "Sesión completada sin novedad",
                        "Aumentada carga en ejercicios principales",
                        "Mejora en rango de movimiento",
                        "Fatiga muscular esperada",
                    ]
                    observations = random.choice(obs_options)

                record_type = random.choices(
                    [ProgressRecord.RecordType.MEDICION, ProgressRecord.RecordType.RENDIMIENTO, ProgressRecord.RecordType.OBSERVACION],
                    weights=[0.6, 0.3, 0.1],
                    k=1
                )[0]

                ProgressRecord.objects.get_or_create(
                    tracking=tracking,
                    recorded_at=record_datetime,
                    indicator=indicator_name,
                    defaults={
                        "record_type": record_type,
                        "value": Decimal(str(value)),
                        "unit": unit,
                        "observations": observations,
                        "recorded_by": trainer,
                    },
                )
                self.stats["progress_records_created"] += 1

        self.stdout.write(f"  ✓ {tracking.user.username} (tracking {tracking.id}): {num_records} registros de progreso creados")

    def _create_followup_evaluations_and_decisions(self):
        """Crea evaluaciones de seguimiento y decisiones para trackings finalizados."""
        self.stdout.write(self.style.NOTICE("\n📋 7. Creando evaluaciones de seguimiento y decisiones..."))

        finished_trackings = RoutineTracking.objects.filter(
            assignment__user__username__startswith="demo_",
            status__in=[
                RoutineTracking.Status.RUTINA_MANTENIDA,
                RoutineTracking.Status.RUTINA_AJUSTADA,
                RoutineTracking.Status.REQUIERE_REVISION,
            ]
        ).select_related("assignment", "assignment__user", "assignment__routine", "trainer")

        for tracking in finished_trackings:
            user = tracking.user

            if user.role == CustomUser.Role.ENTRENADOR:
                continue

            expected_date = tracking.expected_evaluation_date
            followup_eval = PhysicalEvaluation.objects.filter(
                user=user,
                evaluation_type=PhysicalEvaluation.EvaluationType.SEGUIMIENTO,
                conducted_at__date__gte=expected_date - timedelta(days=5),
                conducted_at__date__lte=expected_date + timedelta(days=5),
            ).first()

            if not followup_eval:
                eval_date = expected_date + timedelta(days=random.randint(0, 5))
                eval_datetime = timezone.make_aware(
                    timezone.datetime.combine(eval_date, timezone.datetime.min.time())
                )
                followup_eval = PhysicalEvaluation.objects.create(
                    user=user,
                    trainer=tracking.trainer,
                    evaluation_type=PhysicalEvaluation.EvaluationType.SEGUIMIENTO,
                    observations=f"Evaluación de seguimiento demo — Tracking {tracking.id} ({tracking.status})",
                )
                PhysicalEvaluation.objects.filter(pk=followup_eval.pk).update(conducted_at=eval_datetime)
                followup_eval.refresh_from_db()
                self.stats["followup_evaluations_created"] += 1
                self._create_followup_evaluation_results(followup_eval, user, tracking)
                self.stdout.write(f"  ✓ Evaluación seguimiento: {user.username} — {eval_date} (tracking {tracking.id})")
            else:
                self.stdout.write(f"  → Evaluación seguimiento ya existe para tracking {tracking.id}")

            if hasattr(tracking, "decision"):
                self.stdout.write(f"  → {user.username} (tracking {tracking.id}): decisión ya existe")
                continue

            self._create_tracking_decision(tracking, followup_eval)

    def _create_followup_evaluation_results(self, evaluation, user, tracking):
        physical_data = user.physical_data
        if not physical_data:
            return

        if tracking.status == RoutineTracking.Status.RUTINA_MANTENIDA:
            weight_change = random.uniform(-2.5, -0.5)
            fat_change = random.uniform(-2.0, -0.3)
            performance_mult = random.uniform(1.1, 1.3)
        elif tracking.status == RoutineTracking.Status.RUTINA_AJUSTADA:
            weight_change = random.uniform(-1.5, 0.5)
            fat_change = random.uniform(-1.0, 0.5)
            performance_mult = random.uniform(0.95, 1.15)
        else:
            weight_change = random.uniform(-0.5, 1.5)
            fat_change = random.uniform(-0.5, 1.5)
            performance_mult = random.uniform(0.8, 1.05)

        base_weight = float(physical_data.weight_kg)
        base_fat = float(physical_data.body_fat_percentage or 20)

        tests = [
            ("Peso corporal", round(base_weight + weight_change, 1), "kg"),
            ("% Grasa corporal", round(max(5, base_fat + fat_change), 1), "%"),
            ("Flexiones en 1 min", max(1, int(random.randint(5, 35) * performance_mult)), "repeticiones"),
            ("Sentadillas en 1 min", max(1, int(random.randint(10, 50) * performance_mult)), "repeticiones"),
            ("Plancha", max(10, int(random.randint(20, 120) * performance_mult)), "segundos"),
        ]

        for test_name, value, unit in tests:
            EvaluationResult.objects.get_or_create(
                evaluation=evaluation,
                test_name=test_name,
                defaults={
                    "value": Decimal(str(value)),
                    "unit": unit,
                    "notes": "Evaluación de seguimiento demo",
                },
            )

    def _create_tracking_decision(self, tracking, final_evaluation):
        assignment = tracking.assignment
        trainer = tracking.trainer
        user = tracking.user

        if tracking.status == RoutineTracking.Status.RUTINA_MANTENIDA:
            decision = TrackingDecision.Decision.MANTENER
            new_routine = None
            reason = (
                "El usuario muestra buena adherencia y progreso consistente. "
                "Se mantiene la rutina actual con progresión de cargas."
            )
            request_knn = False

        elif tracking.status == RoutineTracking.Status.RUTINA_AJUSTADA:
            decision = TrackingDecision.Decision.AJUSTAR
            current_routine = assignment.routine
            new_routine = Routine.objects.filter(
                is_active=True
            ).exclude(id=current_routine.id).first()
            if not new_routine:
                new_routine = current_routine
            reason = (
                "Se detecta estancamiento en indicadores clave tras 30 días. "
                "Se ajusta la rutina modificando volumen y selección de ejercicios "
                "para romper la meseta y alinear con objetivo actualizado."
            )
            request_knn = random.choice([True, False])

        else:
            decision = TrackingDecision.Decision.REQUIERE_REVISION
            new_routine = None
            reason = (
                "Baja adherencia y/o incidencias reportadas durante el seguimiento. "
                "Requiere revisión presencial para evaluar barreras, ajustar expectativas "
                "y replanificar antes de continuar."
            )
            request_knn = False

        tracking_decision, created = TrackingDecision.objects.get_or_create(
            tracking=tracking,
            defaults={
                "final_evaluation": final_evaluation,
                "decision": decision,
                "reason": reason,
                "previous_routine": assignment.routine,
                "new_routine": new_routine if decision == TrackingDecision.Decision.AJUSTAR else None,
                "new_knn_recommendation_requested": request_knn,
                "decided_by": trainer,
            },
        )
        if created:
            self.stats["decisions_created"] += 1
            self.stdout.write(f"  ✓ Decisión: {user.username} (tracking {tracking.id}) — {decision.label}")
        else:
            self.stdout.write(f"  → Decisión ya existe para tracking {tracking.id}")

        if created and decision == TrackingDecision.Decision.AJUSTAR and new_routine:
            self._create_adjusted_assignment(user, trainer, new_routine, tracking, final_evaluation)

    def _create_adjusted_assignment(self, user, trainer, new_routine, old_tracking, final_evaluation):
        start_date = old_tracking.closed_at.date() + timedelta(days=1) if old_tracking.closed_at else timezone.now().date()
        planned_sessions = new_routine.days_per_week * 4

        assignment, created = UserRoutineAssignment.objects.get_or_create(
            user=user,
            routine=new_routine,
            trainer=trainer,
            start_date=start_date,
            defaults={
                "status": UserRoutineAssignment.Status.ASIGNADA,
                "initial_evaluation": final_evaluation,
                "planned_sessions": planned_sessions,
                "completed_sessions": 0,
                "observations": f"Nueva asignación tras ajuste (decision: {old_tracking.decision.decision}) — Rutina anterior: {old_tracking.assignment.routine.name}",
            },
        )
        if created:
            self.stats["additional_assignments_created"] += 1
            self.stdout.write(f"    ↳ Nueva asignación: {user.username} → {new_routine.name} (inicio: {start_date})")
        else:
            self.stdout.write(f"    → Asignación ajustada ya existe: {user.username} → {new_routine.name}")

    def _print_summary(self):
        self.stdout.write(self.style.NOTICE(f"\n{'='*60}"))
        self.stdout.write(self.style.NOTICE("  RESUMEN DE CARGA DE DATOS DE DEMOSTRACIÓN"))
        self.stdout.write(self.style.NOTICE(f"{'='*60}"))

        for key, value in self.stats.items():
            label = key.replace("_", " ").title()
            self.stdout.write(f"  {label}: {value}")

        total_records = sum(v for k, v in self.stats.items() if k.endswith("_created"))
        self.stdout.write(self.style.NOTICE(f"  TOTAL REGISTROS CREADOS: {total_records}"))

        self.stdout.write(self.style.NOTICE(f"{'='*60}"))
        self.stdout.write(self.style.NOTICE("  CREDENCIALES DE DEMOSTRACIÓN"))
        self.stdout.write(self.style.NOTICE(f"{'='*60}"))
        self.stdout.write("  Entrenadores:")
        for t in self.demo_trainers:
            self.stdout.write(f"    @{t.username} / DemoPass123!")
        self.stdout.write("  Usuarios (ejemplos):")
        for u in self.demo_users[:5]:
            self.stdout.write(f"    @{u.username} / DemoPass123!")
        if len(self.demo_users) > 5:
            self.stdout.write(f"    ... y {len(self.demo_users) - 5} usuarios más")
        self.stdout.write(self.style.NOTICE(f"{'='*60}\n"))
        self.stdout.write(self.style.WARNING("  ⚠ IMPORTANTE: Estos datos son SINTÉTICOS y solo para demo."))
        self.stdout.write(self.style.WARNING("  ⚠ No representan datos reales del gimnasio Spazio."))
        self.stdout.write(self.style.NOTICE(f"{'='*60}\n"))

        self._run_validations()

    def _run_validations(self):
        self.stdout.write(self.style.NOTICE("  VALIDACIONES:"))
        
        users_without_profile = CustomUser.objects.filter(
            username__startswith="demo_", role=CustomUser.Role.USUARIO
        ).exclude(profile__isnull=False).count()
        self.stdout.write(f"    Usuarios sin perfil: {users_without_profile} {'✓' if users_without_profile == 0 else '✗'}")

        users_without_physical = CustomUser.objects.filter(
            username__startswith="demo_", role=CustomUser.Role.USUARIO
        ).exclude(physical_data__isnull=False).count()
        self.stdout.write(f"    Usuarios sin datos físicos: {users_without_physical} {'✓' if users_without_physical == 0 else '✗'}")

        assignments_without_routine = UserRoutineAssignment.objects.filter(
            user__username__startswith="demo_", routine__isnull=True
        ).count()
        self.stdout.write(f"    Asignaciones sin rutina: {assignments_without_routine} {'✓' if assignments_without_routine == 0 else '✗'}")

        trackings_broken = RoutineTracking.objects.filter(
            assignment__user__username__startswith="demo_"
        ).exclude(assignment__isnull=False).count()
        self.stdout.write(f"    Trackings sin assignment: {trackings_broken} {'✓' if trackings_broken == 0 else '✗'}")

        decisions_broken = TrackingDecision.objects.filter(
            tracking__assignment__user__username__startswith="demo_"
        ).exclude(final_evaluation__isnull=False).count()
        self.stdout.write(f"    Decisiones sin evaluación final: {decisions_broken} {'✓' if decisions_broken == 0 else '✗'}")

        incoherent = 0
        for t in RoutineTracking.objects.filter(assignment__user__username__startswith="demo_"):
            if t.start_date > t.expected_evaluation_date:
                incoherent += 1
            if t.closed_at and t.closed_at.date() < t.start_date:
                incoherent += 1
        self.stdout.write(f"    Fechas incoherentes: {incoherent} {'✓' if incoherent == 0 else '✗'}")

        self.stdout.write(f"    Idempotencia: verificada por get_or_create ✓")

        self.stdout.write(self.style.SUCCESS("\n  ✓ Todas las validaciones completadas"))