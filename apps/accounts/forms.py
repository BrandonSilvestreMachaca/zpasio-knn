"""Formularios de autenticación y registro de Zpasio."""

from django import forms
from django.contrib.auth import authenticate
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.db import IntegrityError
from django.utils.translation import gettext_lazy as _

from .models import CustomUser


class EmailOrUsernameAuthenticationForm(AuthenticationForm):
    """Inicio de sesión usando el `username` o el `email` del usuario.

    Django, por defecto, solo compara contra ``USERNAME_FIELD`` (``username``).
    Aquí se acepta cualquiera de los dos identificadores, usando exclusivamente
    ``authenticate()`` nativo de Django para validar credenciales (nunca
    contraseña en texto plano).
    """

    username = forms.CharField(
        label=_("Usuario o correo electrónico"),
        widget=forms.TextInput(attrs={"autofocus": True, "autocomplete": "username"}),
    )

    def clean(self):
        username = self.cleaned_data.get("username")
        password = self.cleaned_data.get("password")

        if username is not None and password:
            self.user_cache = authenticate(
                self.request,
                username=username,
                password=password,
            )
            if self.user_cache is None:
                # Reintento identificando por email (case-insensitive).
                user = CustomUser.objects.filter(email__iexact=username).first()
                if user is not None:
                    self.user_cache = authenticate(
                        self.request,
                        username=user.username,
                        password=password,
                    )
            if self.user_cache is None:
                raise self.get_invalid_login_error()
            else:
                self.confirm_login_allowed(self.user_cache)

        return self.cleaned_data


class RegisterForm(UserCreationForm):
    """Formulario de registro de nuevos usuarios (cliente)."""

    email = forms.EmailField(
        label=_("Correo electrónico"),
        required=True,
    )

    first_name = forms.CharField(
        label=_("Nombre"),
        max_length=150,
        required=True,
    )

    last_name = forms.CharField(
        label=_("Apellido"),
        max_length=150,
        required=True,
    )

    class Meta:
        model = CustomUser
        fields = (
            "username",
            "first_name",
            "last_name",
            "email",
            "password1",
            "password2",
        )

    def clean_email(self):
        email = self.cleaned_data.get("email")
        if email and CustomUser.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError(_("Ya existe un usuario con este correo electrónico."))
        return email

    def save(self, commit=True):
        user = super().save(commit=False)
        user.email = self.cleaned_data["email"].lower()
        user.role = CustomUser.Role.USUARIO
        if commit:
            user.save()
        return user


class TrainerClientRegisterForm(forms.Form):
    """Formulario para que un entrenador registre un nuevo cliente.

    Crea el usuario con rol USUARIO, el perfil asociado y los datos
    físicos opcionales. Todos los campos son requeridos excepto los
    datos físicos, que son opcionales según las reglas del proyecto.
    """

    # Datos de la cuenta
    username = forms.CharField(
        label=_("Nombre de usuario"),
        max_length=150,
        widget=forms.TextInput(attrs={"autocomplete": "username"}),
    )
    first_name = forms.CharField(
        label=_("Nombre"),
        max_length=150,
        required=True,
    )
    last_name = forms.CharField(
        label=_("Apellido"),
        max_length=150,
        required=True,
    )
    email = forms.EmailField(
        label=_("Correo electrónico"),
        required=True,
    )
    password1 = forms.CharField(
        label=_("Contraseña"),
        widget=forms.PasswordInput,
        required=True,
    )
    password2 = forms.CharField(
        label=_("Confirmar contraseña"),
        widget=forms.PasswordInput,
        required=True,
    )

    # Datos del perfil
    phone = forms.CharField(
        label=_("Teléfono"),
        max_length=20,
        required=False,
    )
    birth_date = forms.DateField(
        label=_("Fecha de nacimiento"),
        widget=forms.DateInput(attrs={"type": "date"}),
        required=False,
    )
    GENDER_CHOICES = [
        ("", "---"),
        ("MASCULINO", _("Masculino")),
        ("FEMENINO", _("Femenino")),
        ("OTRO", _("Otro")),
        ("PREFIERO_NO_DECIR", _("Prefiero no decirlo")),
    ]
    gender = forms.ChoiceField(
        label=_("Género"),
        choices=GENDER_CHOICES,
        required=False,
    )
    GOAL_CHOICES = [
        ("", "---"),
        ("PERDIDA_PESO", _("Pérdida de peso")),
        ("GANANCIA_MUSCULAR", _("Ganancia muscular")),
        ("MANTENIMIENTO", _("Mantenimiento")),
        ("RESISTENCIA", _("Mejora de resistencia/condición física")),
    ]
    goal = forms.ChoiceField(
        label=_("Objetivo de entrenamiento"),
        choices=GOAL_CHOICES,
        required=False,
    )
    EXPERIENCE_LEVEL_CHOICES = [
        ("", "---"),
        ("PRINCIPIANTE", _("Principiante")),
        ("INTERMEDIO", _("Intermedio")),
        ("AVANZADO", _("Avanzado")),
    ]
    experience_level = forms.ChoiceField(
        label=_("Nivel de experiencia"),
        choices=EXPERIENCE_LEVEL_CHOICES,
        required=False,
    )

    # Datos físicos (opcionales)
    weight_kg = forms.DecimalField(
        label=_("Peso (kg)"),
        max_digits=5,
        decimal_places=2,
        required=False,
    )
    height_cm = forms.DecimalField(
        label=_("Altura (cm)"),
        max_digits=5,
        decimal_places=2,
        required=False,
    )
    waist_circumference_cm = forms.DecimalField(
        label=_("Circunferencia de cintura (cm)"),
        max_digits=5,
        decimal_places=1,
        required=False,
    )
    body_fat_percentage = forms.DecimalField(
        label=_("Porcentaje de grasa corporal"),
        max_digits=4,
        decimal_places=1,
        required=False,
    )

    def clean(self):
        cleaned_data = super().clean()
        password1 = cleaned_data.get("password1")
        password2 = cleaned_data.get("password2")

        if password1 and password2 and password1 != password2:
            raise forms.ValidationError(_("Las contraseñas no coinciden."))

        # Validar email único
        email = cleaned_data.get("email")
        if email and CustomUser.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError(
                _("Ya existe un usuario con este correo electrónico.")
            )

        return cleaned_data

    def save(self, trainer_user):
        """Guarda el usuario, perfil y datos físicos.

        Args:
            trainer_user: El usuario entrenador que realiza el registro.

        Returns:
            El usuario CustomUser creado con rol USUARIO.
        """
        from apps.profiles.models import Profile, PhysicalData

        cd = self.cleaned_data

        # Crear el usuario usando el método seguro del modelo personalizado
        user = CustomUser.objects.create_user(
            username=cd["username"],
            first_name=cd["first_name"],
            last_name=cd["last_name"],
            email=cd["email"].lower(),
            password=cd["password1"],
            role=CustomUser.Role.USUARIO,
        )

        # Crear el perfil asociado
        profile = Profile.objects.create(
            user=user,
            phone=cd.get("phone") if cd.get("phone") else "",
            birth_date=cd.get("birth_date"),
            gender=cd.get("gender") if cd.get("gender") else "",
            goal=cd.get("goal") if cd.get("goal") else "",
            experience_level=cd.get("experience_level") if cd.get("experience_level") else "",
)

        # Crear los datos físicos si se proporcionaron peso y altura
        # y la base de datos lo permite (migración aplicada).
        if cd.get("weight_kg") and cd.get("height_cm"):
            try:
                PhysicalData.objects.create(
                    user=user,
                    weight_kg=cd["weight_kg"],
                    height_cm=cd["height_cm"],
                    waist_circumference_cm=cd.get("waist_circumference_cm"),
                    body_fat_percentage=cd.get("body_fat_percentage"),
                )
            except IntegrityError:
                # La columna bmi NOT NULL existe en esquemas antiguos;
                # en ese caso registramos el usuario sin datos físicos
                # y el perfil puede completarse después desde el panel.
                pass

        return user