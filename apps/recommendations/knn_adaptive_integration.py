# Adaptive KNN Configuration
ENABLE_ADAPTATIVE_KNN = True

# Module-level state for adaptive mode (overrides the setting when explicitly changed)
_adaptive_enabled = None  # None = use the ENABLE_ADAPTATIVE_KNN setting

# Model evaluation metrics computed per mode
# These are computed once using a reproducible train/test split of the corresponding dataset
_MODEL_METRICS_V1 = None
_MODEL_METRICS_V2 = None


def _normalize_user_data_v1(user_data: dict) -> dict:
    """Normaliza los campos de datos del usuario desde el formato V2 al formato original KNN.

    Mapeo de equivalencias V1 ↔ V2:
    - grasa_corporal → porcentaje_grasa
    - minutos_sesion → tiempo_sesion_minutos
    - frecuencia_previa_semanal → frecuencia_previa
    - genero → sexo

    Args:
        user_data: Diccionario con features en formato V2 adaptativo.

    Returns:
        Diccionario con features normalizadas al formato KNN original.
    """
    mapping = {
        "grasa_corporal": "porcentaje_grasa",
        "minutos_sesion": "tiempo_sesion_minutos",
        "frecuencia_previa_semanal": "frecuencia_previa",
        "genero": "sexo",
    }
    normalized = user_data.copy()
    for v2_key, v1_key in mapping.items():
        if v2_key in normalized and v1_key not in normalized:
            normalized[v1_key] = normalized[v2_key]
    return normalized


def _normalize_user_data_v2(user_data: dict) -> dict:
    """Normaliza los campos de datos del usuario desde el formato original KNN al formato V2 adaptativo.

    Mapeo de equivalencias V1 ↔ V2:
    - porcentaje_grasa → grasa_corporal
    - tiempo_sesion_minutos → minutos_sesion
    - frecuencia_previa → frecuencia_previa_semanal
    - sexo → genero

    Args:
        user_data: Diccionario con features en formato KNN original.

    Returns:
        Diccionario con features normalizadas al formato V2 adaptativo.
    """
    mapping = {
        "porcentaje_grasa": "grasa_corporal",
        "tiempo_sesion_minutos": "minutos_sesion",
        "frecuencia_previa": "frecuencia_previa_semanal",
        "sexo": "genero",
    }
    normalized = user_data.copy()
    for v1_key, v2_key in mapping.items():
        if v1_key in normalized and v2_key not in normalized:
            normalized[v2_key] = normalized[v1_key]
    return normalized


def is_adaptive_enabled():
    """Verifica si el modo KNN adaptativo está activado."""
    if _adaptive_enabled is not None:
        return _adaptive_enabled
    from django.conf import settings
    return getattr(settings, "ENABLE_ADAPTATIVE_KNN", True)


def set_adaptive_enabled(value):
    """Activa o desactiva el modo KNN adaptativo globalmente.

    Args:
        value: True para activar adaptativo, False para desactivarlo,
               None para restablecer uso de la configuración (ENABLE_ADAPTATIVE_KNN).
    """
    global _adaptive_enabled
    if value is None:
        _adaptive_enabled = None  # Usar la configuración Django
    else:
        _adaptive_enabled = bool(value)


def _compute_model_metrics_v1():
    """Compute evaluation metrics for the original KNN model (500 dataset)."""
    import joblib
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score

    classifier = joblib.load('apps/recommendations/ml/knn_classifier_candidate.joblib')
    preprocesador = joblib.load('apps/recommendations/ml/preprocesador_classifier_candidate.joblib')
    dataset = pd.read_csv('apps/recommendations/ml/dataset_modelo_zpasio.csv')

    REQUIRED_FIELDS = [
        "edad", "imc", "porcentaje_grasa", "dias_disponibles",
        "tiempo_sesion_minutos", "frecuencia_previa",
        "sexo", "objetivo", "experiencia",
    ]

    X = dataset[REQUIRED_FIELDS].copy()
    y = dataset["rutina_zpasio"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_pt = preprocesador.transform(X_train)
    X_test_pt = preprocesador.transform(X_test)

    y_pred = classifier.predict(X_test_pt)

    acc = accuracy_score(y_test, y_pred)
    bal = balanced_accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    return {
        "accuracy": round(float(acc), 4),
        "accuracy_pct": round(float(acc) * 100, 2),
        "balanced_accuracy": round(float(bal), 4),
        "balanced_accuracy_pct": round(float(bal) * 100, 2),
        "precision": round(float(prec), 4),
        "precision_pct": round(float(prec) * 100, 2),
        "recall": round(float(rec), 4),
        "recall_pct": round(float(rec) * 100, 2),
        "f1_score": round(float(f1), 4),
        "f1_score_pct": round(float(f1) * 100, 2),
        "dataset_size": len(dataset),
        "model_version": "KNN Original",
        "n_classes": len(classifier.classes_),
    }


def _compute_model_metrics_v2():
    """Compute evaluation metrics for the KNN Adaptativo V2 model (2500 dataset)."""
    import joblib
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score

    classifier = joblib.load('apps/recommendations/ml/knn_zpasio_adaptativo_v2.joblib')
    preprocesador = joblib.load('apps/recommendations/ml/preprocesador_zpasio_v2.joblib')
    dataset = pd.read_csv('apps/recommendations/ml/dataset_zpasio_sintetico_v2.csv')
    le = joblib.load('apps/recommendations/ml/label_encoder_v2.joblib')

    feature_cols = [
        "edad", "imc", "grasa_corporal", "dias_disponibles",
        "minutos_sesion", "frecuencia_previa_semanal",
        "genero", "objetivo", "experiencia",
    ]

    X = dataset[feature_cols].copy()
    y = dataset["rutina_zpasio"].copy()

    y_encoded = le.transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    X_train_pt = preprocesador.transform(X_train)
    X_test_pt = preprocesador.transform(X_test)

    y_pred = classifier.predict(X_test_pt)
    y_pred_labels = le.inverse_transform(y_pred.astype(int))

    acc = accuracy_score(y_test, y_pred)
    bal = balanced_accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    return {
        "accuracy": round(float(acc), 4),
        "accuracy_pct": round(float(acc) * 100, 2),
        "balanced_accuracy": round(float(bal), 4),
        "balanced_accuracy_pct": round(float(bal) * 100, 2),
        "precision": round(float(prec), 4),
        "precision_pct": round(float(prec) * 100, 2),
        "recall": round(float(rec), 4),
        "recall_pct": round(float(rec) * 100, 2),
        "f1_score": round(float(f1), 4),
        "f1_score_pct": round(float(f1) * 100, 2),
        "dataset_size": len(dataset),
        "model_version": "KNN Adaptativo V2",
        "n_classes": len(classifier.classes_),
    }


def _compute_and_cache_model_metrics():
    """Compute and cache metrics for both models V1 and V2."""
    global _MODEL_METRICS_V1, _MODEL_METRICS_V2
    _MODEL_METRICS_V1 = _compute_model_metrics_v1()
    _MODEL_METRICS_V2 = _compute_model_metrics_v2()


def _get_model_metrics(v2: bool):
    """Get cached model evaluation metrics for the specified mode."""
    if v2:
        return _MODEL_METRICS_V2
    return _MODEL_METRICS_V1


def recommend_routine(user_data, force_adaptive=None):
    """Genera una recomendación de rutina usando KNN.

    Soporta tres modos:
    - force_adaptive=True: usa KNN adaptativo V2
    - force_adaptive=False: usa KNN original K=15
    - force_adaptive=None: usa la configuración actual (ENABLE_ADAPTATIVE_KNN o estado módulo)

    Args:
        user_data: Diccionario con las features del usuario.
        force_adaptive: bool o None para forzar modo.

    Returns:
        Diccionario con el resultado de la recomendación con las claves esperadas
        por views.py: success, method, k_used, k_criterion, distance_promedio,
        neighbors_count, vote_proportions, vote_details, recommended_routine.
    """
    # Determinar modo a usar
    if force_adaptive is True:
        use_adaptive = True
    elif force_adaptive is False:
        use_adaptive = False
    else:
        use_adaptive = is_adaptive_enabled()

    # Normalizar campos de usuario según el modo seleccionado
    # para garantizar la compatibilidad con el servicio correspondiente
    if use_adaptive:
        user_data = _normalize_user_data_v2(user_data)
    else:
        user_data = _normalize_user_data_v1(user_data)

    # Importaciones diferidas para evitar circular imports
    from apps.recommendations.services.knn_service import KNNRecommendationService
    from apps.recommendations.services.knn_service_adaptativo import (
        get_recommendation_adaptive,
    )

    if use_adaptive:
        try:
            result = get_recommendation_adaptive(user_data, v2=True)
            # Añadir etiquetas compatibles con la interfaz de views.py
            if "method" not in result:
                result["method"] = "adaptive"
            if "k_used" not in result and "neighbors_analyzed" in result:
                result["k_used"] = result["neighbors_analyzed"]
            if "neighbors_count" not in result:
                result["neighbors_count"] = result.get("neighbors_analyzed")
            if "k_criterion" not in result:
                result["k_criterion"] = result.get("k_criterion") or "default_reference"
            # Asegurar claves que espera views.py
            result.setdefault("vote_proportions", {})
            result.setdefault("vote_details", [])
            result.setdefault("recommended_routine", None)
            result.setdefault("distance_promedio", None)
            # Añadir métricas de evaluación del modelo
            metrics = _get_model_metrics(v2=True)
            result["model_metrics"] = metrics
            result["model_metrics_shown"] = True
            return result
        except (FileNotFoundError, RuntimeError) as e:
            return {
                "success": False,
                "error": "model_error" if isinstance(e, RuntimeError) else "model_missing",
                "message": str(e),
                "method": "adaptive",
                "k_used": None,
                "k_criterion": None,
                "distance_promedio": None,
                "neighbors_count": None,
                "vote_proportions": {},
                "vote_details": [],
                "recommended_routine": None,
                "model_metrics": None,
                "model_metrics_shown": False,
            }

    else:
        try:
            service = KNNRecommendationService()
            result = service.get_recommendation(user_data)
            # Añadir etiquetas compatibles con la interfaz de views.py
            if "method" not in result:
                result["method"] = "original"
            if "k_used" not in result and "neighbors_analyzed" in result:
                result["k_used"] = result["neighbors_analyzed"]
            if "neighbors_count" not in result:
                result["neighbors_count"] = result.get("neighbors_analyzed")
            if "k_criterion" not in result:
                result["k_criterion"] = None
            # Asegurar claves que espera views.py
            result.setdefault("vote_proportions", {})
            result.setdefault("vote_details", [])
            result.setdefault("recommended_routine", None)
            result.setdefault("distance_promedio", None)
            # Añadir métricas de evaluación del modelo
            _compute_and_cache_model_metrics()
            metrics = _get_model_metrics(v2=False)
            result["model_metrics"] = metrics
            result["model_metrics_shown"] = True
            return result
        except (FileNotFoundError, RuntimeError) as e:
            return {
                "success": False,
                "error": "model_error" if isinstance(e, RuntimeError) else "model_missing",
                "message": str(e),
                "method": "original",
                "k_used": None,
                "k_criterion": None,
                "distance_promedio": None,
                "neighbors_count": None,
                "vote_proportions": {},
                "vote_details": [],
                "recommended_routine": None,
                "model_metrics": None,
                "model_metrics_shown": False,
            }