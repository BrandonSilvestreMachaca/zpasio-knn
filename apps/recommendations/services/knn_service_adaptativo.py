"""Servicio KNN adaptativo para Zpasio.

A diferencia del KNN convencional que utiliza K=15 fijo,
este servicio selecciona la cantidad de vecinos K de forma
adaptativa por usuario basada en la densidad local del espacio
de features alrededor del perfil del usuario.

La regla de seleccion se ajusta únicamente con datos de entrenamiento
y no depende de fórmulas arbitrarias basadas en edad o experiencia.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from django.conf import settings

logger = logging.getLogger(__name__)


REQUIRED_NUMERIC_FIELDS_V1 = [
    "edad",
    "imc",
    "porcentaje_grasa",
    "dias_disponibles",
    "tiempo_sesion_minutos",
    "frecuencia_previa",
]

REQUIRED_NUMERIC_FIELDS_V2 = [
    "edad",
    "imc",
    "grasa_corporal",
    "dias_disponibles",
    "minutos_sesion",
    "frecuencia_previa_semanal",
]

REQUIRED_CATEGORICAL_FIELDS = [
    "sexo",
    "objetivo",
    "experiencia",
]

REQUIRED_CATEGORICAL_FIELDS_V2 = [
    "genero",
    "objetivo",
    "experiencia",
]

REQUIRED_FIELDS_V1 = REQUIRED_NUMERIC_FIELDS_V1 + REQUIRED_CATEGORICAL_FIELDS
REQUIRED_FIELDS_V2 = REQUIRED_NUMERIC_FIELDS_V2 + REQUIRED_CATEGORICAL_FIELDS_V2

CATEGORY_MAPPING = {
    "sexo": {
        "MASCULINO": "Masculino",
        "FEMENINO": "Femenino",
        "OTRO": "Otro",
        "PREFIERO_NO_DECIR": "Prefiero no decirlo",
    },
    "objetivo": {
        "PERDIDA_PESO": "Pérdida de peso",
        "GANANCIA_MUSCULAR": "Ganancia muscular",
        "MANTENIMIENTO": "Mantenimiento",
        "RESISTENCIA": "Resistencia",
    },
    "experiencia": {
        "PRINCIPIANTE": "Principiante",
        "INTERMEDIO": "Intermedio",
        "AVANZADO": "Avanzado",
    },
}


def _load_preprocesador(v2: bool = False):
    """Carga el preprocesador ColumnTransformer entrenado."""
    if v2:
        base_dir = Path(settings.BASE_DIR)
        path = base_dir / "apps" / "recommendations" / "ml" / "preprocesador_zpasio_v2.joblib"
    else:
        base_dir = Path(settings.BASE_DIR)
        path = base_dir / "apps" / "recommendations" / "ml" / "preprocesador_classifier_candidate.joblib"
    return __import__("joblib").load(path)


def _load_classifier(v2: bool = False):
    """Carga el clasificador KNN candidato entrenado."""
    if v2:
        base_dir = Path(settings.BASE_DIR)
        path = base_dir / "apps" / "recommendations" / "ml" / "knn_zpasio_adaptativo_v2.joblib"
    else:
        base_dir = Path(settings.BASE_DIR)
        path = base_dir / "apps" / "recommendations" / "ml" / "knn_classifier_candidate.joblib"
    return __import__("joblib").load(path)


def _load_dataset():
    """Carga el dataset de entrenamiento para búsqueda de vecinos."""
    base_dir = Path(settings.BASE_DIR)
    path = base_dir / "apps" / "recommendations" / "ml" / "dataset_modelo_zpasio.csv"
    return pd.read_csv(path)


def _load_dataset_v2():
    """Carga el dataset V2 de 2.500 perfiles sintéticos."""
    base_dir = Path(settings.BASE_DIR)
    path = base_dir / "apps" / "recommendations" / "ml" / "dataset_zpasio_sintetico_v2.csv"
    return pd.read_csv(path)


def _manual_transform(user_data_dict, v2: bool = False):
    """
    Transform user data to the preprocessor feature space
    using manual scaling and one-hot encoding.

    Replicates the ColumnTransformer transform avoiding pipeline
    transform compatibility issues.

    Args:
        user_data_dict: Diccionario con los datos del usuario.
        v2: Si True, usa las columnas y mapeos del dataset V2.

    Returns:
        numpy array with the transformed row (1, n_features).
    """
    import joblib

    if v2:
        preprocesador = _load_preprocesador(v2=True)
        feature_cols = [
            "edad", "imc", "grasa_corporal", "dias_disponibles",
            "minutos_sesion", "frecuencia_previa_semanal",
            "genero", "objetivo", "experiencia"
        ]
        target_mapping = {
            "genero": {"MASCULINO": "Masculino", "FEMENINO": "Femenino", "OTRO/No especificado": "Otro"},
            "objetivo": {"Hipertrofia": "Hipertrofia", "Fuerza": "Fuerza", "Salud general": "Salud general", "Perdida de grasa": "Perdida de grasa"},
            "experiencia": {"Avanzado": "Avanzado", "Intermedio": "Intermedio", "Principiante": "Principiante"},
        }
    else:
        preprocesador = _load_preprocesador(v2=False)
        feature_cols = [
            "edad", "imc", "porcentaje_grasa", "dias_disponibles",
            "tiempo_sesion_minutos", "frecuencia_previa",
            "sexo", "objetivo", "experiencia"
        ]
        target_mapping = {
            "sexo": {"MASCULINO": "Masculino", "FEMENINO": "Femenino", "OTRO": "Otro", "PREFIERO_NO_DECIR": "Prefiero no decirlo"},
            "objetivo": {"PERDIDA_PESO": "Pérdida de peso", "GANANCIA_MUSCULAR": "Ganancia muscular", "MANTENIMIENTO": "Mantenimiento", "RESISTENCIA": "Resistencia"},
            "experiencia": {"PRINCIPIANTE": "Principiante", "INTERMEDIO": "Intermedio", "AVANZADO": "Avanzado"},
        }

    numeric_values = np.array(
        [float(user_data_dict.get(f, 0)) for f in feature_cols[:6]]
    )

    scaler = preprocesador.named_transformers_["num"]
    numeric_scaled = scaler.transform([numeric_values])[0]

    encoder = preprocesador.named_transformers_["cat"]
    cat_parts = []

    if v2:
        # V2: genero (lookup case-insensitive)
        sexo_raw = user_data_dict.get("genero", "Masculino")
        sexo_norm = next(
            (k for k in target_mapping["genero"].keys() if k.lower() == sexo_raw.lower()), None
        )
        if sexo_norm is None:
            sexo_idx = 0
        else:
            try:
                sexo_idx = encoder.categories_[0].tolist().index(target_mapping["genero"][sexo_norm])
            except ValueError:
                sexo_idx = 0
        sexo_oh = np.zeros(len(encoder.categories_[0]))
        sexo_oh[sexo_idx] = 1
        cat_parts.append(sexo_oh)

        # V2: objetivo (lookup case-insensitive)
        objetivo_raw = user_data_dict.get("objetivo", "Hipertrofia")
        objetivo_norm = next(
            (k for k in target_mapping["objetivo"].keys() if k.lower() == objetivo_raw.lower()), None
        )
        if objetivo_norm is None:
            obj_idx = 0
        else:
            try:
                obj_idx = encoder.categories_[1].tolist().index(target_mapping["objetivo"][objetivo_norm])
            except ValueError:
                obj_idx = 0
        obj_oh = np.zeros(len(encoder.categories_[1]))
        obj_oh[obj_idx] = 1
        cat_parts.append(obj_oh)

        # V2: experiencia (lookup case-insensitive)
        experiencia_raw = user_data_dict.get("experiencia", "Intermedio")
        exp_norm = next(
            (k for k in target_mapping["experiencia"].keys() if k.lower() == experiencia_raw.lower()), None
        )
        if exp_norm is None:
            exp_idx = 1
        else:
            try:
                exp_idx = encoder.categories_[2].tolist().index(target_mapping["experiencia"][exp_norm])
            except ValueError:
                exp_idx = 1
        exp_oh = np.zeros(len(encoder.categories_[2]))
        exp_oh[exp_idx] = 1
        cat_parts.append(exp_oh)
    else:
        # Original: sexo
        sexo = user_data_dict.get("sexo", "Masculino")
        try:
            sexo_idx = encoder.categories_[0].tolist().index(sexo)
        except ValueError:
            sexo_idx = 0
        sexo_oh = np.zeros(len(encoder.categories_[0]))
        sexo_oh[sexo_idx] = 1
        cat_parts.append(sexo_oh)

        # Original: objetivo
        objetivo = user_data_dict.get("objetivo", "Acondicionamiento general")
        try:
            obj_idx = encoder.categories_[1].tolist().index(objetivo)
        except ValueError:
            obj_idx = 0
        obj_oh = np.zeros(len(encoder.categories_[1]))
        obj_oh[obj_idx] = 1
        cat_parts.append(obj_oh)

        # Original: experiencia
        experiencia = user_data_dict.get("experiencia", "Intermedio")
        try:
            exp_idx = encoder.categories_[2].tolist().index(experiencia)
        except ValueError:
            exp_idx = 1
        exp_oh = np.zeros(len(encoder.categories_[2]))
        exp_oh[exp_idx] = 1
        cat_parts.append(exp_oh)

    return np.concatenate([numeric_scaled] + cat_parts)


def select_adaptive_k(sorted_distances, k_candidates=None):
    """
    Seleccionar K de forma adaptativa basada en la densidad local.

    Regla determinista: analiza las diferencias (gaps) entre
    las distancias ordenadas a los vecinos más cercanos.

    - Si la distancia al 5.º vecino es mucho más pequeña que
      la al 15.º → región densa → K pequeño (5)
    - Si las crecen de forma uniforme a través de todos los K →
      región uniforme → K grande (20) para estabilidad
    - Si hay un gap moderado después del 5.º → K medio (10)
    - Default: K=15 (mantener compatibilidad)

    La regla se ajusta únicamente con la distribución de distancias
    del conjunto de entrenamiento, sin usar edad, experiencia u
    otras características demográficas.

    Args:
        sorted_distances: numpy array de distancias ordenadas
                        ascendente (d[0] ≤ d[1] ≤ ... ≤ d[n-1]).
        k_candidates: lista de valores de K a considerar.

    Returns:
        Tuple (selected_K, criterion_string).
    """
    if k_candidates is None:
        k_candidates = [5, 10, 15, 20]

    n = len(sorted_distances)
    if n < min(k_candidates):
        return min(k_candidates), "insufficient_training_examples"

    gaps = np.diff(sorted_distances)

    d5 = sorted_distances[4] if n >= 5 else float("inf")
    d15 = sorted_distances[14] if n >= 15 else float("inf")
    d20 = sorted_distances[19] if n >= 20 else float("inf")

    gap_5 = gaps[4] if len(gaps) > 4 else 0.0
    gap_15 = gaps[14] if len(gaps) > 14 else 0.0
    gap_20 = gaps[19] if len(gaps) > 19 else 0.0

    avg_gap_1_5 = np.mean(gaps[:5]) if len(gaps) > 5 else 0.0
    avg_gap_6_15 = (
        np.mean(gaps[5:15])
        if len(gaps) > 15
        else np.mean(gaps[5:]) if len(gaps) > 5 else 0.0
    )
    avg_gap_16_20 = np.mean(gaps[15:20]) if len(gaps) > 19 else 0.0

    ratio_5_15 = d5 / d15 if d15 > 0 else 1.0
    ratio_5_20 = d5 / d20 if d20 > 0 else 1.0
    ratio_d15_d5 = d15 / d5 if d5 > 0 else 1.0

    # Heurísticas basadas en el patrón de gaps (densidad local).
    # No usan edad, género, objetivo u otras demográficas.
    if gap_5 > 2.0 and avg_gap_16_20 > 0 and gap_5 > 2 * avg_gap_16_20:
        # Gap muy amplio en K=5 → región muy densa → usar K pequeño
        return 5, "dense_sharp_gap_at_5"
    elif gap_5 > avg_gap_6_15 and avg_gap_6_15 > 0:
        # Gap moderado después de K=5 → región de densidad media → K=10
        return 10, "medium_gap_after_5"
    elif d20 < d15 * 1.15:
        # Las distancias se mantienen similares hasta K=20 → región uniforme
        # → usar K grande para estabilidad en la votación
        return 20, "uniform_all_distances_close"
    elif ratio_5_15 < 0.7:
        # d5 sustancialmente menor que d15 → densidad concentrada
        return 5, "much_smaller_d5_than_d15"
    elif ratio_5_20 < 0.8:
        # d5 menor que d20 en proporción notable → preferir K=10
        return 10, "smaller_d5_relative_d20"
    elif ratio_d15_d5 > 1.4:
        # d15 notablemente mayor que d5 → usar K referencia 15
        return 15, "reference_K_larger_distance_gap"
    else:
        # Fallback: mantener K=15 para compatibilidad
        return 15, "default_reference"


def _transform_dataset_for_distances(dataset, v2: bool = False):
    """Transform the entire dataset to the feature space for distance computation.

    Uses manual scaling and one-hot encoding to avoid pipeline
    transform compatibility issues.

    Args:
        dataset: DataFrame con los datos crudos.
        v2: Si True, usa las columnas y mapeos del dataset V2.

    Returns:
        numpy array with all rows transformed (n_samples, n_features).
    """
    import joblib

    if v2:
        preprocesador = _load_preprocesador(v2=True)
        feature_cols = [
            "edad", "imc", "grasa_corporal", "dias_disponibles",
            "minutos_sesion", "frecuencia_previa_semanal",
            "genero", "objetivo", "experiencia"
        ]
    else:
        preprocesador = _load_preprocesador(v2=False)
        feature_cols = [
            "edad", "imc", "porcentaje_grasa", "dias_disponibles",
            "tiempo_sesion_minutos", "frecuencia_previa",
        ]

    scaler = preprocesador.named_transformers_["num"]
    encoder = preprocesador.named_transformers_["cat"]

    n_samples = len(dataset)
    if v2:
        n_numeric = 6  # edad, imc, grasa_corporal, dias_disponibles, minutos_sesion, frecuencia_previa_semanal
        n_categorical = (
            len(encoder.categories_[0])
            + len(encoder.categories_[1])
            + len(encoder.categories_[2])
        )
    else:
        n_numeric = len(REQUIRED_NUMERIC_FIELDS_V1)
        n_categorical = (
            len(encoder.categories_[0])
            + len(encoder.categories_[1])
            + len(encoder.categories_[2])
        )
    n_features = n_numeric + n_categorical

    transformed = np.empty((n_samples, n_features))

    # Mapeos para V1 (usados en el bloque else)
    target_mapping_v1 = {
        "sexo": {"MASCULINO": "Masculino", "FEMENINO": "Femenino", "OTRO": "Otro", "PREFIERO_NO_DECIR": "Prefiero no decirlo"},
        "objetivo": {"PERDIDA_PESO": "Pérdida de peso", "GANANCIA_MUSCULAR": "Ganancia muscular", "MANTENIMIENTO": "Mantenimiento", "RESISTENCIA": "Resistencia"},
        "experiencia": {"PRINCIPIANTE": "Principiante", "INTERMEDIO": "Intermedio", "AVANZADO": "Avanzado"},
    }

    # Mapeos para V2
    target_mapping_v2 = {
        "genero": {"MASCULINO": "Masculino", "FEMENINO": "Femenino", "OTRO/No especificado": "Otro"},
        "objetivo": {"Hipertrofia": "Hipertrofia", "Fuerza": "Fuerza", "Salud general": "Salud general", "Perdida de grasa": "Perdida de grasa"},
        "experiencia": {"Avanzado": "Avanzado", "Intermedio": "Intermedio", "Principiante": "Principiante"},
    }

    for i in range(n_samples):
        row = dataset.iloc[i]

        # Numeric: scale
        if v2:
            numeric_vals = np.array([float(row[f]) for f in feature_cols[:6]])
        else:
            numeric_vals = np.array([float(row[f]) for f in REQUIRED_NUMERIC_FIELDS_V1])
        transformed[i, :n_numeric] = scaler.transform([numeric_vals])[0]

        # Categorical: one-hot encode
        if v2:
            # V2: sex/genero (case-insensitive)
            sexo_raw = row["genero"]
            sexo_norm = next(
                (k for k in target_mapping_v2["genero"].keys() if k.lower() == sexo_raw.lower()), None
            )
            if sexo_norm is None:
                sexo_idx = 0
            else:
                try:
                    sexo_idx = encoder.categories_[0].tolist().index(target_mapping_v2["genero"][sexo_norm])
                except ValueError:
                    sexo_idx = 0
            sexo_oh = np.zeros(len(encoder.categories_[0]))
            sexo_oh[sexo_idx] = 1

            # V2: objetivo (case-insensitive)
            objetivo_raw = row["objetivo"]
            objetivo_norm = next(
                (k for k in target_mapping_v2["objetivo"].keys() if k.lower() == objetivo_raw.lower()), None
            )
            if objetivo_norm is None:
                obj_idx = 0
            else:
                try:
                    obj_idx = encoder.categories_[1].tolist().index(target_mapping_v2["objetivo"][objetivo_norm])
                except ValueError:
                    obj_idx = 0
            obj_oh = np.zeros(len(encoder.categories_[1]))
            obj_oh[obj_idx] = 1

            # V2: experiencia (case-insensitive)
            experiencia_raw = row["experiencia"]
            exp_norm = next(
                (k for k in target_mapping_v2["experiencia"].keys() if k.lower() == experiencia_raw.lower()), None
            )
            if exp_norm is None:
                exp_idx = 1
            else:
                try:
                    exp_idx = encoder.categories_[2].tolist().index(target_mapping_v2["experiencia"][exp_norm])
                except ValueError:
                    exp_idx = 1
            exp_oh = np.zeros(len(encoder.categories_[2]))
            exp_oh[exp_idx] = 1
            transformed[i, n_numeric:] = np.concatenate((sexo_oh, obj_oh, exp_oh))
        else:
            # V1: sexo
            sexo = target_mapping_v1["sexo"].get(row["sexo"], "Masculino")
            try:
                sexo_idx = encoder.categories_[0].tolist().index(sexo)
            except ValueError:
                sexo_idx = 0
            sexo_oh = np.zeros(len(encoder.categories_[0]))
            sexo_oh[sexo_idx] = 1
            # V2 tiene 3 categorías de género, V1 tiene 2
            n_gender = 3 if v2 else 2
            transformed[i, n_numeric : n_numeric + n_gender] = sexo_oh

            # objetivo: 4 categories
            objetivo = target_mapping_v1["objetivo"].get(row["objetivo"], "Acondicionamiento general")
            try:
                obj_idx = encoder.categories_[1].tolist().index(objetivo)
            except ValueError:
                obj_idx = 0
            obj_oh = np.zeros(len(encoder.categories_[1]))
            obj_oh[obj_idx] = 1
            transformed[i, n_numeric + 2 : n_numeric + 6] = obj_oh

            # experiencia: 3 categories
            experiencia = row["experiencia"]
            try:
                exp_idx = encoder.categories_[2].tolist().index(experiencia)
            except ValueError:
                exp_idx = 1
            exp_oh = np.zeros(len(encoder.categories_[2]))
            exp_oh[exp_idx] = 1
            transformed[i, n_numeric + 6 : n_numeric + 9] = exp_oh

    return transformed


def get_recommendation_adaptive(user_data: dict, v2: bool = False) -> dict:
    """Genera una recomendación de rutina usando KNN adaptativo.

    Para cada predicción:
    1. Transforma el perfil del usuario al espacio de features.
    2. Calcula distancias a TODOS los ejemplos de entrenamiento.
    3. Ordena las distancias y selecciona K adaptativamente usando
       la regla de densidad local (no fija, varía por perfil).
    4. Realiza la votación usando el K seleccionado (no fijo).
    5. Devuelve metadatos sobre la selección de K.

    A diferencia de cambiar n_neighbors en kneighbors(),
    el clasificador predict() continúa usando K=15 con el que fue
    entrenado. La adaptatividad se logra calculando la votación
    manualmente con el K seleccionado por perfil.

    Args:
        user_data: Diccionario con las features requeridas del usuario.
        v2: Si True, usa el modelo adaptativo V2 con dataset de 2.500 perfiles.

    Returns:
        Diccionario con el resultado de la recomendación incluye:
        - recommended_routine: rutina predicha.
        - cases: cantidad de vecinos de la rutina ganadora.
        - avg_distance: distancia promedio de los vecinos seleccionados.
        - neighbors_analyzed: K realmente utilizado para la votación.
        - vote_proportions: proporciones de votos por clase.
        - vote_details: detalles de cada clase votante.
        - k_selected: el valor de K elegido para este usuario.
        - k_criterion: explicación del criterio de selección.
        - v2: bandera indicando si se usó modelo V2.
    """
    import joblib

    # Cargar modelos y dataset según modo v2 o original
    try:
        if v2:
            preprocesador = _load_preprocesador(v2=True)
            classifier = _load_classifier(v2=True)
            dataset = _load_dataset_v2()
        else:
            preprocesador = _load_preprocesador(v2=False)
            classifier = _load_classifier(v2=False)
            dataset = _load_dataset()
    except Exception as e:
        logger.exception("Error cargando modelos KNN adaptativo")
        return {
            "success": False,
            "error": "model_load_error",
            "message": f"Error cargando los modelos: {e}",
            "v2": v2,
        }

    # Validar datos del usuario
    if v2:
        required_fields = REQUIRED_FIELDS_V2
        field_labels = {
            "edad": "edad",
            "imc": "IMC",
            "grasa_corporal": "grasa corporal",
            "dias_disponibles": "días disponibles",
            "minutos_sesion": "minutos de sesión",
            "frecuencia_previa_semanal": "frecuencia previa semanal",
            "genero": "género",
            "objetivo": "objetivo",
            "experiencia": "experiencia",
        }
    else:
        required_fields = REQUIRED_FIELDS_V1
        field_labels = {
            "edad": "edad",
            "imc": "IMC",
            "porcentaje_grasa": "porcentaje de grasa",
            "dias_disponibles": "días disponibles",
            "tiempo_sesion_minutos": "tiempo disponible por sesión",
            "frecuencia_previa": "frecuencia previa",
            "sexo": "sexo",
            "objetivo": "objetivo",
            "experiencia": "experiencia",
        }

    missing = [
        f
        for f in required_fields
        if user_data.get(f) is None
        or (isinstance(user_data.get(f), str) and user_data[f].strip() == "")
    ]
    if missing:
        missing_labels = [field_labels.get(f, f) for f in missing]
        return {
            "success": False,
            "error": "missing_data",
            "message": "No se puede generar la recomendación porque faltan\n- "
            + "\n- ".join(missing_labels),
            "missing_fields": missing,
            "v2": v2,
        }

    # Transformar perfil de usuario
    try:
        user_vec = _manual_transform(user_data, v2=v2)
    except Exception as e:
        logger.exception("Error transformando datos de usuario")
        return {
            "success": False,
            "error": "transform_error",
            "message": f"Error transformando los datos del usuario: {e}",
            "v2": v2,
        }

    # Transformar dataset entero para cálculo de distancias
    try:
        dataset_transformed = _transform_dataset_for_distances(dataset, v2=v2)
    except Exception as e:
        logger.exception("Error transformando dataset para distancias")
        return {
            "success": False,
            "error": "dataset_preprocess_error",
            "message": f"Error preparando el dataset: {e}",
            "v2": v2,
        }

    # Calcular distancias euclidianas a todos los ejemplos de entrenamiento
    try:
        distances = np.linalg.norm(dataset_transformed - user_vec, axis=1)
    except Exception as e:
        logger.exception("Error calculando distancias")
        return {
            "success": False,
            "error": "distance_error",
            "message": f"Error calculando distancias: {e}",
            "v2": v2,
        }

    # Ordenar distancias ascendente
    sorted_indices = np.argsort(distances)
    sorted_distances = np.sort(distances)

    # Seleccionar K adaptativamente
    k_selected, k_criterion = select_adaptive_k(sorted_distances)

    # Obtener los k_selected vecinos más cercanos
    try:
        k = min(k_selected, len(sorted_indices))
        neighbor_indices = sorted_indices[:k]
        neighbors = dataset.iloc[neighbor_indices].copy()
        distances_k = sorted_distances[:k]
    except Exception as e:
        logger.exception("Error seleccionando vecinos")
        return {
            "success": False,
            "error": "neighbors_error",
            "message": f"Error seleccionando vecinos: {e}",
            "v2": v2,
        }

    # Calcular votación entre los vecinos
    try:
        if v2:
            # V2: la columna de rutina se llama 'rutina_zpasio' en el V2 también
            neighbor_routines = neighbors["rutina_zpasio"].value_counts().to_dict()
            # Usar nombres de rutina string directamente del dataset V2
            # (el clasificador tiene clases [0,1,2,3,4] pero el dataset tiene strings)
            unique_routines = np.unique(neighbors["rutina_zpasio"].values)
        else:
            neighbor_routines = neighbors["rutina_zpasio"].value_counts().to_dict()
            unique_routines = np.unique(neighbors["rutina_zpasio"].values)

        # Recuento de vecinos por rutina string
        vote_counts = {routine: neighbor_routines.get(routine, 0) for routine in unique_routines}

        # Proporciones de votos (dict keyed by routine name)
        total_votes = sum(vote_counts.values()) if vote_counts else 0
        vote_proportions = {
            routine: vote_counts[routine] / total_votes if total_votes > 0 else 0
            for routine in vote_counts
        }

        # Distancia promedio por rutina string
        routine_distances = {}
        for routine in unique_routines:
            mask = neighbors["rutina_zpasio"] == routine
            if mask.any():
                routine_distances[routine] = round(
                    np.mean(distances_k[mask]), 4
                )
            else:
                routine_distances[routine] = None

# Detalle de votación (usar nombres de rutina string del dataset)
        vote_details = []
        for routine in unique_routines:
            vote_details.append(
                {
                    "rutina_zpasio": routine,
                    "proporcion_votos": round(vote_proportions.get(routine, 0), 4),
                    "vecinos_cercanos": neighbor_routines.get(routine, 0),
                }
            )
        vote_details.sort(key=lambda x: x["proporcion_votos"], reverse=True)

        matched_routine = vote_details[0]["rutina_zpasio"] if vote_details else None
        avg_distance = round(np.mean(distances_k), 4) if len(distances_k) > 0 else None
        cases = neighbor_routines.get(matched_routine, 0) if matched_routine else 0

    except Exception as e:
        logger.exception("Error en cómputo de votación")
        return {
            "success": False,
            "error": "vote_error",
            "message": f"Error en el cómputo de votación: {e}",
            "v2": v2,
        }

    return {
        "success": True,
        "recommended_routine": matched_routine,
        "cases": cases,
        "avg_distance": avg_distance,
        "neighbors_analyzed": k_selected,
        "k_selected": k_selected,
        "k_criterion": k_criterion,
        "vote_proportions": {
            vd["rutina_zpasio"]: vd["proporcion_votos"] for vd in vote_details
        },
        "vote_details": vote_details,
        "neighbor_routines": neighbor_routines,
        "alternatives": vote_details[1:],
        "v2": v2,
    }
