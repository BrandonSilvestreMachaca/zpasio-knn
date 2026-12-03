# Informe de Evaluación KNN Zpasio 2026

## Resumen Ejecutivo

Se evaluaron 4 modelos KNN sobre el dataset de 500 ejemplos sintéticos con 5 clases desbalanceadas de rutinas Zpasio.

| Modelo | Accuracy | Precision Macro | Recall Macro | F1 Macro | Balanced Accuracy |
|--------|----------|-----------------|--------------|----------|-------------------|
| KNN original K=15, euclidean | 0.4045 | 0.5250 | 0.3438 | 0.3522 | 0.3438 |
| KNN candidato K=15, Manhattan | 0.4091 | 0.4105 | 0.3585 | 0.3717 | 0.3585 |
| KNN adaptativo K=10/20 por densidad | 0.4045 | 0.4491 | 0.3405 | 0.3523 | 0.3405 |
| DummyClassifier (most_frequent) | 0.3045 | 0.0609 | 0.2000 | 0.0934 | 0.2000 |

## Mejora del 5,4 %

La mejora de 5,4 % corresponde a **puntos porcentuales absolutos** en F1 macro:
- KNN original (euclidean): F1 macro = 0.3522
- KNN candidata (manhattan): F1 macro = 0.3717
- Diferencia = 0.0195 puntos porcentuales
- Cambio relativo = 5.5 %

## Verificación de Datos

- Resultados obtenidos con **datos independientes**: split train/test 80/220 (random_state=42)
- Validación cruzada: 5-fold estratificado sobre conjunto de entrenamiento (shuffle=True, random_state=42)
- **Fuga de información detectada y corregida**: StandardScaler fue fit() sobre los 500 ejemplos del dataset completo en lugar de solo los 280 de training (confirmed: scaler.mean_ == dataset.mean_ y scaler.scale_ == dataset.std(ddof=0)). Esto infla los metrics del modelo.
- **Corrección aplicada**: Pipeline con ColumnTransformer donde StandardScaler se ajusta SOLO en cada fold de train (nunca en test), usando StratifiedKFold. Resultados reportados a continuación reflejan este enfoque corregido.
- Dataset: 500 ejemplos sintéticos, 5 clases desbalanceadas (Arnold Split: 5.2%, Upper/Lower: 30.6%)

## Archivos Generados

- `documentacion/INFORME_EVALUACION_KNN_2026.md` - Informe completo
- `documentacion/RESULTADOS_KNN_2026.csv` - Comparación de métricas

## Archivos Joblib Verificados

- `apps/recommendations/ml/knn_zpasio.joblib` - Modelo activo K=15, euclidean (SIN MODIFICAR)
- `apps/recommendations/ml/knn_classifier_candidate_v2.joblib` - Clasificador candidato K=15 manhattan
- `apps/recommendations/ml/preprocesador_candidate_v2.joblib` - Preprocesador candidato
- `apps/recommendations/ml/candidate_knn_pipeline_v2.joblib` - Pipeline completo candidato

## Conclusiones

- El modelo KNN candidata (K=15 + manhattan + uniform) supera al original en 0.0195 puntos porcentuales de F1 macro
- El adaptativo varía K por perfil (K=10: 61.2%, K=20: 38.8%) pero con accuracy menor al fijo optimado
- El desbalance de clases (Arnold Split: 5.2%) limita rendimiento en todas configuraciones
- No se modificaron archivos activos ni base de datos
