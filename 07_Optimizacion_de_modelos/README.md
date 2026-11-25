# 07 — Optimización de modelos

Objetivo: ajustar hiperparámetros de los tres finalistas y comparar las versiones seleccionadas con una referencia común. **Estado: optimización inicial y comparación conjunta completadas e interpretadas.**

| Orden | Notebook | Única referencia sin finetuning | AUC CV guardado | Dispositivo |
|---|---|---|---:|---|
| 01 | [XGBoost paralelo](notebooks/01_finetuning_xgboost_paralelo.ipynb) | `XGBoost_paralelo_300x5`, ejecución [ALT](../06_Modelos_avanzados/00_resultados/ALT_20261124_224117_873478/) | 0.918385 | CUDA |
| 02 | [CatBoost](notebooks/02_finetuning_catboost.ipynb) | `CatBoost_300`, ejecución [BOOST](../06_Modelos_avanzados/00_resultados/BOOST_20261124_205929_062145/) | 0.917689 | CPU |
| 03 | [LightGBM GBDT](notebooks/03_finetuning_lightgbm.ipynb) | `LightGBM_300`, ejecución [BOOST](../06_Modelos_avanzados/00_resultados/BOOST_20261124_205929_062145/) | 0.918190 | CPU |
| 04 | [Comparación de finalistas](notebooks/04_comparacion_finalistas.ipynb) | `XGBoost_paralelo_300x5`, baseline común | 0.918385 | OOF persistidas; sin entrenamiento |

Las selecciones individuales son `XGBP_06`, `CAT_07` y `LGB_06`, registradas respectivamente en [TUNE_XGBP_20261124_233009_832989](00_resultados/TUNE_XGBP_20261124_233009_832989/), [TUNE_CAT_20261124_234135_611252](00_resultados/TUNE_CAT_20261124_234135_611252/) y [TUNE_LGB_20261124_234417_886315](00_resultados/TUNE_LGB_20261124_234417_886315/). El notebook 04 fija estas ejecuciones por identificador y valida sus manifiestos antes de recuperar métricas y probabilidades.

## Resultado de la optimización inicial

| Alternativa | Configuración | AUC CV medio | Cambio frente al baseline común | Folds con mejora |
|---|---|---:|---:|---:|
| XGBoost paralelo ajustado | `XGBP_06`: L2 de 1 a 10 | **0.918723** | +0.000337 | 5/5 |
| CatBoost ajustado | `CAT_07`: 300 a 600 iteraciones | 0.918559 | +0.000174 | 4/5 |
| Baseline XGBoost paralelo | 300 rondas × 5 árboles, sin finetuning | 0.918385 | 0.000000 | — |
| LightGBM ajustado | `LGB_06`: L2 de 0 a 5 | 0.918361 | −0.000024 | 2/5 |

La comparación se conserva en [FINALISTAS_20261124_235735_400995](00_resultados/FINALISTAS_20261124_235735_400995/). Las diferencias se calculan antes de redondear. Cada selección mejoró la media de su propia referencia original; la tabla utiliza un baseline común distinto para CatBoost y LightGBM.

XGBP_06 obtiene la mayor media observada y las menores pérdidas globales de esta comparación. CatBoost mantiene un costo histórico de ajuste menor y LightGBM conserva el menor costo entre finalistas. Las ganancias son pequeñas y la selección reutiliza CV: el ranking no establece superioridad poblacional confirmada ni una solución operativa definitiva. La discusión completa está en la sección 9 de cada notebook.

La fase completó **120 ajustes nuevos** en las búsquedas y comparó las cuatro alternativas sin entrenamiento adicional. No se evaluó nuevamente el holdout ni se realizaron nuevas submissions. Esta primera optimización puede cerrarse; una siguiente iteración debe responder una hipótesis concreta o una decisión operativa, con su criterio de aceptación y ROI.

Posteriormente, [SUB_002](../99_Submissions/SUB_002/README.md) evaluó una vez cada uno de los tres seleccionados sobre `test.csv`, eligió XGBP_06 por AUC 0.923901 y reentrenó con todas las filas etiquetadas. El envío obtuvo puntaje público **0.919**, estado COMPLETE y referencia **58858044**. Esa selección sobre test es una operación posterior a la CV de esta fase y no una evaluación final independiente.

## Protocolo común

- Mismas 117 043 filas de desarrollo y 14 predictores originales, sin nuevas variables ni tratamientos de datos.
- Cinco folds de `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, contrastados con los ID, etiquetas y folds de las referencias OOF guardadas.
- **Ocho configuraciones nuevas por familia: 40 ajustes por notebook y 120 en total.** El baseline se reutiliza; no forma parte de esos ajustes. XGBoost añade una prueba sintética pequeña de compatibilidad CUDA al iniciar.
- Cada variante parte de su baseline original. Se revisan capacidad, regularización y dos combinaciones de tasa y rondas; no se combinan automáticamente los mejores cambios ni se ejecuta una búsqueda exhaustiva.
- Misma regla de selección: mayor AUC medio por fold; solo en empates exactos, menor log loss y luego menor tiempo de ajuste. El baseline puede mantenerse como ganador.
- Se revisan diferencias pareadas, AUC de ajuste, brecha, log loss, Brier, tiempo y los mismos segmentos de edad y antigüedad.
- Sin early stopping, `eval_set`, nuevas semillas, calibración ni balanceo. El holdout, el test de Kaggle y los datos originales completos no se cargan.

Los espacios de búsqueda son distintos porque los parámetros de las bibliotecas no son equivalentes. El mismo número de configuraciones no iguala capacidad ni costo. Las métricas de pérdida se calculan en `float64`, también para las probabilidades congeladas del baseline; su log loss histórico se conserva aparte para hacer explícita la precisión original de XGBoost.

La GPU de XGBoost debe conservarse durante todos los folds; si el preflight falla se detiene la ejecución, sin mezclar ajustes CPU con su referencia GPU. CatBoost conserva CPU para aislar cambios de hiperparámetros. LightGBM mantiene GBDT en CPU; no requiere compilación ni paquetes adicionales. Las configuraciones más costosas, como mayor profundidad o más rondas, pueden aumentar el tiempo de forma no lineal.

## Resultados y comparación posterior

Al ejecutar cada notebook se creará una carpeta nueva `00_resultados/TUNE_<familia>_<fecha UTC>`. No se crean carpetas vacías de resultados ni se sobrescriben ejecuciones existentes. El formato común incluye:

| Archivo | Uso |
|---|---|
| `comparacion_general.csv` | Resumen y ranking dentro de una familia |
| `metricas_por_fold.csv` y `diferencias_pareadas.csv` | Validación y cambios frente a su propio baseline |
| `metricas_por_segmento.csv` y `metricas_segmentos_por_fold.csv` | Lectura dentro de los grupos originales |
| `predicciones_oof.csv` | ID, objetivo, edad, antigüedad, fold y probabilidades de cada configuración; permanece local |
| `configuraciones.json` y `advertencias.csv` | Parámetros e incidencias de ejecución |
| `seleccion.json` | Configuración ganadora provisional, baseline, cambio de AUC y columna OOF seleccionada |
| `experiment_manifest.json` | Procedencia, hashes, versiones, dispositivos y presupuesto realmente ejecutado |

El [cuarto notebook](notebooks/04_comparacion_finalistas.ipynb) compara las tres configuraciones seleccionadas e incluye XGBoost paralelo sin finetuning como baseline común. Reutiliza OOF, verifica ID, etiquetas y folds, y calcula diferencias pareadas entre finalistas y frente al baseline, pérdidas, brechas, costos históricos y métricas por segmento. Las búsquedas individuales no eligen un ganador entre familias; la comparación conjunta establece únicamente un ranking de desarrollo, sin seleccionar un modelo operativo definitivo.

La comparación exporta un destino nuevo `00_resultados/FINALISTAS_<fecha UTC>` con métricas, procedencia, OOF, ranking provisional y `comparison_manifest.json`. No entrena modelos, cambia hiperparámetros ni evalúa el holdout; los tiempos se recuperan de sus ejecuciones de origen. No se persisten modelos finales ni se realizan submissions.

## Interpretación de la validación

Cada configuración genera OOF sin entrenar con la fila predicha. Sin embargo, elegir hiperparámetros usando todos los folds introduce selección sobre la validación; el resultado del ganador puede ser optimista. Esta primera búsqueda no realiza CV anidada. La futura comparación de finalistas también será validación de desarrollo, no una evaluación independiente del proceso completo.

La discusión de cada experimento distingue observaciones, inferencias e hipótesis. Los cinco folds comparten entrenamiento; su desviación no es un intervalo de confianza. El test ya fue evaluado para SUB_001 y utilizado para seleccionar entre finalistas en SUB_002; no se considera una reserva intacta.

Para revisar la fase: seleccionar la venv existente como kernel y consultar los resultados y la sección 9 de los cuatro notebooks. La comparación lee las ejecuciones fijadas por identificador y hash; no es necesario repetir las búsquedas ni las fases anteriores para continuar el proyecto.
