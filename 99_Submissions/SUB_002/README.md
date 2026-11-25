# SUB_002 — Selección de finalistas y preparación de submission

**Estado: envío completado y verificado en Kaggle. Puntaje público: 0.919.**

Archivo: [SUB_002.csv](SUB_002.csv), con **62 702 filas**, columnas `ID,RECARGA` y probabilidades de recarga de la clase 1. El orden de ID coincide con la plantilla original de Kaggle.

## Resultado en Kaggle

- Identificador: **58858044**.
- Estado: **COMPLETE**.
- Puntaje público: **0.919**; puntaje privado no disponible.
- Fecha: **24/11/2026 19:42, hora de Lima**.
- Intentos de envío: **1**; sin reenvíos.
- Mejora frente al puntaje público registrado de SUB_001 (0.884): **+0.035**.

La [respuesta de envío](kaggle_submit_response.json) y la [consulta oficial de verificación](kaggle_verification.json) conservan la evidencia. La huella del CSV enviado coincide con el archivo local; los resultados de test y la configuración permanecen intactos.

## Evaluación de las tres configuraciones fijadas

Cada finalista se entrenó una vez con las **117 043 filas** de `00_data/split_80_20/train.csv` y se evaluó una vez sobre las **29 261 filas** de `test.csv`. Las configuraciones se recuperaron de las selecciones de la fase 07 antes de acceder a las etiquetas del test. No se ajustaron hiperparámetros ni se utilizó early stopping.

| Configuración | AUC CV previamente registrado | AUC test | Log loss test | Brier test |
|---|---:|---:|---:|---:|
| **XGBP_06** | 0.918723 | **0.923901** | **0.252916** | **0.072744** |
| LGB_06 | 0.918361 | 0.923564 | 0.253383 | 0.072868 |
| CAT_07 | 0.918559 | 0.923276 | 0.253855 | 0.072950 |

La regla fijada en [evaluation_plan.json](evaluation_plan.json) selecciona el mayor ROC AUC en test. Solo para empates exactos se considera menor log loss, menor Brier y finalmente el identificador de configuración. El ganador es **XGBP_06**, que también presenta las menores pérdidas en esta comparación. Su AUC exacto es **0.9239006951796015**.

Las diferencias son pequeñas y no se ha establecido significación estadística. El test ya se había evaluado para SUB_001 y ahora se utiliza para elegir entre tres configuraciones: estos resultados son evidencia de selección, no una evaluación final independiente. La mayor AUC respecto a CV tampoco elimina el optimismo potencial de selección ni garantiza una mejora en Kaggle.

## Modelo y CSV

El modelo final es un nuevo `XGBClassifier` con la configuración de XGBP_06: **300 rondas, cinco árboles por ronda, profundidad máxima 6, tasa 0.05 y `reg_lambda=10`**, con muestreo de filas y variables por nodo de 0.8, semilla 42 y CUDA. Se mantienen los 14 predictores originales y su orden.

Después de la selección se entrenó con las **146 304 filas etiquetadas originales**, incluida la partición test. Este modelo se destina a predecir las 62 702 observaciones sin etiqueta de Kaggle; no se utiliza para volver a medir AUC sobre las filas que ya incorporó al ajuste.

Se recargó [final_model.joblib](final_model.joblib) y se contrastaron sus probabilidades con el CSV: **diferencia máxima 0.0**, con tolerancia absoluta 1e-12 y relativa 0. La igualdad se comprobó también después de escribir y volver a leer el archivo. Véase [reproducibility.json](reproducibility.json).

## Artefactos y trazabilidad

- [Métricas de los tres candidatos](metrics.json) y [selección](selection.json).
- [Configuración final](training_config.json), [esquema de columnas](feature_schema.json) y [entorno](environment.json).
- [Manifiesto](submission_manifest.json): fuentes, hashes, estados, conteo de evaluaciones y verificación de SUB_001 sin cambios.
- `models_test/`: tres modelos entrenados exclusivamente con el train local.
- `predictions_test/` y `test_predictions.csv`: predicciones del test, con ID y objetivo.
- `final_model.joblib` y `SUB_002.csv`: artefactos exactos de la preparación final.
- [Advertencias](warnings.json): incluye la ruta de predicción mediante DMatrix por diferencia entre datos CPU y modelo CUDA.

Los datasets, modelos y CSV por observación permanecen locales y excluidos de Git. La documentación, configuraciones y métricas agregadas permiten revisar la operación. Los archivos de SUB_001 y las fuentes experimentales permanecen intactos.

## Uso operativo

`prepare_sub002.py` se niega a repetir la preparación si ya existe un manifiesto o artefactos de entrenamiento. No debe ejecutarse de nuevo para inspeccionar resultados. La comprobación de lectura y reproducción puede realizarse desde la raíz:

```powershell
.\.venv\Scripts\python.exe 99_Submissions\SUB_002\submit_once.py --verify
```

Esta comprobación revisa las huellas de archivos y fuentes, incluida la del CSV enviado, sin entrenar, evaluar test ni repetir el envío. La reproducción desde el modelo persistido está documentada en `reproducibility.json`. `submit_once.py` bloquea un segundo envío; su modo `--reconcile` permite consultar el estado oficial mediante una operación de lectura y conservar el registro local.
