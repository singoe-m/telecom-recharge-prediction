# SUB_004 — ensemble multibooster definitivo

**Estado: enviada y verificada en Kaggle.** Puntaje público **0.920**, referencia **59184470**, estado **COMPLETE**. Se realizó un único intento tras autorización explícita; no se cambia automáticamente el baseline operativo. La investigación y optimización están cerradas.

Configuración **W00300**: `(C1+C2+C3)/8 + X1/5 + L1/5 + 9*(N1+N2)/80`. Pesos, parámetros y procedencia están en [configuracion_final.json](configuracion_final.json); su copia es idéntica al JSON congelado de fase 11, SHA-256 `9e4e696843050631321a55da272a8096257a227a0e370e9b2274d183b6cb9074`. Sus antiguos flags de autorización describen la fase 11; la autorización actual de evaluación/reajuste y prohibición de envío constan en el plan congelado de fase 12.

El holdout obtuvo AUC **0.925073841319**, Log Loss **0.250861756509** y Brier **0.072034772249**. La evaluación no es completamente independiente: hubo exposición histórica al holdout y el EDA inicial examinó todo el train. Véanse las [conclusiones locales](../../12_Evaluacion_final/02_conclusiones_evaluacion.md).

Se ajustaron siete modelos locales sobre 117 043 filas y **siete modelos definitivos nuevos** sobre 146 304 filas. No se reutilizaron modelos CV/locales ni se ajustó nada con el test oficial. Las redes conservan 56/55 épocas, semilla 20001 y preprocesadores nuevos, con la limitación heurística de trasladar épocas a muestras mayores.

Tiempo de ajuste local acumulado: **59.403 s**. Ajuste final acumulado: **72.085 s**. Los tiempos de inferencia, dispositivos, versiones, recargas y huellas quedan en métricas/comprobantes y manifiesto. XGBoost y MLP usan CUDA; CatBoost/LightGBM CPU.

El archivo local [submission.csv](submission.csv) contiene exactamente `ID,RECARGA`, **62 702 filas**, IDs únicos y orden del ejemplo oficial, probabilidades float64 sin umbral, redondeo artificial o calibración. SHA-256: `5b631f8af29eeabf48d6bef3be5c76e85a3490f58a0b7085b3064ff7ad925deb`. Se recargó el CSV y se verificó la fórmula. Los modelos y transformadores definitivos están en `modelos/`; las predicciones de componentes son locales y excluidas de Git. La verificación final recarga los siete componentes y reproduce la submission dentro de las tolerancias históricas.

[Controles de datos](controles_datos.json) prueban unión exacta de train/holdout, test oficial idéntico a val y ausencia de IDs compartidos entre entrenamiento y test. Los artefactos históricos se conservan íntegros. El [manifiesto](manifiesto.json) registra procedencia, huellas y estado. El envío se realizó tras autorización explícita y se confirmó mediante consulta oficial de submissions. No hubo reintentos ni cambios según el leaderboard.

La [reconstrucción independiente](control_reconstruccion.json) desde los siete componentes persistidos obtuvo diferencia máxima **0.0**. El [control de ajustes](control_ajustes.json) confirma 14 ajustes nuevos y escaladores neuronales ajustados exclusivamente en su muestra correspondiente, además de épocas/semilla fijas. Estos controles no entrenaron modelos adicionales.

## Confirmación del envío

SUB_004 se envió el **30/11/2026 a las 20:48, hora de Lima**, con mensaje `SUB_004 - W00300 - ensemble multibooster final - CAT XGB LGB MLP`. Kaggle confirmó `SubmissionStatus.COMPLETE`, puntaje público **0.920** y referencia **59184470**. El score privado no está disponible. La comparación pública con SUB_003 (0.919) está limitada por el redondeo mostrado por Kaggle.

El archivo enviado conserva SHA-256 `5b631f8af29eeabf48d6bef3be5c76e85a3490f58a0b7085b3064ff7ad925deb`. [Preflight](kaggle_preflight.json), [respuesta de envío](kaggle_submit_response.json) y [verificación oficial](kaggle_verification_20261201_014938.json) documentan un solo intento. Los controles y notebook de preparación conservan el estado previo al envío como evidencia; el estado vigente está en el manifiesto. No reejecutar el notebook de preparación para consultar el envío: usar el registro oficial y el manifiesto.
