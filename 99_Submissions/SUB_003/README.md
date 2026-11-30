# SUB_003 — XGBP_06 + MLP_S horizontal 85/15

**Envío completado y verificado en Kaggle. Puntaje público: 0.919.**

Se fijó una única mezcla de probabilidades: **85 % XGBP_06 + 15 % MLP_S**, sin búsqueda de ponderaciones ni ajustes sobre el test. La preparación comenzó el 30/11/2026 a las 12:59, hora de Lima.

## Resultado en Kaggle

- Identificador: **59169638**; estado **COMPLETE**.
- Fecha de envío: **30/11/2026 13:04, hora de Lima**.
- Puntaje público: **0.919**, igual al valor mostrado para SUB_002. No se puede inferir igualdad de puntuaciones sin redondear ni una mejora pública a partir de ese valor.
- Puntaje privado no disponible; **un único intento de envío**.
- [Respuesta de envío](kaggle_submit_response.json) y [verificación oficial](kaggle_verification_20261130_180446.json).

La huella del CSV enviado coincide con el archivo preparado. No se repitió la evaluación del test ni se reentrenaron modelos para enviarlo. Los artefactos de SUB_001 y SUB_002 permanecen intactos.

## Comparación con SUB_002

Evaluación sobre las mismas 29 261 filas de test local: 22 879 positivos, 6 382 negativos. Los modelos utilizados para esta evaluación solo se entrenaron en las 117 043 filas de desarrollo.

| Configuración | ROC AUC test | Log loss test | Brier test |
|---|---:|---:|---:|
| SUB_002, XGBP_06 individual | 0.923900695 | 0.252915626 | 0.072743861 |
| MLP_S individual | 0.919365928 | 0.263733690 | 0.075544251 |
| **SUB_003, horizontal 85/15** | **0.924152712** | **0.252879840** | **0.072649072** |

El ensemble mejora **0.000252017 de AUC**, aproximadamente **0.0252 puntos porcentuales**, frente a SUB_002. También reduce log loss en aproximadamente 0.000035786 y Brier en 0.000094790. Se acepta como configuración para la tercera entrega por el criterio principal de AUC.

Antes de abrir test se registró como desempeño similar una caída de AUC no mayor a 0.0001. La mezcla supera la referencia, por lo que no necesita acogerse a esa tolerancia. Esta regla práctica no es una prueba estadística de equivalencia. No se realizaron pruebas de significación ni nuevas búsquedas.

El test ya se había utilizado en SUB_001 y para seleccionar SUB_002. Se usa nuevamente para esta decisión; **no constituye evaluación independiente final**. Una mejora local pequeña no garantiza un mejor puntaje público de Kaggle.

## Entrenamiento y preprocesamiento

- XGBP_06 conserva sus 300 rondas, cinco árboles por ronda, profundidad 6, tasa 0.05, `reg_lambda=10` y semilla 42. Se reutilizó `SUB_002/models_test/XGBP_06.joblib` para test, verificando que sus probabilidades coincidieran exactamente con las históricas.
- MLP_S conserva 64 → 32 unidades, ReLU, dropout 0.10 entre capas ocultas y salida en logits; AdamW, learning rate 0.001, weight decay 0.0001 y batch 512. No se aplicaron ponderación de clases ni ingeniería de características.
- Se fijaron **91 épocas**, mediana de las épocas históricas 86, 91, 129, 90 y 96. No se utilizó test para early stopping ni se eligió una semilla a partir de sus resultados. Se usó semilla 20042 y el entorno CUDA existente, con algoritmos deterministas.
- Se mantuvieron los 14 predictores y su orden. Imputación de mediana y StandardScaler se ajustaron exclusivamente en desarrollo para la evaluación local.

Tras la aceptación, se entrenó una MLP nueva durante las mismas 91 épocas sobre las **146 304 filas etiquetadas originales**, reajustando su preprocesador exclusivamente sobre ellas. Se reutilizó y copió el XGBoost final de SUB_002, ya entrenado en esas mismas filas; no se volvió a ajustar el booster. Ninguno de estos modelos finales se utilizó para evaluar test.

El procedimiento final usa una MLP reajustada, mientras que las OOF de la fase 08 proceden de cinco redes entrenadas sobre subconjuntos. El peso 85/15 se conserva, pero sus métricas OOF no son una medición de este ajuste final. El test local evalúa el procedimiento con una MLP entrenada en todo desarrollo.

## CSV, reproducibilidad y uso

El destino es [SUB_003.csv](SUB_003.csv), con **62 702 filas**, columnas `ID,RECARGA` y probabilidades de la clase 1. El orden de ID coincide con la plantilla original. La inferencia se realiza como `0.85 * p_XGBP + 0.15 * p_MLP`, sin calibración, umbrales o redondeo de probabilidades.

El programa recargó los modelos y el transformador y reprodujo las 62 702 probabilidades del CSV con **diferencia máxima 0.0**, bajo tolerancia absoluta 1e-12 y relativa 0. El [manifiesto](submission_manifest.json) registra el estado efectivo, la reproducción, los hashes de fuentes y artefactos, y la conservación íntegra de SUB_001 y SUB_002.

- [Plan fijado antes de acceder al test](evaluation_plan.json): pesos, épocas, semillas, arquitectura, entorno y regla de aceptación.
- [Métricas](metrics.json): comparación local y decisión.
- `local_mlp/`: red y transformador entrenados solo con desarrollo.
- `final_mlp/`: red y transformador entrenados con todas las filas etiquetadas.
- `final_xgb.joblib`: copia exacta del modelo final de SUB_002.
- `test_predictions.csv`: ID, etiqueta y probabilidades de los tres candidatos comparados.

Los modelos y las predicciones por observación permanecen locales y excluidos de Git. Se reutiliza el código funcional de `08_Benchmark_MLP/soporte/benchmark_mlp.py`, sin modificarlo. No se instalaron paquetes.

`prepare_sub003.py` bloquea una segunda preparación si ya existe el plan o el manifiesto. Antes del envío, `--verify` comprobó integridad e inferencia. Tras completarse el envío, comprueba las huellas sin repetir inferencia, entrenamiento o evaluación del test. Desde la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe -B 99_Submissions/SUB_003/prepare_sub003.py --verify
```

Durante la ejecución aparecieron avisos de deprecación de `float_precision`, predicción XGBoost mediante DMatrix por datos CPU/modelo CUDA y conversión de un array de etiquetas de solo lectura a tensor. No se modificaron esos arrays; no hubo fallos numéricos y la reproducción se comprobó explícitamente. No se cambió la configuración para silenciar los avisos.

La preparación no contiene una operación de envío. `submit_once.py` realizó el envío autorizado y bloquea su repetición mediante el manifiesto. Su opción `--reconcile` permite consultar el estado oficial sin enviar de nuevo. El plan conserva la ausencia de autorización durante la preparación; la autorización posterior del usuario y el único intento están registrados en el manifiesto.
