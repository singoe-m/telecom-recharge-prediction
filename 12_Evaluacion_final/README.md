# Fase 12 — Evaluación final y preparación de SUB_004

**Estado: evaluación local y reajuste definitivo completados; SUB_004 enviada y verificada.** Puntaje público **0.920**, referencia **59184470**, un solo intento. La ejecución es `EVAL_SUB004_20261201_013743_803511`.

- Holdout: **AUC 0.925073841319**, Gini **0.850147682639**, Log Loss **0.250861756509**, Brier **0.072034772249**, AP **0.970762754527**.
- IC AUC bootstrap 95 %: **[0.921087078, 0.929070179]**, condicional a predicciones/prevalencia. Frente a SUB_003: delta AUC **+0.000921128827**; no es validación completamente independiente.
- Completados **14 ajustes nuevos**, sin búsquedas. Ajuste local acumulado **59.403 s**; final **72.085 s**.
- Catorce recargas local/final PASS, diferencia máxima 0.0. La reconstrucción independiente del CSV desde los siete modelos finales también dio diferencia 0.0.
- Submission: `99_Submissions/SUB_004/submission.csv`, 62 702 filas, SHA-256 `5b631f8af29eeabf48d6bef3be5c76e85a3490f58a0b7085b3064ff7ad925deb`.

Esta fase evalúa exclusivamente W00300 y prepara SUB_004. La investigación, selección de características, tuning y ponderaciones quedan cerrados. El envío fue autorizado posteriormente y confirmado en Kaggle; no se cambia el baseline operativo automáticamente.

## Configuración congelada

Fuente: `11_Reoptimizacion_de_modelos/00_resultados/PESOS_FINAL_20261201_010941_479106/configuracion_final_recomendada.json`.

| Alias | Modelo y representación | Peso |
|---|---|---:|
| C1 | CAT_07 histórico, F04+F06 | 0.125 |
| C2 | CAT_07 rsm=0.8, F04+F06 | 0.125 |
| C3 | CAT_07 histórico, F06 | 0.125 |
| X1 | XGBP_06 histórico, F04 | 0.20 |
| L1 | LGB_06 con 20 hojas, F06 | 0.20 |
| N1 | MLP_S dropout=0.20, F03+F07 adición | 0.1125 |
| N2 | MLP_S decay=0.001, F03+F07 adición | 0.1125 |

Fórmula: `(C1+C2+C3)/8 + X1/5 + L1/5 + 9*(N1+N2)/80`. Se conserva precisión float64 en las mezclas. Los parámetros completos y esquemas se verifican contra las configuraciones originales. No se reconstruyen mediante aproximaciones.

Antes de leer el holdout se guardan copias idénticas del JSON, SHA-256 y `plan_congelado.json`. El plan registra la autorización de evaluación local y reajuste posterior, con envío prohibido; los flags antiguos del JSON de fase 11 describen su estado histórico. La configuración original no se modifica.

## Reajuste neuronal fijo

N1 utiliza 56 épocas y N2 55, medianas verificadas de cinco selecciones internas históricas; semilla 20001 en ambos ámbitos. Se mantiene 64 → 32, ReLU, AdamW, BCEWithLogitsLoss, batch 512 y LR 0.001, con dropout/decay de cada componente. Cada ajuste inicia pesos e imputador/escalador desde cero. PyTorch es determinista, sin AMP/TF32. Trasladar medianas a una muestra mayor es una heurística congelada, no una garantía de optimalidad.

## Datos y orden de ejecución

El [notebook](notebooks/01_evaluacion_holdout.ipynb) ejecuta ambas etapas, con dependencias funcionales `soporte/preparacion_sub004.py` y `soporte/diagnostico_final.py`.

1. Congelar configuración y huellas, comprobar que SUB_004 está disponible y registrar las submissions históricas.
2. Ajustar siete componentes sobre desarrollo: `00_data/split_80_20/train.csv`, 117 043 filas.
3. Abrir `test.csv`, 29 261 filas etiquetadas, únicamente para predicción/evaluación con los modelos ya persistidos.
4. Documentar evaluación y guardar copia inmutable de las conclusiones antes de acceder a todos los datos etiquetados.
5. Verificar `00_data/raw/train.csv` (146 304) como unión exacta de desarrollo+holdout; test oficial sin etiquetas (62 702) idéntico a `val.csv`, sin IDs compartidos con entrenamiento y con orden del ejemplo oficial.
6. Ajustar otros siete componentes nuevos sobre todo el train original, generar probabilidades de Kaggle y combinar solo con W00300.
7. Recargar modelos y CSV, reproducir la fórmula, verificar integridad y dejar `99_Submissions/SUB_004/submission.csv` preparado, pendiente de envío.

Presupuesto: **14 ajustes completos**, siete por etapa, sin selecciones internas ni búsqueda. CUDA existente para XGBoost/MLP y CPU para CatBoost/LightGBM, cuatro hilos. No hay instalaciones o compilaciones. Las matrices se comparten entre componentes con iguales familias.

La evaluación no tiene un umbral de AUC para continuar. Ningún resultado local permite cambiar pesos, modelos, parámetros, semillas o épocas. Solo errores técnicos, integridad, formato o evidencia concreta de leakage detienen la preparación.

## Métricas e interpretación

Se informa AUC, Gini, Log Loss, Brier, AP, siete componentes, referencias históricas disponibles, ROC/PR, calibración por deciles y distribución de probabilidades. AP positiva se compara con prevalencia. Los contrastes descriptivos de familias excluyen una familia y renormalizan las restantes, según una regla fijada en el plan; no son candidatas ni se usan para seleccionar el ensemble.

Se conservan nuevos (ANTIG≤3), medios (3<ANTIG≤12), antiguos (>12), EDAD=80/otras, seis cruces y pico/no pico (28938.672875, atol=1e-6 y rtol=0). Para cada grupo se guardan tamaños, clases, prevalencia, AUC y pérdidas. Los IC percentiles del 95 % emplean 500 réplicas estratificadas, semilla 428004+índice del segmento y mínimo 30 casos de cada clase. Son condicionales a modelos, probabilidades y prevalencia; no incluyen variación de entrenamiento o selección. Las poblaciones se solapan y sus deltas no suman al global.

Las comparaciones OOF distinguen media CV de AUC agrupado y el mayor tamaño del entrenamiento local frente a cada fold. Variación muestral, composición/distribución y optimismo de selección pueden contribuir a las diferencias, sin identificarlas causalmente. El holdout fue consultado históricamente y el primer EDA examinó todo el train original: la evaluación no es completamente independiente del proceso de investigación.

## Persistencia y recuperación

`00_resultados/EVAL_SUB004_<UTC>/` conserva configuración/plan congelados, modelos locales, preprocesadores, comprobantes, predicciones locales, métricas, bootstrap, gráficos y cierre documentado. SUB_004 conserva modelos definitivos, configuración, datos de procedencia, controles, predicciones individuales locales, CSV y manifiesto. Datos, modelos y predicciones por observación están excluidos de Git; se versionan agregados, documentación, configuraciones y manifiestos.

Cada componente tiene un comprobante ligado a configuración, ámbito e IDs de entrenamiento, con huellas de modelos y transformadores. Se recuperan ajustes completos solo tras verificar sus archivos; un ajuste interrumpido antes del comprobante debe reiniciarse. Los modelos locales nunca se usan como definitivos. El notebook recupera resultados completos al repetirse, sin repetir la evaluación para tomar decisiones.

La recarga reproduce probabilidades con tolerancia histórica: exacta para boosters y hasta 1e-7 para MLP; el CSV reproduce la fórmula en float64 a 1e-15. Se comprueban columnas `ID,RECARGA`, filas, IDs, orden oficial, dominio, precisión y SHA-256. Las submissions anteriores se conservan byte a byte. No se ejecuta Kaggle CLI ni existe una operación automática de envío en estos módulos.

Los resultados y conclusiones se encuentran en [02_conclusiones_evaluacion.md](02_conclusiones_evaluacion.md), y la preparación final en [SUB_004](../99_Submissions/SUB_004/README.md). Las conclusiones contienen la interpretación, poblaciones y limitaciones de la ejecución verificada. El cierre local previo al reajuste se conserva inmutable por separado.

## Envío confirmado

Kaggle confirmó SUB_004 con estado COMPLETE y score público **0.920** (ref. **59184470**), enviado el 30/11/2026 a las 20:48 de Lima. El notebook es un registro de preparación anterior al envío; para consultar el estado vigente se utiliza el [manifiesto de SUB_004](../99_Submissions/SUB_004/manifiesto.json), sin reejecutar ajustes o preparación. El CSV y todos los modelos conservan sus huellas originales.
