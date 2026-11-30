# Fase 11 — Reoptimización selectiva de modelos

**Estado: notebook 01 ejecutado y revisado.** Se completó la búsqueda cerrada sobre las representaciones elegidas en la fase 10. La fase de feature engineering queda cerrada para el concurso y se omite la ablación por bajo retorno esperado. La ejecución `REOPT_20261130_223718_022588` completó 145 ajustes y 46 mezclas, sin fallos registrados. Su invocación de entrenamiento duró 1665.6 segundos (27.8 minutos).

## Recuperación de la ejecución

Abrir [01_reoptimizacion_finalistas.ipynb](notebooks/01_reoptimizacion_finalistas.ipynb) con la `.venv` existente para revisar las salidas y las [conclusiones completas](02_conclusiones_reoptimizacion.md). Por defecto se recupera la ejecución existente y se verifica su integridad. No se ejecuta otro notebook, ni se hace commit o push automáticamente.

`RUN_ID=None` y `CREAR_NUEVA_EJECUCION=False` crean la primera ejecución o recuperan la última `REOPT_*`. Un `RUN_ID` permite fijar una ejecución concreta. Mantener `CREAR_NUEVA_EJECUCION=False` para recuperar o reanudar; cambiarlo a `True` implica repetir el experimento. Una discrepancia de integridad detiene la ejecución y requiere investigación, sin descartar resultados silenciosamente.

El entrenamiento persiste comprobantes por selector y fold. Si se interrumpe, se registra el fallo en el manifiesto y se reutilizan los ajustes completos y verificados. Un ajuste interrumpido antes de producir su comprobante debe repetirse; el presupuesto cuenta 145 ajustes completos, no garantiza cero trabajo perdido ante interrupciones. Si falta únicamente análisis o auditoría, se completan sin reentrenar.

## Resultados y continuidad

| Resultado | AUC CV | Delta local | Folds favorables |
|---|---:|---:|---:|
| Mejor individual: CAT_R05_F04_F06, rsm=0.8 | 0.919841190 | +0.000043947 | 3/5 |
| Mejor mezcla: CAT F04+F06 histórico + MLP dropout 0.20 F03+F07 | **0.920036873** | +0.000038409 | 4/5 |
| Reserva: mismo CAT + MLP decay 0.001 F03+F07 | 0.920033269 | +0.000034806 | 4/5 |

El máximo mezclado tiene Log Loss **0.258013148** y Brier **0.074055014**, ambos menores que su equivalente, el máximo histórico **0.919998464**. Frente al provisional gana +0.000116157 y cuatro folds. La mejora local es pequeña: ninguna mezcla cumple simultáneamente delta >0.00005 y cuatro folds frente a su equivalente. La regla es descriptiva y no invalida las candidatas.

La señal más favorable corresponde a regularización de MLP F03+F07; CatBoost conserva el liderazgo absoluto, pero las variantes del booster aportan mejoras débiles. Se registra el máximo como candidata experimental principal, con decay como reserva y CAT F06/F04+F06 históricos como controles. CAT F06 + dropout F03+F07 mejora al provisional en cinco folds y tiene menores pérdidas, aunque queda ligeramente bajo el máximo histórico.

Los segmentos matizan la ganancia: nuevos agregado casi no cambia y edad 80 × nuevos empeora frente al máximo histórico. La revisión recomienda cerrar esta ronda sin otra búsqueda local, preservando históricos competitivos. Una comparación acotada posterior de componentes queda pendiente de autorización; no se combinaron dos componentes reoptimizados, no se optimizaron pesos y no se modificó SUB_003.

Se recargaron 115 modelos externos, con diferencia máxima **0.0**. La revisión confirmó huellas y recalculó métricas/deltas de 23 variantes y 46 mezclas desde OOF, sin reentrenar. La sección 9 y la salida documental del notebook se actualizaron editorialmente; el manifiesto de análisis registra la huella anterior y posterior sin alterar artefactos experimentales.

## Hipótesis y diseño cerrado

La representación puede modificar la capacidad o regularización conveniente. Se prueban cambios independientes de un parámetro, siempre desde el original, sin acumularlos entre variantes.

| Familia | Representaciones | Variantes respecto al histórico | Configuraciones |
|---|---|---|---:|
| CatBoost | F06; F04+F06 | R01 depth=5; R02 depth=7; R03 iterations=900; R04 l2_leaf_reg=10; R05 rsm=0.8 | 10 |
| XGBoost paralelo | F04 | R01 max_depth=5; R02 max_depth=7; R03 reg_lambda=20; R04 colsample_bynode=1.0 | 4 |
| LightGBM | F06 | R01 num_leaves=20; R02 num_leaves=48; R03 min_child_samples=200 | 3 |
| MLP_S | F03+F07; F06+F07, adición | R01 weight_decay=0.001; R02 dropout=0.20; R03 learning_rate=0.0005 | 6 |

Los IDs añaden la representación al código de variante, por ejemplo `CAT_R01_F04_F06` o `MLPS_R03_F03_F07`. Se mantienen los 14 predictores originales y las fórmulas de `10_Feature_engineering/soporte/feature_engineering.py`. Tamaños: F06=19, F04=18, F04+F06=23, F03+F07=28 y F06+F07=25.

Presupuesto: **23 configuraciones, 115 ajustes externos y 30 selectores neuronales = 145 ajustes**. Los 115 externos comprenden 85 boosters y 30 reajustes neuronales. Las referencias históricas se reutilizan sin entrenamiento.

## Fuentes y comparabilidad

- Observaciones: únicamente `00_data/split_80_20/train.csv`, 117 043 filas de desarrollo. Se verifica su SHA-256. `test.csv` es el holdout local y `val.csv` el test de Kaggle; ninguno se carga.
- Parámetros completos de los tres boosters: selecciones de la fase 07, recuperadas por las funciones históricas de fase 08 y verificadas contra fase 10. CatBoost mantiene CPU, Plain y SymmetricTree; XGBoost conserva 300 rondas y cinco árboles paralelos en CUDA; LightGBM mantiene CPU determinista.
- MLP: configuración exacta de fase 08, 64 → 32, ReLU, dropout histórico 0.10 entre capas ocultas, AdamW, LR 0.001, decay 0.0001, batch 512, máximo 150 y paciencia 15; cada variante cambia solo el parámetro autorizado. Se reutilizan las funciones históricas en una instancia de módulo aislada por configuración, sin mutar el módulo original ni sus archivos.
- OOF y parámetros FE: `FE_SCREEN_20261130_185545_376826`, `FE_BLEND_COMPONENTES_20261130_211947_671969` y `FE_COMBINACION_20261130_215335_671010`. Se verifican manifiestos, huellas y alineación por fila, ID, etiqueta y fold.

| Referencia individual | AUC CV |
|---|---:|
| CAT_07 F06 | 0.919749611 |
| CAT F04+F06 | 0.919797243 |
| XGBP_06 F04 | 0.919644163 |
| LGB_06 F06 | 0.919377090 |
| MLP F03+F07 adición | 0.917510976 |
| MLP F06+F07 adición | 0.917764721 |

Referencias globales congeladas: anterior al FE **0.918987914**; provisional CAT F06 + MLP F07 adición, 85/15, **0.919920716528**; máximo observado CAT F04+F06 + MLP F03+F07, **0.919998464**. SUB_003 y el baseline operativo permanecen intactos.

Se recuperan los cinco folds externos históricos y las subdivisiones internas archivadas en fase 08. Semillas: selección 10000+fold y reajuste 20000+fold; partición interna 4200+fold, verificada contra los índices guardados. Las características se construyen con precisión float64 antes de las entradas neuronales float32. ID, RECARGA y fold son metadatos, no predictores.

Imputación mediana y StandardScaler se ajustan en la muestra interna A durante selección y en todo el entrenamiento externo T durante reajuste. La época se selecciona por mínimo BCE en B; después se reinicia la red y se ajusta en T ese número de épocas. La validación externa solo evalúa. Si se alcanza 150 épocas, se registra como limitación y no se amplía el máximo. No hay early stopping externo en boosters.

## Aporte al ensemble y métricas

Se calculan **46 mezclas nuevas**, sin entrenamientos adicionales ni búsqueda de pesos:

- 17 boosters reoptimizados × dos redes congeladas (MLP F07 adición y MLP F03+F07): 34.
- Seis MLP reoptimizadas × dos CAT congelados (F06 y F04+F06): 12.

Cada mezcla contiene exactamente un componente reoptimizado. Su referencia equivalente conserva ambos componentes históricos y los mismos pesos 85/15. Esas equivalencias se construyen desde OOF congeladas como referencias, sin añadir candidatas ni modelos. Se mantienen también las tres referencias globales. No se mezclan dos componentes reoptimizados ni múltiples boosters.

Se guardan AUC CV medio, DE muestral, mínimo/máximo, AUC OOF agrupado, Log Loss y Brier OOF; métricas por fold, AUC de ajuste y brecha, tiempo de ajuste/inferencia, épocas y convergencia. El AUC de ajuste usa todo el entrenamiento externo, con dropout desactivado. Los rankings individual y ensemble están separados. Los deltas frente a representaciones idénticas aíslan el cambio de hiperparámetro de la mejora histórica por FE.

Se marca como prometedora descriptivamente una mejora **>0.00005 y presente en al menos cuatro folds**, sin tratarla como significación estadística o criterio obligatorio. Las pérdidas, costo, poblaciones y contribución al blending informan la interpretación; no se elige solo por AUC individual. Se conservan los históricos cuando la mejora no sea convincente. Toda selección ocurre sobre desarrollo reutilizado y no constituye validación anidada del proceso completo.

Los diagnósticos incluyen los máximos individuales por representación, los tres mejores ensembles, el mejor por algoritmo del componente modificado y las referencias. Se mantienen las 12 máscaras históricas (global, antigüedad, edad y seis cruces), más pico/no pico. Nuevos: ANTIG≤3; medios: 3<ANTIG≤12; antiguos: ANTIG>12; edad: EDAD=80. Pico: segundos previos cercanos a 28938.672875, atol=1e-6 y rtol=0. Se informan tamaños, positivos, negativos, prevalencia, AUC y pérdidas, registrando métricas no definidas según la función común. La descomposición dentro/entre poblaciones se reserva para los tres máximos mezclados y referencias.

## Persistencia y revisión

`soporte/reoptimizacion.py` y `soporte/analisis_reoptimizacion.py` son dependencias funcionales del notebook. No hay scripts adicionales de lanzamiento o reporte. La ejecución guardó los siguientes artefactos en `00_resultados/REOPT_20261130_223718_022588/`:

```text
00_resultados/REOPT_<UTC>/
|-- configuraciones.json              # Esquemas y parámetros completos por candidata
|-- particiones.npz                    # Externas e internas
|-- manifiesto_entrenamiento.json      # Fuentes, código, versiones, fallos y comprobantes
|-- manifiesto_analisis.json            # Integridad de análisis y fuente del notebook
|-- comparacion_general.csv            # Ranking individual
|-- metricas_ensembles.csv             # Ranking de 46 mezclas y contrastes
|-- metricas_*.csv                     # Folds, deltas, entrenamiento, poblaciones y recarga
|-- predicciones_oof.csv               # Metadatos y 23 vectores OOF
|-- predicciones_ensembles.csv         # Metadatos y 46 mezclas
|-- predicciones_referencias.csv       # Referencias congeladas y equivalentes
|-- historiales_neuronales.csv
|-- graficos/                         # Cinco figuras de comparación/diagnóstico
`-- modelos/<ID>/fold_<N>/             # Modelo, parámetros, escaladores, historiales y recibos
```

La auditoría verifica particiones, muestras elegibles, épocas por mínimo BCE, medias de escaladores y reproducción de los 115 modelos externos. Las mezclas y métricas se recalculan desde OOF. Los comprobantes de selector y fold permiten reanudación e integridad; son dependencias de recuperación. Modelos, transformadores, arrays, OOF e historiales por época permanecen locales, excluidos de Git. Se versionan código, notebook sin salidas mediante el filtro del repositorio, tablas agregadas, gráficos, configuraciones y manifiestos.

CUDA existente para XGBoost y MLP; CPU con cuatro hilos para CatBoost y LightGBM. Si CUDA no está disponible se detiene, preservando comparabilidad. No se instalan bibliotecas ni se repiten benchmarks. La ejecución manual fue completada y sus resultados revisados; no se repitieron ajustes durante la interpretación.

## Cierre de la ronda

Las nueve preguntas se responden en el documento de conclusiones. Se recomienda cerrar el tuning local y conservar un conjunto reducido de componentes nuevos e históricos para una futura comparación autorizada. No se entrenará esa ronda, no se optimizarán pesos, no habrá submissions ni se iniciará otro notebook sin autorización.
