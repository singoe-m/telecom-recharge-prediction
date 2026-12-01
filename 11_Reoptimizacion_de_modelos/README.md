# Fase 11 — Reoptimización selectiva de modelos

**Estado: notebooks 01–03 ejecutados y revisados; optimización cerrada.** Se completó la búsqueda cerrada sobre las representaciones elegidas en la fase 10. La fase de feature engineering queda cerrada para el concurso y se omite la ablación por bajo retorno esperado. La ejecución `REOPT_20261130_223718_022588` completó 145 ajustes y 46 mezclas, sin fallos registrados. Su invocación de entrenamiento duró 1665.6 segundos (27.8 minutos).

## Recuperación de la ejecución

Abrir [01_reoptimizacion_finalistas.ipynb](notebooks/01_reoptimizacion_finalistas.ipynb) con la `.venv` existente para revisar las salidas y las [conclusiones completas](02_conclusiones_reoptimizacion.md). Por defecto se recupera la ejecución existente y se verifica su integridad. No se ejecuta otro notebook, ni se hace commit o push automáticamente.

`RUN_ID=None` y `CREAR_NUEVA_EJECUCION=False` crean la primera ejecución o recuperan la última `REOPT_*`. Un `RUN_ID` permite fijar una ejecución concreta. Mantener `CREAR_NUEVA_EJECUCION=False` para recuperar o reanudar; cambiarlo a `True` implica repetir el experimento. Una discrepancia de integridad detiene la ejecución y requiere investigación, sin descartar resultados silenciosamente.

El entrenamiento persiste comprobantes por selector y fold. Si se interrumpe, se registra el fallo en el manifiesto y se reutilizan los ajustes completos y verificados. Un ajuste interrumpido antes de producir su comprobante debe repetirse; el presupuesto cuenta 145 ajustes completos, no garantiza cero trabajo perdido ante interrupciones. Si falta únicamente análisis o auditoría, se completan sin reentrenar.

## Resultados del notebook 01 y continuidad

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

## Notebook 02 — ensemble multibooster, ejecutado y revisado

La reoptimización de hiperparámetros permanece **cerrada**. El [notebook 02](notebooks/02_ensemble_multibooster.ipynb) y las [conclusiones 03](03_conclusiones_ensemble_multibooster.md) se completaron y revisaron en `MULTIBOOST_20261130_233446_008946` (30/11/2026, 18:34, Lima). Se evaluaron 19 estructuras arbóreas y 76 horizontales, con cero entrenamientos, cargas de modelos o inferencias. La auditoría independiente pasó para los 109 vectores guardados; se preservaron las nueve horizontales históricas reutilizadas.

El máximo es **C4+X1+L1 con N4**, AUC CV **0.920310858514**, AUC OOF **0.920281904344**, Log Loss **0.257509236061** y Brier **0.073905426080**. Mejora al máximo de reoptimización en **0.000273985426 y cuatro folds**. C4+X1+L1 sin red obtiene 0.920152865; añadir N4 aporta +0.000157993 y cinco folds. Las 76 comparaciones horizontales mejoran sus bloques arbóreos en cinco folds; añadir LightGBM a CAT+XGB también mejora todas las comparaciones correspondientes en cuatro folds.

Las opciones compactas quedan muy cerca: **C3+X1+L1 con N4**, cinco componentes, obtiene **0.920292904** y las menores pérdidas de las 76 horizontales; **C1+X1+L1 con N1**, cuatro componentes, obtiene **0.920284946**. Se propone conservar estas dos y el máximo como conjunto reducido para una futura optimización de pesos. No se adopta automáticamente la estructura de siete componentes. N3 puede omitirse del conjunto activo y C2 de las variantes compactas, sin descartar definitivamente su utilidad.

La diversidad recupera edad 80 × nuevos, pero no mejora uniformemente nuevos y pico. Las correlaciones altas no impiden el aporte observado, ni prueban independencia. Los resultados se seleccionan sobre OOF reutilizadas, sin evaluación independiente. La siguiente optimización sigue pendiente de autorización; SUB_003 permanece intacta.

| Alias | Componente congelado |
|---|---|
| C1 | CAT F04+F06, parámetros históricos |
| C2 | CAT F04+F06, rsm=0.8 |
| C3 | CAT F06, parámetros históricos |
| X1 | XGBP F04, parámetros históricos |
| L1 | LGB F06, num_leaves=20 |
| N1 | MLP F03+F07, dropout=0.20 |
| N2 | MLP F03+F07, weight_decay=0.001 |
| N3 | MLP F03+F07, parámetros históricos |

Se construyen **C4=(C1+C2+C3)/3** y **N4=(N1+N2)/2**. Son promedios de variantes, no de semillas independientes. Cada C1–C4 participa sola, con X1, con L1 y con X1+L1. Se añaden X1, L1 y X1+L1: **19 configuraciones arbóreas**. Se mezclan con N1–N4 mediante **85 % árboles + 15 % red**, para **76 horizontales**, incluyendo nueve referencias previamente evaluadas y reutilizadas.

La igualdad arbórea se aplica por familia. En C4+X1+L1, CatBoost recibe 1/3 del bloque y cada variante C1/C2/C3 recibe 1/9; en la mezcla horizontal esos pesos se multiplican por 0.85. N4 distribuye el 0.15 entre N1/N2, 0.075 cada una. Así no se aumenta el peso de CatBoost por disponer de más variantes. Se guardan pesos efectivos no negativos, de suma uno, y cantidad de configuraciones individuales necesarias. El número de modelos cuenta componentes distintos, no folds; el máximo autorizado contiene siete componentes originales, sin entrenar ninguno en este notebook.

Las fuentes predictivas son exclusivamente OOF congeladas de `FE_SCREEN_20261130_185545_376826`, `FE_BLEND_COMPONENTES_20261130_211947_671969`, `FE_COMBINACION_20261130_215335_671010` y `REOPT_20261130_223718_022588`. Se verifican manifiestos, huellas de las tablas utilizadas, parámetros y esquemas registrados, fila, ID, RECARGA y fold. Las OOF diagnósticas de fase 05 y las particiones archivadas de fase 11 confirman los cinco folds históricos. No se llama a lectores de entrenamiento, funciones de features o módulos de ajuste.

La referencia principal es **C1 85 % + N1 15 %**, AUC CV **0.920036873088**, junto con las tres referencias históricas: anterior al FE 0.918987914, provisional FE 0.919920716528 y máximo de familias 0.919998463691. Se mantienen sus probabilidades y métricas originales. Las combinaciones idénticas comparten resultados, con procedencia explícita; el control final verifica independientemente las métricas.

Para recuperar la máscara histórica del pico se lee solo **ID, RECARGA y SEGUNDOS_TRAFICO_ANTERIOR** del desarrollo `train.csv`, con huella y alineación verificadas. Es una entrada exclusivamente diagnóstica, no predictiva: no se construyen features ni se ajusta ninguna transformación. Nuevos, medios, antiguos y edad se recuperan de los metadatos OOF; pico/no pico usa 28938.672875, atol=1e-6, rtol=0. No se accede al holdout ni al test de Kaggle.

Los árboles se comparan con su mejor componente individual y el máximo histórico. Cada horizontal compara con su bloque arbóreo sin red, el mismo CatBoost con la misma red y el máximo histórico. Para X1, L1 y X1+L1, sin CatBoost, el control es **C1 con la misma red**, marcado como referencia común. Se contrastan además promedios intrafamilia y L1 añadido a CAT+XGB. Al añadir familias con pesos iguales se reduce proporcionalmente el peso de las anteriores; el delta no es causal.

Se calculan AUC CV medio, DE muestral, AUC por fold, AUC OOF, Log Loss, Brier, deltas pareados y folds favorables. Los rankings arbóreo y horizontal se mantienen separados. Hay cuatro matrices de correlación (Pearson/Spearman de probabilidades/residuos) sobre los ocho componentes originales. Una correlación baja no demuestra utilidad; las mezclas congeladas aportan la evidencia incremental. No se descartan definitivamente componentes por perder con peso igualitario.

El diagnóstico cubre los tres máximos horizontales, máximos por composición extra arbórea, tres máximos arbóreos, componentes arbóreos originales y cuatro referencias, sin duplicados. Se evalúan las 12 máscaras históricas y pico/no pico, tamaños, positivos, negativos, prevalencia, pérdidas y descomposición del AUC dentro/entre grupos. Los segmentos se solapan y las métricas locales no se suman al delta global.

La ejecución guardó `00_resultados/MULTIBOOST_20261130_233446_008946/` con `configuraciones.json`, `procedencia_oof.json`, `predicciones_oof.csv`, `comparacion_general.csv` (76 horizontales), `metricas_ranking_arboles.csv`, métricas completas/por fold, contrastes, pesos, correlaciones, poblaciones, descomposición y `manifiesto.json`. Se generan exactamente seis figuras: correlaciones, ranking arbóreo, heatmap 19×4, aportes incrementales, folds de finalistas y poblaciones. Las OOF individuales permanecen excluidas de Git.

La auditoría aplica un producto matricial independiente sobre los ocho componentes originales, verifica pesos y fórmulas, y recalcula con métricas de sklearn todos los resúmenes, métricas por fold y deltas. Verifica además hashes de fuentes y artefactos. No carga modelos ni invoca inferencia. La ejecución por defecto recupera el último manifiesto completo y lo audita, sin crear otra carpeta. Si se interrumpe antes de completar el manifiesto, no se usa esa carpeta como resultado terminado; como no hay entrenamientos, repetir solo recupera OOF y recalcula tablas. Un error de integridad exige revisión, no se ignora.

**Para revisar:** abrir el notebook 02 con la venv existente; sus salidas y sección 8 contienen la interpretación. El manifiesto registra los cambios editoriales sin alterar resultados experimentales. Mantener `RUN_ID=None` y `CREAR_NUEVA_EJECUCION=False` para recuperar la última ejecución; un RUN_ID permite fijarla. Las diez preguntas y el conjunto reducido de finalistas están documentados en las conclusiones 03. La selección sobre muchas OOF reutilizadas puede ser optimista, no hay evaluación independiente y no se adopta mayor complejidad por diferencias diminutas. La optimización de pesos y el siguiente notebook requieren autorización posterior. SUB_003 y el baseline operativo permanecen intactos.

## Notebook 03 — optimización definitiva de ponderaciones, ejecutado y revisado

El [notebook 03](notebooks/03_optimizacion_ponderaciones.ipynb) y las [conclusiones 04](04_conclusiones_ponderaciones.md) están ejecutados y revisados. La ejecución `PESOS_FINAL_20261201_010941_479106`, iniciada el 30/11/2026 a las 20:09 de Lima, completó 1215 vectores efectivos únicos, con auditoría PASS y sin fallos registrados. Sus dependencias funcionales son `soporte/ponderaciones.py` y `soporte/analisis_ponderaciones.py`. Se recomienda cerrar la optimización; la evaluación local todavía requiere autorización.

**Recomendación W00300:** CAT/XGB/LGB/MLP **37.5/20/20/22.5 %**, CAT por tercios y MLP por mitades. AUC CV **0.920350647439**, Log Loss **0.257417598859**, Brier **0.073874382217**; mejora **0.000039788924 y cinco folds** frente al multibooster. Sus pesos efectivos son **C1=C2=C3=1/8; X1=L1=1/5; N1=N2=9/80**. El JSON recomendado conserva representación, parámetros, artefactos y propuesta determinista de reajuste posterior.

El máximo W00428 obtiene **0.920352571200**, solo 0.000001923761 más, con 39/16/22.5/22.5 %. Máximo y recomendación tienen 12/12 vecinos medidos. W00300 se prefiere por el criterio conjunto de estabilidad, peor fold, pérdidas y simplicidad. Las internas no aportan mejora material. La alternativa Compacta W00763 obtiene **0.920323348989** con cinco componentes y pesos C3=30 %, X1=L1=22.5 %, N1=N2=12.5 %; queda ligeramente fuera de la banda global de 0.000025 y no se declara equivalencia.

LOFO conjunto selecciona Completa en las cinco omisiones y obtiene **0.920317580193**, apenas +0.000006721678 y cuatro folds frente al multibooster. Usa solo A, no las regiones refinadas, y elige 20 % neuronal en los cinco casos. La señal es pequeña y no constituye validación anidada independiente. Se recomienda congelar W00300 y conservar W00763 para una evaluación posterior autorizada, sin otra ronda de pesos.

Entradas predictivas: siete componentes C1/C2/C3/X1/L1/N1/N2 del multibooster congelado, con sus metadatos OOF y máscara de pico ya persistida. No se carga el train ni se reconstruyen features, modelos o inferencias. Se verifican SHA-256, IDs, etiquetas, folds y dominio de probabilidades. Se leen configuraciones y comprobantes JSON históricos para documentar parámetros y procedencia de artefactos, sin abrir pesos de modelos. Se conservan las cuatro referencias solicitadas y se recuperan los valores exactos iniciales de Completa/Compacta/Mínima del multibooster.

Arquitecturas: Completa = C4/X1/L1/N4; Compacta = C3/X1/L1/N4; Mínima = C1/X1/L1/N1. C4 promedia tres CAT y N4 las dos redes regularizadas. Todos los pesos son no negativos, suman uno, sin intercepto, logits o rankings. La optimización usa exclusivamente la media aritmética de cinco AUC de folds históricos; el AUC OOF agrupado se informa por separado.

### Presupuestos y búsqueda predeclarada

- **A:** simplex de cuatro familias, paso 0.10, 286 combinaciones por arquitectura más la referencia externa (17/60,17/60,17/60,3/20). Incluye extremos y ceros. Las internas se mantienen históricas.
- **B:** hasta dos regiones separadas por distancia L1 externa ≥0.30, elegidas de A. Primera ronda: transferencias entre pares de ±0.025/0.05/0.075/0.10. Segunda ronda: ±0.025/0.05 desde el mejor punto local. Se mantiene desplazamiento ≤0.10 por familia respecto al centro original. Máximo dos rondas y 150 puntos nuevos por arquitectura; no se amplía el límite si hay regiones competitivas adicionales.
- **C:** hasta dos regiones externas competitivas, con separación L1 ≥0.10. En Completa: 15 ternas CAT de paso 0.25 más el promedio uniforme; después cinco valores de b neuronal (0,0.25,0.50,0.75,1); finalmente una única revisión CAT con transferencias 0.25 desde la terna elegida. Externos congelados. En Compacta solo se revisa b; Mínima conserva internas fijas. No se evalúa un producto cartesiano externo×interno ni se repiten ciclos de coordinación.
- **D:** mejores internas congeladas. Hasta tres centros externos (mejor observado y hasta dos regiones B), con vecinos por transferencias 0.01. Una sola comprobación adicional del vecindario del mejor punto de esta revisión, siempre dentro del límite de **50 puntos nuevos por arquitectura**. No se continúa buscando si aparece otro máximo. La cobertura de vecinos del máximo final se informa explícitamente.

Los pesos y claves de deduplicación se construyen con fracciones racionales exactas; la mezcla se realiza en float64 y por lotes de 12 vectores, CPU con cuatro hilos. La caché es global por vector efectivo sobre los siete componentes y reutiliza probabilidades/métricas históricas cuando existe coincidencia. Un contexto puede figurar en varias etapas o arquitecturas sin recalcular sus métricas. Los límites B/D cuentan puntos nuevos para cada arquitectura, aunque una métrica ya exista en otra. El registro conserva etapa, contexto externo/interno y vector efectivo.

### Recomendación y diagnóstico de estabilidad

Se distinguen máximo numérico, mejor región estable, recomendación y alternativa compacta. Banda inicialmente competitiva: máximo menos 0.000025. Un vecindario se considera evaluable con cobertura ≥75 % de transferencias factibles 0.01 y al menos min(6,número factible) vecinos medidos; se mide con las internas del contexto congeladas. Las métricas calculadas en otros contextos con idéntico vector efectivo también pueden reutilizarse como vecinos.

La región estable maximiza el AUC medio de sus vecinos. Entre regiones competitivas cuya media vecina queda a ≤0.00001 de la mejor, la recomendación favorece menor deterioro del peor fold, más folds favorables, menor Log Loss/Brier y pesos simples (menor denominador común), sin vetar siete componentes. La alternativa Compacta y la Mínima se evalúan con la misma política dentro de su arquitectura. Si no hay vecindario evaluable en la banda, se muestra la brecha y se propone provisionalmente una región medida fuera de ella; no se adopta automáticamente un máximo aislado. Los umbrales son reglas prácticas, no equivalencia o significación estadística.

LOFO elige en cuatro folds y evalúa en el omitido, usando **solo los 287 puntos A predefinidos por arquitectura**, con internas históricas. Se guardan selecciones por arquitectura y una conjunta, pesos, AUC omitido, deltas y resumen del procedimiento. Los empates utilizan número de componentes, pesos y nombre de arquitectura; nunca métricas o pérdidas del fold omitido. No se usan B/C/D ni regiones elegidas con cinco folds. El resumen OOF del procedimiento combina cinco vectores de pesos potencialmente distintos. Se contrasta con los pesos elegidos globalmente, sin presentarlo como evaluación anidada independiente: los componentes y sus OOF fueron seleccionados previamente y los entrenamientos externos se solapan.

### Persistencia, recuperación y ejecución manual

La ejecución guardó `00_resultados/PESOS_FINAL_20261201_010941_479106/` con protocolo, registro completo de configuraciones efectivas y consultas, pesos externos/internos/efectivos, métricas agregadas/por fold, estabilidad, presupuesto, LOFO, finalistas, poblaciones, descomposición por antigüedad y manifiesto. Las OOF de finalistas y del diagnóstico LOFO permanecen locales y excluidas de Git. Se generan siete figuras: distribución de AUC, peso neuronal, relaciones entre boosters, sensibilidad local, folds de finalistas, máximo/robusta y variación LOFO.

El JSON `configuracion_final_recomendada.json` describe la jerarquía y vector racional exacto, parámetros completos, features/modalidad F07 y artefactos de cada componente. Los componentes con peso cero quedan señalados como inactivos. Incluye una **propuesta determinista para un reajuste posterior**, sin ejecutarlo: para cada red, mediana de las cinco épocas seleccionadas internamente en su experimento histórico y semilla histórica de reajuste del fold 1. Los parámetros y semillas quedan explícitos; no se seleccionan usando el holdout. La política se podrá revisar antes de autorizar cualquier reajuste final.

`estado_busqueda.json` es un comprobante funcional: recupera caché y etapas completas. Una interrupción dentro de una etapa puede repetir trabajo parcial de mezclas al reanudar, sin ampliar el espacio autorizado. Cambiar protocolo, fuentes o módulos provoca un error de integridad. La auditoría independiente verifica fórmulas jerárquicas/efectivas, límites, métricas de finalistas y selección LOFO sobre A. No repite ajustes de modelos.

**Para revisar:** abrir el notebook 03 con la venv; las salidas guardadas, sección 9 y conclusiones 04 incluyen la interpretación. El manifiesto registra la edición documental, conservando resultados y JSON final. Puede requerir varios minutos para ordenar y evaluar las probabilidades, aunque no entrene. `RUN_ID=None` y `CREAR_NUEVA_EJECUCION=False` crean la primera ejecución o recuperan/reanudan la última. Mantener False para recuperar y un RUN_ID permite fijar una carpeta. Las diez conclusiones y el JSON fueron revisados; la evaluación local requiere autorización posterior.

La búsqueda y auditoría están completadas. La revisión no amplió configuraciones ni ejecutó otra búsqueda. No hay nuevas instalaciones, entrenamientos, inferencias, features, stacking, especialistas, acceso al holdout/test de Kaggle o submissions. No se hace commit/push automáticamente ni se sustituye el baseline operativo.

## Continuidad: evaluación final autorizada

La [fase 12](../12_Evaluacion_final/README.md) ejecutó posteriormente la evaluación congelada de W00300 y preparó SUB_004, con AUC local 0.925073841319. Se completaron los 14 ajustes autorizados, sin búsquedas o cambios basados en el holdout. Las conclusiones de fase 11 y la configuración original permanecen como evidencia histórica; SUB_004 está pendiente de envío y no reemplaza automáticamente el baseline operativo.

SUB_004 fue enviada posteriormente con autorización explícita y Kaggle confirmó COMPLETE, puntaje público 0.920 y referencia 59184470. No se alteraron las conclusiones OOF ni las ponderaciones tras consultar el leaderboard.
