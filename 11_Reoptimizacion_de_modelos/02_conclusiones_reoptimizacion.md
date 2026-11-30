# Conclusiones — reoptimización selectiva

**Estado: ejecución completada y revisada.** La ejecución `REOPT_20261130_223718_022588` comenzó el 30/11/2026 a las 17:37, hora de Lima. Completó las **23 configuraciones, 115 ajustes externos y 30 selecciones neuronales internas** previstas: 145 ajustes completos y **46 mezclas 85/15**, cada una con un solo componente reoptimizado. La invocación de entrenamiento registró **1665.6 segundos, aproximadamente 27.8 minutos**; no representa el tiempo total de análisis y revisión.

## Integridad y alcance

Se utilizaron exclusivamente las 117 043 filas de desarrollo, cinco folds externos y subdivisiones internas históricos. Se mantuvieron características, semillas, precisión de construcción, preprocesamiento aislado y procedimiento de selección por BCE interna seguido de reajuste externo desde cero. Cada variante cambió independientemente un único hiperparámetro desde el histórico. No hubo fallos registrados, instalaciones, ampliaciones, consultas al holdout/test de Kaggle, cambios de pesos o submissions.

La auditoría guardada recargó **115 modelos externos**, todos PASS y con diferencia máxima **0.0** en sus probabilidades. La revisión comprobó hashes de fuentes, código y artefactos, la fuente del notebook y la ausencia de errores en sus nueve celdas ejecutadas. Se recalcularon desde las OOF persistidas AUC CV, DE muestral, AUC agrupado, Log Loss, Brier y deltas pareados/folds favorables de las 23 variantes y 46 mezclas: coincidencia dentro de 1e-12. No se reentrenaron modelos durante la revisión.

## 1. Resultados individuales

El delta usa el mismo algoritmo y **las mismas características con hiperparámetros históricos**. No incluye la ganancia anterior por feature engineering. Menores Log Loss y Brier son favorables.

| Variante | AUC CV | Delta vs idénticas features | Folds mejora | Delta Log Loss | Delta Brier |
|---|---|---|---|---|---|
| CAT_R05_F04_F06 | 0.919841190 | +0.000043947 | 3/5 | +0.000024711 | +0.000012076 |
| CAT_R04_F04_F06 | 0.919832336 | +0.000035093 | 3/5 | +0.000002755 | +0.000038960 |
| CAT_R04_F06 | 0.919776626 | +0.000027015 | 3/5 | -0.000093426 | -0.000039937 |
| CAT_R01_F06 | 0.919753134 | +0.000003523 | 3/5 | +0.000225459 | +0.000049551 |
| CAT_R05_F06 | 0.919744076 | -0.000005535 | 3/5 | +0.000074885 | +0.000022345 |
| CAT_R01_F04_F06 | 0.919688236 | -0.000109008 | 1/5 | +0.000255335 | +0.000069212 |
| XGBP_R01_F04 | 0.919667543 | +0.000023379 | 2/5 | +0.000184398 | +0.000042063 |
| CAT_R02_F04_F06 | 0.919666437 | -0.000130807 | 1/5 | +0.000104758 | +0.000045194 |
| XGBP_R03_F04 | 0.919665440 | +0.000021276 | 2/5 | +0.000076443 | +0.000035614 |
| LGB_R01_F06 | 0.919577884 | +0.000200794 | 3/5 | +0.000021884 | +0.000023838 |
| CAT_R02_F06 | 0.919549349 | -0.000200262 | 1/5 | +0.000292480 | +0.000083592 |
| XGBP_R04_F04 | 0.919546913 | -0.000097251 | 2/5 | +0.000244918 | +0.000092984 |
| CAT_R03_F04_F06 | 0.919508087 | -0.000289156 | 0/5 | +0.000389253 | +0.000140183 |
| CAT_R03_F06 | 0.919333679 | -0.000415933 | 0/5 | +0.000422829 | +0.000125272 |
| XGBP_R02_F04 | 0.919299510 | -0.000344653 | 0/5 | +0.000373546 | +0.000104609 |
| LGB_R03_F06 | 0.919180247 | -0.000196843 | 1/5 | +0.000214924 | +0.000069449 |
| LGB_R02_F06 | 0.918846418 | -0.000530672 | 0/5 | +0.000464133 | +0.000133783 |
| MLPS_R02_F06_F07 | 0.917991347 | +0.000226626 | 3/5 | +0.000020234 | +0.000060970 |
| MLPS_R02_F03_F07 | 0.917921292 | +0.000410315 | 4/5 | -0.000902041 | -0.000214665 |
| MLPS_R01_F03_F07 | 0.917856012 | +0.000345035 | 4/5 | -0.000564028 | -0.000129577 |
| MLPS_R01_F06_F07 | 0.917835921 | +0.000071200 | 3/5 | -0.000217229 | -0.000017429 |
| MLPS_R03_F03_F07 | 0.917666467 | +0.000155490 | 4/5 | -0.000733938 | -0.000181418 |
| MLPS_R03_F06_F07 | 0.917574943 | -0.000189778 | 2/5 | +0.000026609 | +0.000002884 |

**Observaciones:** el mejor AUC individual corresponde a **CAT_R05_F04_F06**, con `rsm=0.8`: **0.919841190393**, DE **0.002940547**, AUC OOF **0.919808948910**, Log Loss **0.258533393** y Brier **0.074219476**. Mejora su referencia por solo +0.000043947 y tres folds, con pérdidas algo mayores. No desplaza de forma convincente a CAT F04+F06 histórico.

En CAT F06, `l2_leaf_reg=10` obtiene el máximo de esa representación (**0.919776626**), con +0.000027015, tres folds y menores pérdidas. F04+F06 prefiere numéricamente `rsm=0.8`; por tanto cambia la configuración preferida entre representaciones en esta rejilla, sin que ello establezca óptimos ni una interacción formal representación-hiperparámetro. Se mantienen ambos CAT históricos como controles competitivos.

XGBoost profundidad 5 mejora apenas +0.000023379, solo dos folds y con mayores pérdidas. LightGBM con 20 hojas obtiene +0.000200794 y reduce la brecha, pero gana tres folds y eleva ligeramente las pérdidas. Es la mayor mejora incremental individual entre los boosters, aunque CatBoost conserva el mayor AUC absoluto.

Las tres variantes de MLP F03+F07 cumplen la referencia descriptiva de **delta >0.00005 y ≥4 folds**. Dropout 0.20 destaca: **+0.000410315**, cuatro folds, Log Loss −0.000902041 y Brier −0.000214665. Weight decay 0.001 mejora +0.000345035 y cuatro folds. Reducir LR a 0.0005 mejora individualmente +0.000155490, pero requiere más épocas y no mejora su contribución al ensemble.

MLP F06+F07 con dropout 0.20 obtiene el máximo neuronal individual (**0.917991347**), +0.000226626 y tres folds, con pérdidas ligeramente mayores. No es la red del mejor ensemble. La variante de menor LR empeora esa representación. La regularización funciona de manera diferente según la representación y el criterio evaluado.

## 2. Aporte al ensemble y máximos

Se conservan 85 % del booster y 15 % de la red. Cada delta local usa su mezcla equivalente con ambos componentes históricos, evitando atribuir al tuning ganancias previas del FE. Ninguna de las 46 mezclas cumple simultáneamente delta local >0.00005 y cuatro folds favorables; no es un veto automático.

| Mezcla | AUC CV | Log Loss OOF | Brier OOF | Delta vs equivalente | Folds mejora |
|---|---|---|---|---|---|
| ENS__CAT_F04_F06__MLPS_R02_F03_F07 | 0.920036873 | 0.258013148 | 0.074055014 | +0.000038409 | 4/5 |
| ENS__CAT_F04_F06__MLPS_R01_F03_F07 | 0.920033269 | 0.258011254 | 0.074058843 | +0.000034806 | 4/5 |
| ENS__CAT_R05_F04_F06__MLPS_F03_F07 | 0.920031286 | 0.258102126 | 0.074081080 | +0.000032823 | 3/5 |
| ENS__CAT_R04_F04_F06__MLPS_F03_F07 | 0.919998668 | 0.258111370 | 0.074111391 | +0.000000205 | 2/5 |
| ENS__CAT_07_F06__MLPS_R02_F03_F07 | 0.919994330 | 0.257956103 | 0.074033248 | +0.000031570 | 4/5 |

El máximo actualizado es **CAT F04+F06 histórico + MLP F03+F07 con dropout 0.20**, sin reoptimizar el booster:

- AUC CV: **0.920036873088**, DE **0.002844**, AUC OOF agrupado **0.920006439895**.
- Log Loss **0.258013147521** y Brier **0.074055014071**.
- Frente al máximo histórico 0.919998463691: **+0.000038409397**, en cuatro folds; Log Loss −0.000061631 y Brier −0.000016376.
- Deltas por fold: **+0.000068108, +0.000062361, −0.000089936, +0.000045479 y +0.000106035**.
- Frente al provisional 0.919920716528: **+0.000116156560**, cuatro folds. Frente al global anterior al FE: +0.001048959402, cinco folds. Estas dos diferencias incorporan mejoras de etapas previas.

Weight decay 0.001 con el mismo CAT queda a **0.000003604** del máximo, también gana cuatro folds frente al histórico y tiene Log Loss ligeramente menor, con Brier ligeramente mayor. No existe evidencia para interpretar esa distancia como superioridad firme del dropout.

CAT_R05 F04+F06 con MLP F03+F07 histórica es tercero, **0.920031286**, pero gana solo tres folds frente a su equivalente y aumenta ambas pérdidas. El mejor booster individual no produce el mejor ensemble de esta fase.

LightGBM R01 recibe el mayor aporte incremental al ensemble frente a sus equivalentes: **+0.000151011** con MLP F03+F07 y **+0.000147844** con MLP F07, ambos en tres folds. Su máximo absoluto, **0.919875336**, sigue por debajo del provisional. Mayor mejora marginal no equivale a mejor solución global.

La alternativa **CAT F06 histórico + MLP F03+F07 dropout 0.20** obtiene **0.919994330**, Log Loss **0.257956103** y Brier **0.074033248**. Mejora al provisional en los cinco folds, pero queda −0.000004134 bajo el máximo histórico y gana solo dos folds frente a él. Es una alternativa compacta con menores pérdidas, no el máximo de AUC.

## 3. Poblaciones y límites de la mejora

Los deltas siguientes corresponden al nuevo máximo frente a **CAT F04+F06 + MLP F03+F07 históricos**. Son AUC OOF agrupados por segmento, distintos de las medias CV globales.

| Segmento | n | Positivos | Negativos | Prevalencia | AUC OOF | Delta vs máximo histórico |
|---|---|---|---|---|---|---|
| Global | 117043 | 91513 | 25530 | 78.1875% | 0.920006440 | +0.000037772 |
| Nuevos | 52602 | 49526 | 3076 | 94.1523% | 0.816637560 | +0.000001628 |
| Medios | 28470 | 14690 | 13780 | 51.5982% | 0.914787310 | +0.000124627 |
| Antiguos | 35971 | 27297 | 8674 | 75.8861% | 0.889693865 | -0.000014284 |
| EDAD=80 | 35296 | 26744 | 8552 | 75.7706% | 0.924632230 | -0.000017388 |
| Otras edades | 81747 | 64769 | 16978 | 79.2310% | 0.917490096 | +0.000065639 |
| EDAD=80 | Nuevos | 16292 | 15199 | 1093 | 93.2912% | 0.836646871 | -0.000373935 |
| EDAD=80 | Medios | 9605 | 4693 | 4912 | 48.8600% | 0.916555346 | +0.000090621 |
| EDAD=80 | Antiguos | 9399 | 6852 | 2547 | 72.9014% | 0.890799868 | +0.000076381 |
| Otras edades | Nuevos | 36310 | 34327 | 1983 | 94.5387% | 0.805074812 | +0.000189407 |
| Otras edades | Medios | 18865 | 9997 | 8868 | 52.9923% | 0.913581325 | +0.000143345 |
| Otras edades | Antiguos | 26572 | 20445 | 6127 | 76.9419% | 0.888829174 | -0.000041128 |
| Pico llamadas anteriores | 49225 | 47532 | 1693 | 96.5607% | 0.702449288 | -0.000066856 |
| Fuera del pico | 67818 | 43981 | 23837 | 64.8515% | 0.907199455 | +0.000073290 |

**Observaciones:** la ganancia del máximo aparece principalmente en medios y otras edades. El AUC de nuevos agregado casi no cambia (+0.000001628), mientras que edad 80 × nuevos cae −0.000373935 y otras edades × nuevos sube +0.000189407. Hay una pequeña pérdida en antiguos, edad 80 agregada y pico. La mejora global no es uniforme.

La mezcla con weight decay mejora el AUC de los tres grupos de antigüedad y dentro del pico (+0.000253493), pero también pierde en edad 80 × nuevos (−0.000310128). Ese perfil distinto justifica mantenerla como reserva competitiva, sin elegir reglas o pesos por segmento.

Individualmente, MLP dropout F03+F07 mejora nuevos +0.002022174 y pico +0.003366949 frente a su red histórica, pero pierde −0.001536252 en edad 80 × nuevos. Esa mejora individual no se transfiere íntegramente al blending: los cambios en la ordenación de la mezcla dependen también del booster congelado.

La descomposición por antigüedad conserva **25.3194 % de pares dentro del grupo y 74.6806 % entre grupos**. Del máximo histórico al nuevo, el AUC condicional dentro pasa de **0.879429182 a 0.879466532** y entre grupos de **0.933713019 a 0.933750934**. Las contribuciones ponderadas aumentan aproximadamente **0.000009457** dentro y **0.000028315** entre grupos. Mejora ambos tipos de comparación; la mayor contribución entre grupos también refleja su mayor peso de pares. El AUC global no representa por sí solo la discriminación de nuevos o del pico.

## 4. Capacidad, convergencia y costo

| Red | Épocas folds 1–5 | Brecha media | Ajuste acumulado |
|---|---|---|---|
| MLPS_R02_F06_F07 | 50,52,72,54,62 | 0.004740 | 155.7 s |
| MLPS_R02_F03_F07 | 61,45,56,54,76 | 0.004511 | 157.3 s |
| MLPS_R01_F03_F07 | 51,45,55,55,74 | 0.005445 | 155.6 s |
| MLPS_R01_F06_F07 | 50,45,47,77,47 | 0.005731 | 144.7 s |
| MLPS_R03_F03_F07 | 121,74,121,98,108 | 0.005986 | 262.0 s |
| MLPS_R03_F06_F07 | 72,52,96,101,76 | 0.005321 | 208.1 s |

Las pérdidas registradas son finitas. Todos los selectores terminaron antes del máximo de 150 épocas: rangos de 60–92 épocas ejecutadas para decay/dropout y 67–136 para menor LR. Las curvas bajan inicialmente y luego fluctúan alrededor de una meseta; el final supera el mínimo interno, conforme al criterio de paciencia. No hubo límite alcanzado ni una razón numérica para ampliar el presupuesto.

**Inferencia:** dropout F03+F07 reduce la brecha de aproximadamente 0.005959 a **0.004511** mientras mejora AUC y pérdidas externas, compatible con regularización útil. La menor brecha aislada no bastaría: dropout F06+F07 también la reduce, pero sus pérdidas externas empeoran ligeramente.

Mayor capacidad no aportó valor en estas variantes: CatBoost con 900 iteraciones pierde en los cinco folds sobre ambas representaciones y aumenta las pérdidas; XGBoost profundidad 7 y LightGBM 48 hojas también pierden cinco folds. Suben sus AUC de ajuste y brechas, compatibles con mayor sobreajuste bajo estas configuraciones. No se establece un mecanismo causal general ni que todo aumento de capacidad sea perjudicial.

LR 0.0005 en F03+F07 costó **262.0 s** frente a **157.3 s** de dropout y **155.6 s** de decay; mejora menos individualmente y empeora el ensemble respecto al equivalente. No merece prioridad para esta solución. Los tiempos describen esta ejecución, no un benchmark controlado entre dispositivos.

Se registró un aviso de XGBoost por entradas CPU y booster CUDA: se utiliza la ruta DMatrix, con posible costo de memoria/tiempo. La recarga fue exacta; no hay evidencia de un problema numérico o de alineación. No se alteró la instalación.

## 5. Respuestas y conjunto reducido

1. **¿Cambian los hiperparámetros preferidos con la representación?** Sí en el ranking descriptivo: CAT F06 favorece l2=10 y F04+F06 rsm=0.8; las ganancias son pequeñas. Las redes muestran una respuesta más favorable a regularización en F03+F07. No se ha identificado un óptimo global ni demostrado formalmente una interacción.
2. **¿Mayor AUC individual?** CAT_R05_F04_F06, **0.919841190393**. La mayor mejora incremental de booster corresponde a LGB R01; no lidera en AUC absoluto.
3. **¿Mayor valor al ensemble?** Dropout/decay en MLP F03+F07 sostienen los dos máximos y ganan cuatro folds. LGB R01 aporta más incremento local, con menor AUC absoluto y tres folds.
4. **¿CatBoost conserva liderazgo?** Sí, como modelo individual y componente arbóreo de los máximos evaluados; los mejores ensembles mantienen el CAT histórico.
5. **¿Mejoran las redes?** La evidencia más favorable es regularización de F03+F07: dropout y decay mejoran AUC, pérdidas y mezcla. Menor LR mejora la red individual, pero pierde en mezcla y costo. No hay beneficio general de cualquier cambio.
6. **¿Qué conservar?** Como candidata principal para la siguiente comparación, CAT F04+F06 histórico + MLP dropout F03+F07. Como reserva, MLP decay F03+F07. Mantener CAT F06 histórico para la alternativa compacta y de menores pérdidas; conservar CAT_R05_F04_F06 como variante del booster para una comparación posterior acotada. Mantener las redes F03+F07 y F07 históricas y sus mezclas como controles congelados. XGBP F04 histórico sigue como referencia de diversidad; LGB R01 puede quedar en reserva secundaria por su mejora marginal y bajo costo, sin ampliar automáticamente el conjunto.
7. **¿Se supera consistentemente el máximo 0.919998464?** Los dos máximos neuronales ganan cuatro de cinco folds y reducen pérdidas. Es consistencia direccional descriptiva, con un fold adverso y ganancias de solo 0.000038409/0.000034806; no es superioridad estadística ni garantía fuera de desarrollo.
8. **¿Otra ronda local de tuning?** No hay una justificación sólida ahora: las mejoras de boosters son pequeñas o inestables y las neuronales que ayudan al ensemble ya están identificadas. Se recomienda cerrar esta ronda. Comparar un conjunto reducido de componentes en el siguiente notebook podría tener valor, pero mezclar simultáneamente dos reoptimizados o realizar otra búsqueda requiere autorización y no se ejecutó aquí.
9. **¿Bajo ROI?** No priorizar CatBoost 900 iteraciones/profundidad 7, XGBoost profundidad 7, LightGBM 48 hojas/min_child_samples=200 ni MLP LR=0.0005. No perseguir diferencias diminutas de XGBoost R01/R03 o CAT R04/R05 como una segunda rejilla. MLP F06+F07 reoptimizada es competitiva individualmente, pero no prioritaria para el mejor ensemble actual. Se conservan todos los artefactos como evidencia.

**Recomendación:** registrar el nuevo máximo como **candidata experimental principal**, sin modificar automáticamente la referencia operativa de SUB_003 ni descartar las mezclas históricas. La referencia provisional anterior permanece disponible como control fijo. No se combinaron dos componentes reoptimizados y no puede suponerse que sus ganancias se sumarán.

## 6. Hipótesis y limitaciones

**Hipótesis:** las features relacionadas pueden hacer útil el muestreo de columnas, y la regularización puede restringir ajustes neuronales que no se transfieren al fold externo. La mejora con dropout/decay es compatible con esas explicaciones, pero no demuestra el mecanismo. Las diferencias por población también podrían depender de variación del entrenamiento y muestras; no justifican especialistas todavía.

La búsqueda selecciona sobre desarrollo y folds reutilizados desde fases anteriores; no es validación anidada del proceso completo. Hay muchas comparaciones y riesgo de optimismo de selección. La regla delta >0.00005 y cuatro folds no es una prueba de significación; que ninguna mezcla la cumpla no implica ausencia de valor. Los cinco folds comparten entrenamiento y no son cinco réplicas independientes; su DE no es un intervalo de confianza del delta. No se repitieron semillas ni se contrastó generalización independiente. Los segmentos se solapan, sus métricas son exploratorias y los grupos con pocos negativos requieren cautela.

Se cierra el alcance del notebook 01. Esta revisión no inicia otra ronda ni modifica pesos, entrena especialistas, realiza submissions o ejecuta commit/push.

## Evidencia

- [Notebook ejecutado y revisado](notebooks/01_reoptimizacion_finalistas.ipynb) y [protocolo](README.md).
- [Ranking individual](00_resultados/REOPT_20261130_223718_022588/comparacion_general.csv), [46 ensembles](00_resultados/REOPT_20261130_223718_022588/metricas_ensembles.csv), [referencias](00_resultados/REOPT_20261130_223718_022588/metricas_referencias.csv) y [deltas pareados](00_resultados/REOPT_20261130_223718_022588/metricas_deltas_por_fold.csv).
- [Entrenamiento](00_resultados/REOPT_20261130_223718_022588/metricas_entrenamiento.csv), [poblaciones](00_resultados/REOPT_20261130_223718_022588/metricas_por_segmento.csv), [descomposición](00_resultados/REOPT_20261130_223718_022588/metricas_descomposicion_auc.csv), [recarga](00_resultados/REOPT_20261130_223718_022588/metricas_reproduccion.csv) y [gráficos](00_resultados/REOPT_20261130_223718_022588/graficos/).
- [Manifiesto de entrenamiento](00_resultados/REOPT_20261130_223718_022588/manifiesto_entrenamiento.json), [manifiesto de análisis](00_resultados/REOPT_20261130_223718_022588/manifiesto_analisis.json) y [configuraciones completas](00_resultados/REOPT_20261130_223718_022588/configuraciones.json).

Los modelos, preprocesadores, OOF e historiales completos permanecen locales en la misma ejecución y excluidos de Git. La revisión documental conserva las métricas y artefactos experimentales; los cambios editoriales del notebook se registran en el manifiesto de análisis.

## Continuidad autorizada: ensemble multibooster

La reoptimización de hiperparámetros queda cerrada. El [notebook 02 multibooster](notebooks/02_ensemble_multibooster.ipynb) se completó y revisó posteriormente: 19 estructuras arbóreas y 76 horizontales desde OOF congeladas, sin entrenar o cargar modelos. El máximo documentado aquí se preservó como referencia y el nuevo máximo fue 0.920310858514. Las [conclusiones del multibooster](03_conclusiones_ensemble_multibooster.md) desarrollan sus resultados y alternativas compactas. La optimización posterior de ponderaciones todavía no se inicia.
