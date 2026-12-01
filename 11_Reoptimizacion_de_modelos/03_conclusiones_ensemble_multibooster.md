# Conclusiones — ensemble multibooster

**Estado: ejecución completada y revisada.** La ejecución `MULTIBOOST_20261130_233446_008946`, del 30/11/2026 a las 18:34, hora de Lima, evaluó **19 configuraciones arbóreas y 76 horizontales** sobre 117 043 observaciones de desarrollo. Se reutilizaron nueve horizontales históricas. Hubo **cero entrenamientos, cero cargas de modelos y cero inferencias**.

## Método e integridad

Se conservaron los ocho componentes OOF autorizados, las cuatro referencias, los cinco folds y las definiciones poblacionales históricas. Se verificaron hashes, parámetros y esquemas registrados, filas, IDs y etiquetas. La consulta de ID, etiqueta y segundos previos de desarrollo sirvió exclusivamente para recuperar la máscara del pico; las OOF son las únicas entradas predictivas. No se reconstruyeron características ni se consultaron el holdout local o el test de Kaggle.

La auditoría independiente devolvió **PASS para 109 vectores**: componentes, promedios, configuraciones y referencias. Verificó pesos, fórmulas mediante producto matricial, métricas agregadas y por fold, deltas y fuentes persistidas. Las nueve celdas del notebook terminaron sin errores. Durante la revisión solo se auditaron resultados existentes; no se crearon otras mezclas o ejecuciones.

Alias: **C1** CAT F04+F06 histórico; **C2** misma representación con rsm=0.8; **C3** CAT F06 histórico; **X1** XGBP F04 histórico; **L1** LGB F06 con 20 hojas; **N1** MLP F03+F07 dropout=0.20; **N2** misma representación con decay=0.001; **N3** configuración neuronal histórica. **C4=(C1+C2+C3)/3** y **N4=(N1+N2)/2**. Los promedios combinan variantes, no semillas independientes.

## 1. Promedios intrafamilia

| Promedio | Componente de referencia | Delta AUC CV | Folds mejora | Delta Log Loss | Delta Brier |
|---|---|---|---|---|---|
| C4 | C1 | +0.000207541 | 5/5 | -0.000372736 | -0.000114350 |
| C4 | C2 | +0.000163594 | 5/5 | -0.000397446 | -0.000126425 |
| C4 | C3 | +0.000255173 | 5/5 | -0.000307718 | -0.000091969 |
| N4 | N1 | +0.000452502 | 4/5 | -0.000724401 | -0.000199603 |
| N4 | N2 | +0.000517782 | 5/5 | -0.001062414 | -0.000284691 |

**Observaciones:** C4 obtiene AUC CV **0.920004783925** y mejora a los tres CatBoost individuales en cinco folds, con menores pérdidas. N4 obtiene **0.918373793816** y supera N1/N2, con menores pérdidas y victorias en cuatro/cinco folds. Las variantes muy correlacionadas pueden aportar utilidad al promediarse.

El beneficio se reduce dentro de mezclas mayores. N4 mejora la media de los 19 horizontales correspondientes frente a cada N1/N2, pero los deltas son de solo **0.000005952 a 0.000015525**, con tres o cuatro folds favorables. C4 también mejora las medias de las estructuras correspondientes frente a C1/C2/C3; en el máximo horizontal, su ventaja sobre C1 es apenas **0.000014189**, con cuatro folds favorables y dos modelos adicionales.

**Inferencia:** hay utilidad descriptiva del promedio, pero no una justificación automática para conservar todas las variantes en la solución final. No se ha evaluado si el beneficio persistiría con otras semillas o fuera de estas OOF.

## 2. Ensembles exclusivamente arbóreos

| Árboles | Modelos | AUC CV | Log Loss | Brier | Delta vs mejor componente | Folds mejora |
|---|---|---|---|---|---|---|
| B_C4_X1_L1 | 5 | 0.920152865 | 0.257836791 | 0.074012260 | +0.000311675 | 5/5 |
| B_C1_X1_L1 | 3 | 0.920131771 | 0.257882792 | 0.074026988 | +0.000334527 | 5/5 |
| B_C2_X1_L1 | 3 | 0.920130582 | 0.257903793 | 0.074033778 | +0.000289392 | 5/5 |
| B_C3_X1_L1 | 3 | 0.920126650 | 0.257841118 | 0.074012985 | +0.000377038 | 5/5 |
| B_C4_X1 | 4 | 0.920106682 | 0.257875781 | 0.074026538 | +0.000265491 | 5/5 |
| B_C4_L1 | 4 | 0.920105237 | 0.257974727 | 0.074047618 | +0.000264046 | 5/5 |

El máximo es **B_C4_X1_L1**, AUC CV **0.920152865282**, AUC OOF **0.920123144668**, con cinco componentes individuales. Supera al mejor CatBoost individual C2 por **0.000311675**, en los cinco folds; también supera al anterior máximo horizontal en **0.000115992**, cuatro folds.

**XGBoost aporta valor:** añadir X1 a cada C1–C4 mejora AUC CV por **0.000101898 a 0.000315247**, en tres a cinco folds. Su beneficio no se deduce de que lidere individualmente: X1 está por debajo de los tres CAT evaluados.

**LightGBM aporta valor:** añadir L1 a Cat solo mejora **0.000100453 a 0.000277694**, con cuatro o cinco folds favorables. Añadirlo a CAT+XGB mejora las cuatro representaciones de Cat por **0.000046184 a 0.000083775**, siempre en cuatro folds. El LGB individual no lidera, pero contribuye a las mezclas; no conviene eliminarlo por su ranking aislado.

Las diferencias corresponden a las ponderaciones fijadas. Al añadir una familia, el peso de las anteriores se reduce proporcionalmente: el delta no es un efecto causal aislado de L1 o X1 ni prueba que el peso igualitario sea óptimo.

## 3. Ensembles horizontales y nuevo máximo

| Horizontal | Modelos | AUC CV | DE | Log Loss | Brier | Delta vs máximo anterior | Folds mejora |
|---|---|---|---|---|---|---|---|
| H_C4_X1_L1__N4 | 7 | 0.920310859 | 0.002930 | 0.257509236 | 0.073905426 | +0.000273985 | 4/5 |
| H_C4_X1_L1__N1 | 6 | 0.920301343 | 0.002897 | 0.257531790 | 0.073908909 | +0.000264470 | 4/5 |
| H_C4_X1_L1__N2 | 6 | 0.920301012 | 0.002956 | 0.257524470 | 0.073912840 | +0.000264139 | 4/5 |
| H_C1_X1_L1__N4 | 5 | 0.920296669 | 0.002918 | 0.257542529 | 0.073916557 | +0.000259796 | 4/5 |
| H_C3_X1_L1__N4 | 5 | 0.920292904 | 0.002920 | 0.257508474 | 0.073904516 | +0.000256030 | 4/5 |
| H_C1_X1_L1__N1 | 4 | 0.920284946 | 0.002886 | 0.257565301 | 0.073920011 | +0.000248072 | 4/5 |
| H_C4_L1__N4 | 6 | 0.920280123 | 0.002866 | 0.257596534 | 0.073925600 | +0.000243250 | 5/5 |

El máximo es **H_C4_X1_L1__N4**, AUC CV **0.920310858514**, DE **0.002929613783**, AUC OOF **0.920281904344**, Log Loss **0.257509236061** y Brier **0.073905426080**. Utiliza siete configuraciones individuales.

Frente a la referencia principal 0.920036873088, mejora **0.000273985426** en **cuatro de cinco folds**, con Log Loss −0.000503911460 y Brier −0.000149587991. Deltas por fold: **−0.000085763, +0.000260949, +0.000469798, +0.000450904 y +0.000274040**. La mejora no es uniforme ni una prueba de superioridad estadística.

**La red sigue siendo útil:** los **76 horizontales mejoran a su bloque arbóreo en los cinco folds**, con incrementos medios de **0.000106981 a 0.000351274**. En el máximo, N4 aporta **+0.000157993232**, con menores pérdidas. Diversificar boosters no absorbe todo el aporte neuronal a esta ponderación.

En el bloque C4, añadir L1 a CAT+XGB con N4 fija aporta **+0.000041461992**, en cuatro folds. En todas las 16 comparaciones horizontales equivalentes, el aporte medio de L1 es positivo y gana cuatro folds. Los resultados respaldan conservar las tres familias arbóreas para una próxima optimización acotada.

Sesenta de las 76 horizontales superan la media del máximo anterior. N4 supera N3 en las 19 estructuras arbóreas, por **0.000041237 a 0.000060113**, con cuatro o cinco folds favorables. La red histórica N3 puede omitirse del conjunto activo para ponderaciones, manteniendo sus artefactos como referencia.

### Pesos efectivos del máximo

| Componente individual | Peso final |
|---|---:|
| C1 | 9.444444 % |
| C2 | 9.444444 % |
| C3 | 9.444444 % |
| X1 | 28.333333 % |
| L1 | 28.333333 % |
| N1 | 7.500000 % |
| N2 | 7.500000 % |

Los pesos exactos suman uno; los porcentajes mostrados están redondeados. CatBoost recibe **28.333333 % en total**, igual que XGBoost y LightGBM, y el bloque neuronal 15 %. C4 no obtiene más peso por contener tres variantes.

## 4. Correlación y complementariedad

**Observaciones:** las probabilidades están muy correlacionadas. Para C1–X1: Pearson **0.996761**, Spearman **0.988532**; para C1–L1: **0.995977** y **0.988743**. Sus residuos tienen Pearson **0.995786** y **0.994782**. N1–N2 tiene Pearson de probabilidades **0.994987** y de residuos **0.993564**. C1–N1 es algo menos similar: Pearson de probabilidades **0.988771**, Spearman **0.975201** y Pearson de residuos **0.985515**.

**Inferencia:** la evidencia de complementariedad útil procede de los incrementos OOF con componentes congelados, no de correlaciones bajas. Incluso diferencias pequeñas de ordenación entre predicciones muy parecidas pueden mejorar AUC. Compartir la misma etiqueta en `y−p` también influye en las correlaciones residuales, por lo que no son evidencia de errores independientes.

**Hipótesis:** las representaciones y reglas de partición distintas podrían producir desacuerdos locales que el promedio atenúa. La prueba no identifica ese mecanismo ni demuestra independencia, especialización causal o una ventaja estable fuera de la muestra.

## 5. Poblaciones y discriminación dentro/entre grupos

Los siguientes son AUC OOF **agrupados dentro de cada segmento**, frente a la referencia de reoptimización. No equivalen a la media CV global. Las poblaciones se solapan y sus deltas no se suman.

| Segmento | n | Positivos | Negativos | Prevalencia | AUC OOF máximo | Delta vs referencia |
|---|---|---|---|---|---|---|
| Global | 117043 | 91513 | 25530 | 78.1875% | 0.920281904 | +0.000275464 |
| Nuevos | 52602 | 49526 | 3076 | 94.1523% | 0.816522627 | -0.000114932 |
| Medios | 28470 | 14690 | 13780 | 51.5982% | 0.915254147 | +0.000466837 |
| Antiguos | 35971 | 27297 | 8674 | 75.8861% | 0.890134001 | +0.000440137 |
| EDAD=80 | 35296 | 26744 | 8552 | 75.7706% | 0.925019468 | +0.000387238 |
| Otras edades | 81747 | 64769 | 16978 | 79.2310% | 0.917712912 | +0.000222816 |
| EDAD=80 | Nuevos | 16292 | 15199 | 1093 | 93.2912% | 0.837218910 | +0.000572039 |
| EDAD=80 | Medios | 9605 | 4693 | 4912 | 48.8600% | 0.917278797 | +0.000723451 |
| EDAD=80 | Antiguos | 9399 | 6852 | 2547 | 72.9014% | 0.891041044 | +0.000241175 |
| Otras edades | Nuevos | 36310 | 34327 | 1983 | 94.5387% | 0.804651471 | -0.000423341 |
| Otras edades | Medios | 18865 | 9997 | 8868 | 52.9923% | 0.913905092 | +0.000323767 |
| Otras edades | Antiguos | 26572 | 20445 | 6127 | 76.9419% | 0.889324438 | +0.000495264 |
| Pico llamadas anteriores | 49225 | 47532 | 1693 | 96.5607% | 0.702189917 | -0.000259371 |
| Fuera del pico | 67818 | 43981 | 23837 | 64.8515% | 0.907597000 | +0.000397545 |

**Observaciones:** el máximo mejora medios, antiguos, edad 80 y otras edades agregadas. Recupera edad 80 × nuevos (**+0.000572039**), grupo donde el máximo previo de reoptimización había perdido frente a su antecedente. Sin embargo, pierde en nuevos agregados (**−0.000114932**), otras edades × nuevos (**−0.000423341**) y dentro del pico (**−0.000259371**). No hay recuperación uniforme de todas las poblaciones difíciles.

Las pérdidas de nuevos y del pico mejoran pese a sus pequeñas caídas de AUC. Esto distingue calidad probabilística de ordenación: menor Log Loss/Brier no obliga a mayor AUC local. No se justifican pesos por segmento a partir de estos diagnósticos.

Añadir N4 al máximo arbóreo mejora el AUC de nuevos de **0.815987493 a 0.816522627** y el pico de **0.701239701 a 0.702189917**, aunque ambos permanecen bajo la referencia horizontal anterior. La red compensa parte de la pérdida local del bloque arbóreo, sin eliminarla por completo.

La descomposición por antigüedad conserva **25.3194 % de pares dentro del mismo grupo y 74.6806 % entre grupos**. Del máximo anterior al nuevo, el AUC condicional dentro pasa de **0.879466532 a 0.879772857** y entre grupos de **0.933750934 a 0.934015936**. Las contribuciones ponderadas aumentan aproximadamente **0.000077560** y **0.000197905**, respectivamente. Mejora ambos tipos de ordenación; el mayor peso entre grupos explica parte de su mayor contribución al cambio global.

## 6. Rendimiento, complejidad y finalistas

El máximo de siete componentes mejora a:

- **C1+X1+L1 con N4**, cinco componentes, por solo **0.000014189** de AUC CV.
- **C3+X1+L1 con N4**, cinco componentes, por **0.000017955**. Esta alternativa tiene el **menor Log Loss y Brier de las 76 horizontales**: 0.257508474 y 0.073904516.
- **C1+X1+L1 con N1**, cuatro componentes, por **0.000025913**.

No se midió latencia de despliegue ni se reentrenaron modelos finales. Menos componentes reduce la cantidad de ajustes y artefactos que harían falta, pero no permite cuantificar aquí el ahorro real ni asumir tiempos proporcionales.

Se propone un conjunto reducido para la siguiente etapa, sin ejecutarla:

| Papel | Configuración | Componentes | AUC CV | Motivo |
|---|---|---:|---:|---|
| Referencia de máximo | C4+X1+L1 con N4 | 7 | 0.920310859 | Mayor AUC observado; controla el costo de simplificar |
| Candidata compacta con pérdidas favorables | C3+X1+L1 con N4 | 5 | 0.920292904 | AUC próximo al máximo y menores pérdidas globales |
| Candidata mínima | C1+X1+L1 con N1 | 4 | 0.920284946 | Preserva las cuatro familias con menor complejidad |

**Recomendación:** conservar CatBoost, XGBoost, LightGBM y MLP para una optimización de ponderaciones acotada. No adoptar automáticamente los siete componentes por una ventaja inferior a 0.00003 frente a las alternativas compactas. Mantener C4/N4 como referencia y evaluar primero el equilibrio de las estructuras de cuatro/cinco componentes. C2 puede omitirse de las estructuras compactas, sin afirmar que sea inútil; N2 merece quedar en N4 como alternativa, pero su ganancia horizontal adicional es pequeña. N3 no necesita pasar al conjunto activo.

## 7. Respuestas a las diez preguntas

1. **¿Multibooster supera al mejor Cat individual?** Sí: el máximo arbóreo supera C2 en +0.000311675 y cinco folds. El promedio C4 también supera cada CAT en cinco folds.
2. **¿XGBoost aporta valor?** Sí en las mezclas igualitarias evaluadas, con ganancias sobre Cat solo en las cuatro representaciones. No requiere liderar individualmente.
3. **¿LightGBM aporta valor?** Sí, incluso añadido a CAT+XGB: cuatro folds favorables en todas las comparaciones arbóreas y horizontales pertinentes.
4. **¿Promediar Cat mejora?** Sí en media; C4 gana a sus tres componentes en cinco folds. Su ventaja residual dentro del ensemble completo es pequeña frente al costo de dos Cat adicionales.
5. **¿Promediar las redes mejora?** N4 mejora individualmente y en media en todas las estructuras horizontales frente a N1/N2. La ganancia horizontal es de aproximadamente 0.000006–0.000016, con tres/cuatro folds favorables, no una razón automática para duplicar redes.
6. **¿MLP sigue siendo útil?** Sí: mejora las 76 comparaciones horizontales en cinco folds. El incremento del máximo es +0.000157993.
7. **¿Se supera 0.920036873088?** Sí: nuevo máximo 0.920310858514, delta +0.000273985426 y cuatro folds; no constituye evaluación independiente.
8. **¿Qué conservar para ponderaciones?** Las cuatro familias, con las tres estructuras propuestas como conjunto acotado de comparación. Mantener las referencias históricas congeladas.
9. **¿Mejor equilibrio?** Las estructuras de cuatro/cinco componentes mantienen casi todo el AUC del máximo; C3+X1+L1 con N4 añade las menores pérdidas. No hay una elección operativa definitiva sin valorar el costo y la validación posterior.
10. **¿Qué omitir por ROI?** N3 y la obligatoriedad de múltiples Cat en las estructuras compactas. No omitir X1 o L1 por sus AUC individuales; las mezclas muestran aporte. No excluir definitivamente componentes que pierdan con pesos iguales: podrían ayudar con un peso menor, pendiente de evaluación.

## Limitaciones y cierre

Esta selección evalúa muchas configuraciones sobre las mismas OOF y puede ser optimista. No es validación independiente ni validación anidada de todo el proceso. Los folds comparten entrenamiento y no son réplicas independientes; la DE no es un intervalo de confianza del delta. No se repitieron semillas ni se midió estabilidad externa. Las correlaciones no prueban independencia ni causalidad; las mejoras pequeñas requieren cautela. Las poblaciones se solapan y algunas tienen pocos negativos respecto de su tamaño.

Se cierra el alcance del notebook 02. Durante esta revisión no se optimizan ponderaciones ni se entrenan especialistas ni se realiza otra submission. El siguiente notebook requiere autorización. SUB_003 y el baseline operativo permanecen intactos; el máximo nuevo es una referencia experimental para decidir, no una sustitución operativa automática.

## Evidencia

- [Notebook ejecutado y revisado](notebooks/02_ensemble_multibooster.ipynb) y [protocolo](README.md).
- [Ranking horizontal](00_resultados/MULTIBOOST_20261130_233446_008946/comparacion_general.csv), [ranking arbóreo](00_resultados/MULTIBOOST_20261130_233446_008946/metricas_ranking_arboles.csv), [109 resúmenes](00_resultados/MULTIBOOST_20261130_233446_008946/metricas_todas_configuraciones.csv) y [contrastes](00_resultados/MULTIBOOST_20261130_233446_008946/metricas_contrastes.csv).
- [Folds y deltas](00_resultados/MULTIBOOST_20261130_233446_008946/metricas_deltas_por_fold.csv), [pesos efectivos](00_resultados/MULTIBOOST_20261130_233446_008946/metricas_pesos_efectivos.csv), [correlaciones](00_resultados/MULTIBOOST_20261130_233446_008946/metricas_correlaciones.csv), [poblaciones](00_resultados/MULTIBOOST_20261130_233446_008946/metricas_por_segmento.csv) y [descomposición](00_resultados/MULTIBOOST_20261130_233446_008946/metricas_descomposicion_auc.csv).
- [Procedencia](00_resultados/MULTIBOOST_20261130_233446_008946/procedencia_oof.json), [configuraciones](00_resultados/MULTIBOOST_20261130_233446_008946/configuraciones.json), [manifiesto](00_resultados/MULTIBOOST_20261130_233446_008946/manifiesto.json), [gráficos](00_resultados/MULTIBOOST_20261130_233446_008946/graficos/) y [módulo funcional](soporte/ensemble_multibooster.py).

Las predicciones mezcladas y metadatos individuales permanecen locales, excluidos de Git. Las correcciones editoriales del notebook se registran en el manifiesto sin alterar las fórmulas, métricas o artefactos experimentales.

## Continuidad autorizada: ponderaciones

El [notebook 03](notebooks/03_optimizacion_ponderaciones.ipynb) se completó y revisó posteriormente, con 1215 vectores OOF y cero entrenamientos o inferencias. Las [conclusiones de ponderaciones](04_conclusiones_ponderaciones.md) recomiendan W00300, AUC CV 0.920350647439, preservando el máximo multibooster como referencia histórica. Se cierra la optimización; la evaluación local y el reajuste posterior todavía requieren autorización.
