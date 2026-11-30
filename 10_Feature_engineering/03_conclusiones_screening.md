# Conclusiones — screening incremental de características

## Síntesis

Se completaron **29 configuraciones nuevas**, **145 ajustes externos** y **40 selecciones neuronales internas**, utilizando exclusivamente las 117 043 filas de desarrollo y las particiones históricas. La ejecución `FE_SCREEN_20261130_185545_376826` comenzó el **30/11/2026 a las 13:55, hora de Lima** y el entrenamiento terminó a las 14:34. La preparación, entrenamiento y persistencia duraron **2 331.9 segundos, 38.9 minutos**. El análisis y auditoría posteriores no entrenaron modelos.

**Observación principal:** F04 y F06 mejoran consistentemente los tres boosters. En MLP_S destacan F07 adición y F06. El mejor ensemble observado es **85 % CAT_07 con F06 + 15 % MLP_S original**, con **AUC CV 0.919823116**, frente a **0.918987914** del baseline global: **+0.000835202**, con mejora en los cinco folds.

**Decisión exploratoria:** se proponen F04/F06 para cada booster y F07 adición/F06 para la red como candidatas principales de una etapa posterior. No se combinaron familias ni se sustituyó el baseline histórico u operativo. El notebook 03 queda pendiente de revisión y autorización.

Los resultados se seleccionaron sobre OOF reutilizadas. No constituyen evaluación independiente de generalización ni pruebas formales de significación estadística.

## 1. ¿Qué familias mejoran cada modelo individual?

Deltas de AUC CV frente al mismo modelo original, con todos los hiperparámetros congelados:

| Familia | XGBP_06 | CAT_07 | LGB_06 | MLP_S |
|---|---:|---:|---:|---:|
| F01 | +0.000009 | −0.000227 | 0.000000 | −0.000713 |
| F02 | +0.000036 | +0.000018 | +0.000019 | −0.004456 |
| F03 | +0.000035 | −0.000075 | −0.000024 | +0.001267 |
| F04 | **+0.000921** | **+0.001005** | **+0.000767** | −0.001635 |
| F05 | +0.000003 | +0.000030 | −0.000063 | −0.005084 |
| F06 | **+0.000863** | **+0.001190** | **+0.001016** | **+0.002201** |
| F07 adición | −0.000058 | +0.000054 | 0.000000 | **+0.003543** |
| F07 sustitución | No evaluado | No evaluado | No evaluado | **+0.003193** |

Un signo positivo pequeño solo registra una mejora numérica; no equivale a evidencia suficiente para priorizarla. La regla descriptiva previa exige delta >0.00005 y al menos cuatro folds favorables para la categoría prometedora. Para deterioro se exige delta <−0.00005 y al menos cuatro folds desfavorables. El resto se conserva como incierto o prácticamente neutro. No se ajustó ese umbral después de conocer los resultados.

Los máximos individuales por modelo son:

| Modelo y familia | AUC CV | DE entre folds | AUC OOF agrupado | Log loss OOF | Brier OOF | Folds de mejora |
|---|---:|---:|---:|---:|---:|---:|
| CAT_07 + F06 | **0.919749611** | 0.002842090 | 0.919716369 | 0.258443665 | 0.074185019 | 5/5 |
| XGBP_06 + F04 | 0.919644163 | 0.003088355 | 0.919617332 | 0.258562054 | 0.074229685 | 5/5 |
| LGB_06 + F06 | 0.919377090 | 0.002657538 | 0.919340637 | 0.258847242 | 0.074303803 | 5/5 |
| MLP_S + F07 adición | 0.916857804 | 0.002943462 | 0.916541643 | 0.264166086 | 0.075900735 | 5/5 |

## 2. ¿Qué familias mejoran el ensemble?

En cada variante se modificó un único componente y se conservó el otro con sus OOF originales. Los pesos permanecieron en 85/15. Para CatBoost y LightGBM se compara tanto con su ensemble original como con el baseline global XGBoost + MLP_S.

| Componente modificado | AUC CV del ensemble | Delta vs global | Folds vs su ensemble original / global |
|---|---:|---:|---:|
| CAT_07 + F06 | **0.919823116** | **+0.000835202** | 5/5 y 5/5 |
| XGBP_06 + F04 | 0.919748548 | +0.000760634 | 5/5 y 5/5 |
| XGBP_06 + F06 | 0.919716348 | +0.000728434 | 5/5 y 5/5 |
| CAT_07 + F04 | 0.919649258 | +0.000661345 | 5/5 y 5/5 |
| LGB_06 + F06 | 0.919618239 | +0.000630325 | 5/5 y 5/5 |
| LGB_06 + F04 | 0.919394676 | +0.000406763 | 5/5 y 4/5 |
| MLP_S + F07 adición | 0.919095236 | +0.000107322 | 5/5 y 5/5 |
| MLP_S + F06 | 0.919076687 | +0.000088773 | 5/5 y 5/5 |
| MLP_S + F07 sustitución | 0.919067491 | +0.000079577 | 4/5 y 4/5 |

El máximo de CAT_07 + F06 mejora a su propio ensemble original en **0.000961389**, pero al global en **0.000835202**. Esas referencias no son intercambiables. CAT_07 + F07 mejora su propia mezcla en aproximadamente 0.000057398, pero sigue por debajo del global en 0.000068789; no se prioriza por encima de F04/F06.

El ensemble líder obtiene AUC OOF agrupado **0.919796047**, log loss **0.258537368** y Brier **0.074175162**. También mejora ambas pérdidas frente al global, que obtiene 0.259940244 y 0.074668579. XGBP_06 + F06 conserva pérdidas algo menores —0.258456466 y 0.074159801— aunque su AUC CV sea menor: no hay dominancia en todas las métricas. Se mantiene AUC como criterio principal.

**Mejora individual que no se traduce al ensemble:** MLP_S + F03 mejora su AUC en **0.001267470**, con cuatro folds favorables, pero su mezcla cambia aproximadamente **−0.000009** respecto al global. Su mejor calidad individual no garantiza mayor aporte al componente fijo. LGB_06 + F02 muestra el mismo contraste con magnitudes mucho menores.

**Complementariedad sin mejora individual:** no se observó un caso con delta individual no positivo y delta medio positivo del ensemble en estas 29 configuraciones. Eso no descarta el fenómeno en otras representaciones. Las diferencias pequeñas de signo se interpretan junto con estabilidad, pérdidas y umbral práctico.

## 3. ¿Alguna familia beneficia más a la MLP que a los árboles?

**Sí, descriptivamente, sobre todo F07.** La adición logarítmica mejora MLP_S en **0.003542687**, frente a +0.000054369 de CatBoost, −0.000057880 de XGBoost y cambio cero de AUC en LightGBM. F03 también ayuda más a la red individual que a los boosters; F06 beneficia a todos, con mayor ganancia individual en la red.

Esto no es una afirmación de significación estadística: no se realizó una prueba independiente, ni repeticiones de semillas, ni una evaluación anidada de la selección de familias. Las cinco particiones comparten entrenamiento. El contraste respalda priorizar la hipótesis de representación neuronal, sin identificar causalmente el mecanismo.

## 4. ¿F07 funciona mejor mediante adición o sustitución?

| Modalidad en MLP_S | Predictores | AUC CV individual | Log loss individual | Brier individual | AUC CV ensemble |
|---|---:|---:|---:|---:|---:|
| Adición | 20 | **0.916857804** | **0.264166086** | **0.075900735** | **0.919095236** |
| Sustitución | 14 | 0.916507815 | 0.264391160 | 0.075942658 | 0.919067491 |

La adición supera a sustitución por **0.000349989** individualmente y en **cuatro de cinco folds**. También tiene mejores pérdidas individuales. Para la mezcla, su ventaja de AUC se reduce a **0.000027745**; sustitución tiene pérdidas ligeramente menores —log loss 0.259522767 y Brier 0.074549342— que adición —0.259528401 y 0.074556756—. El criterio principal favorece **adición**, sin declarar definitivamente inferior la alternativa.

Las épocas seleccionadas son **68, 49, 65, 50, 62** para adición y **72, 45, 66, 63, 72** para sustitución, frente a **86, 91, 129, 90, 96** del baseline. Ambas convergen con menos épocas seleccionadas. La brecha media de AUC de la red pasa de 0.006210 a 0.005947 en adición y 0.004846 en sustitución. Una brecha menor por sí sola no implica el mejor AUC externo.

Tres selectores alcanzaron 150 épocas: F02 fold 4, F03 fold 3 y F04 fold 3. Se seleccionaron respectivamente 136, 148 y 148 épocas. No se amplió el presupuesto; sus máximos se interpretan dentro de este límite.

**Hipótesis:** los logaritmos podrían facilitar la optimización al comprimir colas. La adición también conserva accesible la escala original. No se aislaron estos mecanismos; cambiar la representación o el número de entradas cambia parámetros de entrada, inicialización efectiva y trayectoria de aprendizaje aun con las mismas semillas.

## 5. ¿Cambia el ranking de finalistas?

El ranking original era XGBP_06 > CAT_07 > LGB_06 > MLP_S. Con el mejor resultado individual de cada modelo en este screening pasa a:

**CAT_07 + F06 > XGBP_06 + F04 > LGB_06 + F06 > MLP_S + F07 adición.**

La ventaja de CatBoost sobre el mejor XGBoost es **0.000105448**, y entre sus mejores ensembles es **0.000074568**. Son diferencias pequeñas elegidas después de examinar familias; el ranking observado no establece superioridad poblacional definitiva. MLP_S mejora considerablemente pero sigue por debajo de los tres boosters en AUC individual.

## 6. Consistencia y poblaciones

F04/F06 mejoran el AUC individual y el de su propio ensemble en **cinco folds para los tres boosters**. En la red, F06 y ambas modalidades de F07 mejoran el AUC individual en los cinco; F07 adición y F06 también mejoran el global en los cinco, y sustitución en cuatro. F03 mejora la red en cuatro, sin ganancia media de ensemble. XGBoost + F03 mejora individualmente en cinco, pero su ganancia es muy pequeña.

La mejora no es uniforme entre poblaciones. Deltas de AUC agrupado frente al ensemble global:

| Ensemble con componente modificado | Nuevos | Medios | Antiguos | EDAD=80 | Otras edades |
|---|---:|---:|---:|---:|---:|
| CAT_07 + F06 | +0.000106 | +0.001466 | +0.002270 | +0.000562 | +0.000935 |
| XGBP_06 + F04 | −0.001371 | +0.001592 | +0.002075 | +0.000462 | +0.000887 |
| XGBP_06 + F06 | −0.001285 | +0.001643 | +0.001839 | +0.000570 | +0.000793 |
| MLP_S + F07 adición | +0.000369 | +0.000340 | −0.000055 | +0.000190 | +0.000030 |

Incluso el ensemble líder pierde aproximadamente **0.001138** en la intersección edad 80 × nuevos frente al global, aunque mejore ligeramente el agregado de nuevos. Contra su propio ensemble original de CatBoost, el delta agregado en nuevos es **−0.000114**. Se conservan ambas referencias para evitar atribuir una mejora uniforme.

**F02 dentro/fuera del pico:** en MLP_S, el AUC dentro del pico cae de aproximadamente **0.681049 a 0.599100**, delta **−0.081950**; fuera del pico cambia +0.000110. CatBoost + F02 mejora aproximadamente 0.002377 dentro del pico, pero empeora 0.000075 fuera. Una asociación fuerte del indicador o una mejora local no garantiza una mejora global relevante. El mecanismo de origen del pico permanece abierto.

**F03/F05 en nuevos:** MLP_S + F03 reduce el AUC local de aproximadamente 0.804391 a **0.799602**, pese a su ganancia global; F05 lo reduce a **0.749521**. XGBoost y CatBoost muestran mejoras locales pequeñas con esas familias, y LightGBM no. Los resultados no respaldan asumir que una familia motivada por nuevos necesariamente mejore su ranking interno. La hipótesis de heterogeneidad se conserva; su representación y el modelo importan.

**Actividad anterior:** el ensemble CAT_07 + F06 mejora al global en aproximadamente **0.002773** cuando MB anterior es positivo y apenas 0.000028 cuando es cero. XGBP_06 + F04 mejora 0.002588 en positivos y pierde 0.000343 en ceros. Son diagnósticos descriptivos, no efectos causales del consumo.

**Dentro y entre antigüedades:** los pares internos pesan 25.32 % y los externos 74.68 %. El AUC condicional interno pasa de aproximadamente **0.877702 a 0.879140** al comparar el global con CAT_07 + F06; el externo, de **0.932964 a 0.933580**. Ambas contribuciones mejoran y reconstruyen el AUC OOF agrupado. La ganancia no se limita a separar poblaciones, aunque su composición tenga mucho peso. AUC agrupado y media por fold no son la misma agregación.

Las tablas conservan tamaños, positivos, negativos, prevalencia y pérdidas para **65 configuraciones evaluadas en 18 poblaciones/máscaras**: doce históricas y seis diagnósticos de pico/actividad previa. No se ajustaron especialistas, umbrales ni pesos por grupo.

## 7. ¿Qué familias conservar como candidatas?

| Modelo | Candidatas principales para revisión | Justificación |
|---|---|---|
| XGBP_06 | **F04, F06** | Mejoras individuales y de mezcla, cinco folds; lideran sus rankings |
| CAT_07 | **F06, F04** | Mayor AUC absoluto con F06; ambas consistentes y superiores al global |
| LGB_06 | **F06, F04** | Mejoras consistentes con bajo costo de ajuste |
| MLP_S | **F07 adición, F06** | Mejoran modelo y mezcla; ganancias en cinco folds |

**Reservas para discusión:** F03 de MLP_S por su mejora individual sin aporte actual al blending; F03 de XGBoost por consistencia con efecto pequeño; F07 de CatBoost por ganancia cercana al umbral; F07 sustitución por menor dimensionalidad y comportamiento próximo de la mezcla. No son una ampliación automática de la siguiente búsqueda.

La tabla es una propuesta exploratoria, no un conjunto combinado ya entrenado. No se alteró ni eliminó ninguna fórmula aprobada.

## 8. ¿Qué resultados no justifican más exploración prioritaria?

F01/F02/F05 en los boosters muestran ganancias pequeñas, inconsistentes o negativas frente a las de F04/F06. F01/F07 de LightGBM no cambian su AUC; F03 de XGBoost solo suma 0.000034574 individual y 0.000034359 en mezcla. Aunque consistente, su magnitud no justifica priorizarla sobre las familias de mayor efecto.

F07 de CatBoost cumple por poco la regla práctica, pero no supera al baseline global. En MLP_S, F02, F04 y F05 perjudican el rendimiento individual bajo este protocolo; F01 es inestable. No se priorizan en la combinación neuronal inicial. Esto no demuestra inutilidad definitiva, ni refuta explicaciones comerciales o de procesamiento previo; podrían existir interacciones o necesidades de reoptimización todavía no evaluadas.

La ganancia individual de F03 neuronal no justifica adoptarla automáticamente para blending, cuyo delta medio es pequeño y negativo. La ventaja de F07 adición sobre sustitución en el ensemble también es pequeña: se prefiere por AUC, conservando la alternativa documentada.

## Costo, integridad y cierre

Los tiempos agregados de ajuste nuevo fueron aproximadamente **294.2 s XGBoost, 197.2 s CatBoost, 28.7 s LightGBM y 1 666.4 s MLP_S**, incluyendo selección y reajuste de las redes. Para sus mejores variantes: 43.2 s XGBP/F04, 29.9 s CAT/F06, 4.2 s LGB/F06 y 154.6 s MLP/F07 adición. Las mezclas reutilizan esas OOF: no duplican el entrenamiento. Los tiempos de referencias históricas no son un benchmark controlado del hardware actual.

La recarga de los **145 modelos externos** reprodujo sus probabilidades con **diferencia máxima 0.0**. Se verificaron hashes, correspondencia de ID/etiqueta/fold, índices internos y externos, exclusión de validación en ajustes, medias de escaladores sobre la muestra elegible, mínimos de BCE y las fórmulas de las 29 mezclas nuevas. Se conservan tres mezclas originales adicionales como referencias, 325 registros de métricas por fold y ocho gráficos de decisión.

No se modificaron `feature_engineering.py`, los módulos históricos, los modelos originales ni las submissions. No se consultaron holdout, test de Kaggle o train original completo. No hubo instalaciones, optimización de hiperparámetros/pesos, combinaciones de familias, commit o push.

**Conclusión pendiente de validación:** las candidatas podrían mejorar más al combinarse o al aportar a otros componentes, pero sus efectos no tienen por qué sumarse. La siguiente intervención debe revisar los resultados y decidir un presupuesto reducido para el notebook 03; no se ejecutó esa etapa.

Evidencia: [notebook ejecutado](notebooks/02_screening_features.ipynb), [protocolo y uso](README.md), [resultados](00_resultados/FE_SCREEN_20261130_185545_376826/), [configuración](00_resultados/FE_SCREEN_20261130_185545_376826/configuraciones.json), [manifiesto de entrenamiento](00_resultados/FE_SCREEN_20261130_185545_376826/manifiesto_entrenamiento.json) y [manifiesto de análisis](00_resultados/FE_SCREEN_20261130_185545_376826/manifiesto_analisis.json).
