# 06 — Comparación de modelos avanzados

Objetivo: mejorar ROC AUC con experimentos acotados, comparables y orientados por ROI.

**Estado: evaluación inicial completada.** Los tres experimentos tienen resultados exportados; la siguiente fase requiere una hipótesis de optimización concreta.

| Orden | Notebook | Estado | Resultados |
|---|---|---|---|
| 01 | [Árboles y Random Forest](notebooks/01_arboles_y_random_forest.ipynb) | Ejecutado e interpretado | [RUN_20261124_191946_164533](00_resultados/RUN_20261124_191946_164533/) |
| 02 | [LightGBM, CatBoost y XGBoost](notebooks/02_boosting_lightgbm_catboost_xgboost.ipynb) | Ejecutado e interpretado | [BOOST_20261124_205929_062145](00_resultados/BOOST_20261124_205929_062145/) |
| 03 | [Bosques paralelos, Extra Trees y DART](notebooks/03_bosques_paralelos_extra_trees_y_dart.ipynb) | Ejecutado e interpretado | [ALT_20261124_224117_873478](00_resultados/ALT_20261124_224117_873478/) |

Los tres experimentos comparten 117 043 filas de desarrollo, 14 predictores y `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. El holdout y las submissions quedan fuera del benchmarking. Las referencias OOF se reutilizan comprobando ID, etiquetas, asignaciones y hashes.

| Configuración evaluada | AUC CV medio |
|---|---:|
| XGBoost paralelo 300×5 | **0.918385** |
| LightGBM GBDT | 0.918190 |
| CatBoost | 0.917689 |
| XGBoost tradicional | 0.917621 |
| LightGBM DART | 0.916784 |
| Random Forest | 0.909422 |
| XGBoost bosque 300 | 0.901208 |
| Extra Trees | 0.856448 |

Son resultados guardados de configuraciones iniciales, no máximos de cada biblioteca. Las interpretaciones de los tres experimentos están al final de sus notebooks. El notebook 03 conserva salidas parciales de las celdas de ejecución; su sección 8 utiliza los CSV completos exportados. Cada carpeta de ejecución contiene configuración, versiones, métricas agregadas y predicciones OOF individuales; estas últimas no se versionan.

## Lectura del último experimento

**Observaciones:** XGBoost paralelo 300×5 obtiene AUC CV 0.918385 frente a 0.918190 de LightGBM GBDT: diferencia +0.000196, positiva en 3 de 5 folds. También reduce log loss de 0.261002 a 0.260301 y Brier de 0.075040 a 0.074768. Su brecha entre AUC de ajuste y validación es mayor: 0.019426 frente a 0.016664.

El ajuste acumulado fue 34.81 s para XGBoost paralelo y 3.20 s para el LightGBM histórico. XGBoost construyó 1500 árboles por fold y usó CUDA; LightGBM tradicional construyó hasta 300 y usó CPU. Se comparan configuraciones y momentos distintos, por lo que esos tiempos no permiten atribuir diferencias únicamente al hardware ni al paralelismo.

**Inferencia para la siguiente fase:** XGBoost paralelo aporta la mayor media observada, pero la magnitud y consistencia de la ganancia no establecen una superioridad confirmada. LightGBM GBDT conserva un perfil favorable de ROI y debe permanecer como referencia junto con XGBoost paralelo. No se selecciona un modelo definitivo.

DART reduce la brecha a 0.005130, pero obtiene menor AUC CV (0.916784) y mayores pérdidas que GBDT, con 21.03 s de ajuste. Una brecha menor no basta para considerar mejor su generalización. El bosque XGBoost (0.901208) y Extra Trees (0.856448) tampoco mejoran las referencias relevantes con estas configuraciones.

En XGBoost paralelo, el AUC medio por fold dentro de nuevos, medios y antiguos es 0.814583, 0.912583 y 0.886191; en LightGBM es 0.813910, 0.912243 y 0.885892. Edad 80 y otras edades también quedan muy próximos entre ambos. Las diferencias pequeñas no demuestran por sí solas mejoras reproducibles; nuevos mantiene una discriminación interna inferior a medios y antiguos.

**Hipótesis abiertas:** podría existir margen con regularización, otras representaciones o segmentación por antigüedad. El resultado de nuevos no demuestra un techo de información ni la necesidad de modelos separados. También queda abierta una comparación que aísle presupuesto, muestreo y dispositivo en XGBoost; este experimento los combina y no identifica su aporte individual.

## Continuidad

La comparación inicial se cierra con tres ejecuciones documentadas. El experimento 03 completó 20 ajustes nuevos y reutilizó las referencias históricas de RF, LightGBM y XGBoost. No es necesario repetirlo para continuar: las tablas y OOF ya están guardadas. La siguiente decisión debe fijar una hipótesis y un criterio de mejora frente a las referencias actuales, sin ampliar simultáneamente semillas, variables y parámetros.

La [fase 07](../07_Optimizacion_de_modelos/README.md) completó el ajuste de los tres finalistas y su comparación conjunta. La operación posterior [SUB_002](../99_Submissions/SUB_002/README.md) seleccionó XGBP_06 mediante test local y obtuvo puntaje público 0.919 en Kaggle. Los resultados de esta fase se conservan como antecedentes y no se recalculan.

XGBoost utilizó CUDA en la RTX 3070; DART y Extra Trees utilizaron CPU. No se requiere compilar LightGBM ni instalar controladores. La [prueba de compatibilidad](00_resultados/gpu_compatibilidad_20261124.json) sigue siendo una prueba sintética, independiente de los tiempos del benchmarking. No se evaluó el holdout ni se realizaron nuevas submissions.

Los nombres y ubicación de `00_resultados` se preservan para no alterar la procedencia histórica. Los notebooks detectan la raíz del proyecto también desde su nueva subcarpeta. Las tablas agregadas permanecen idénticas; solo se actualizaron rutas de notebooks y hashes encadenados en los manifiestos, conservando sus versiones anteriores en [trazabilidad](../00_trazabilidad/README.md).
