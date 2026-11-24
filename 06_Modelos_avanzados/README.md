# 06 — Comparación de modelos avanzados

Objetivo: mejorar ROC AUC con experimentos acotados, comparables y orientados por ROI.

| Orden | Notebook | Estado | Resultados |
|---|---|---|---|
| 01 | [Árboles y Random Forest](notebooks/01_arboles_y_random_forest.ipynb) | Ejecutado e interpretado | [RUN_20261124_191946_164533](00_resultados/RUN_20261124_191946_164533/) |
| 02 | [LightGBM, CatBoost y XGBoost](notebooks/02_boosting_lightgbm_catboost_xgboost.ipynb) | Ejecutado e interpretado | [BOOST_20261124_205929_062145](00_resultados/BOOST_20261124_205929_062145/) |
| 03 | [Bosques paralelos, Extra Trees y DART](notebooks/03_bosques_paralelos_extra_trees_y_dart.ipynb) | Preparado, sin ejecutar | Creará una carpeta nueva con prefijo `ALT_` |

Los tres experimentos comparten 117 043 filas de desarrollo, 14 predictores y `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. El holdout y las submissions quedan fuera del benchmarking. Las referencias OOF se reutilizan comprobando ID, etiquetas, asignaciones y hashes.

| Mejor configuración de cada familia evaluada | AUC CV medio |
|---|---:|
| Random Forest | 0.909422 |
| LightGBM GBDT | **0.918190** |
| CatBoost | 0.917689 |
| XGBoost tradicional | 0.917621 |

Son resultados guardados de configuraciones iniciales, no máximos de cada biblioteca. Las interpretaciones y diferencias por segmento están al final de los notebooks 01 y 02. Cada carpeta de ejecución contiene configuración, versiones, métricas agregadas y predicciones OOF individuales; estas últimas no se versionan.

Para continuar: abrir el notebook 03 con la venv del proyecto y ejecutar manualmente de arriba abajo. Realizará 20 ajustes nuevos con las referencias históricas de RF, LightGBM y XGBoost. XGBoost utiliza CUDA si pasa su preflight sintético; DART y Extra Trees usan CPU. No se requiere compilar LightGBM ni instalar controladores. La [prueba de compatibilidad](00_resultados/gpu_compatibilidad_20261124.json) es sintética y no mide aceleración con los datos del concurso.

Los nombres y ubicación de `00_resultados` se preservan para no alterar la procedencia histórica. Los notebooks detectan la raíz del proyecto también desde su nueva subcarpeta. Las tablas agregadas permanecen idénticas; solo se actualizaron rutas de notebooks y hashes encadenados en los manifiestos, conservando sus versiones anteriores en [trazabilidad](../00_trazabilidad/README.md).
