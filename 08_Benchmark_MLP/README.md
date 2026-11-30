# Fase 08 — Redes neuronales MLP y aporte incremental

La fase compara tres MLP globales con los boosters ajustados y Random Forest, y después evalúa el aporte incremental de MLP_S mediante nueve mezclas de pesos fijos. Se utilizan únicamente las 117 043 filas de desarrollo, con 14 predictores y los cinco folds históricos. No se cargan el holdout local ni el test de Kaggle, ni se modifican submissions.

## Notebooks y resultados

| Notebook | Ejecución UTC | Resultado principal |
|---|---|---|
| [01: benchmark MLP](notebooks/01_benchmark_mlp.ipynb) | `MLP_20261130_025939_587466` | MLP_S: AUC CV 0.913315; supera RF y queda por debajo de los tres boosters |
| [02: aporte de MLP_S](notebooks/02_aporte_incremental_mlp_s.ipynb) | `APORTE_MLPS_20261130_032221_820985` | 90 % XGBP_06 + 10 % MLP_S: AUC CV 0.918947, delta +0.000224 |
| [03: optimización de ponderaciones](notebooks/03_optimizacion_ponderaciones_ensemble.ipynb) | `PESOS_MLPS_20261130_144052_952531` | Máximo 17 % MLP_S: 0.918994; candidata 15 %: 0.918988 |
| [04: blending comparativo](notebooks/04_blending_comparativo_boosters.ipynb) | `COMP_BLEND_20261130_150415_289461` | LightGBM recibe más aporte incremental; se conserva XGBoost 85/15 |

Las dos primeras ejecuciones comenzaron el 29/11/2026 a las 21:59 y 22:22, hora de Lima, respectivamente. El benchmark completó 15 selecciones internas y 15 reajustes externos en 561.6 segundos. La primera continuación calculó nueve mezclas y 1 000 réplicas bootstrap en unos 10 segundos, sin ajustar modelos o pesos. La búsqueda de ponderaciones y la comparación entre boosters se completaron el 30/11/2026.

| Modelo | AUC CV medio | DE entre folds | Log loss OOF | Brier OOF |
|---|---:|---:|---:|---:|
| XGBP_06 | 0.918723 | 0.002804 | 0.260044 | 0.074719 |
| CAT_07 | 0.918559 | 0.002966 | 0.260671 | 0.074907 |
| LGB_06 | 0.918361 | 0.002948 | 0.260807 | 0.074986 |
| MLP_S | 0.913315 | 0.002931 | 0.273064 | 0.078366 |
| MLP_M | 0.912871 | 0.003191 | 0.273642 | 0.078569 |
| MLP_L | 0.911523 | 0.003246 | 0.275336 | 0.078937 |
| RandomForest_300 | 0.909422 | 0.002546 | 0.287928 | 0.084421 |

**Observaciones:** las tres redes superan globalmente a Random Forest, pero no a los boosters, ni en los grupos principales ni en sus intersecciones. Todas las pérdidas son finitas; los 15 ajustes internos se detuvieron por paciencia antes de 150 épocas. Las mayores redes aumentaron ajuste y brecha sin mejorar AUC externo.

La mezcla principal aumenta AUC en cinco folds y reduce log loss OOF a **0.259891** y Brier a **0.074662**. El intervalo bootstrap condicional del delta de AUC es **[+0.000149, +0.000309]**. Las nueve mezclas mejoran AUC frente a sus boosters; el 20 % con XGBoost obtiene más AUC pero empeora ligeramente log loss respecto al booster solo.

**Inferencia:** MLP_S tiene aporte complementario en estas OOF pese a rendir peor individualmente. La mejora es pequeña y no constituye validación independiente. Se conserva como componente candidato, sin elegir peso final ni justificar todavía especialización neuronal o TabM.

Conclusiones consolidadas por etapa: [benchmark](02_conclusiones.md#benchmark-mlp), [aporte incremental](02_conclusiones.md#aporte-incremental), [optimización de ponderaciones](02_conclusiones.md#optimizacion-ponderaciones) y [blending comparativo](02_conclusiones.md#blending-comparativo).

## Archivos necesarios

`02_conclusiones.md` es el único documento de conclusiones de la fase. Reúne una síntesis vigente y los cuatro análisis completos, con enlaces por etapa desde cada notebook.

```text
08_Benchmark_MLP/
|-- README.md
|-- 02_conclusiones.md
|-- requirements_torch.txt
|-- notebooks/
|   |-- 01_benchmark_mlp.ipynb
|   |-- 02_aporte_incremental_mlp_s.ipynb
|   |-- 03_optimizacion_ponderaciones_ensemble.ipynb
|   `-- 04_blending_comparativo_boosters.ipynb
|-- soporte/
|   |-- benchmark_mlp.py
|   |-- analisis_mlp.py
|   |-- aporte_mlp_s.py
|   |-- optimizacion_ensemble.py
|   `-- blending_comparativo.py
`-- 00_resultados/
    |-- MLP_20261130_025939_587466/
    |-- APORTE_MLPS_20261130_032221_820985/
    |-- PESOS_MLPS_20261130_144052_952531/
    `-- COMP_BLEND_20261130_150415_289461/
```

Cada ejecución conserva **un único `configuracion.json` que su notebook carga y contrasta con el código**, junto con tablas, OOF y gráficos. El benchmark conserva además índices de folds, historiales, modelos y transformadores. Los notebooks 03 y 04 cargan también `manifiesto.json` para recuperar selección, procedencia y huellas de integridad. La documentación de entorno y método está en este README.

Los cinco módulos de soporte son dependencias funcionales de los notebooks. Los notebooks conservan sus comprobaciones, análisis y resultados ejecutados. Por defecto leen los resultados persistidos; `REENTRENAR`, `EJECUTAR_NUEVA_PRUEBA`, `REPETIR_BUSQUEDA` y `REPETIR_COMPARACION` permanecen en `False`. Activarlos inicia otra ejecución con identificador nuevo. El entrenamiento y las mezclas iniciales documentan nuevos contextos en este README; las últimas dos pruebas los conservan en sus manifiestos consumidos por los notebooks.

| Módulo | Dependencia en los notebooks |
|---|---|
| `benchmark_mlp.py` | Notebook 01: fuentes, entrenamiento opcional, preprocesamiento e inferencia; funciones comunes utilizadas por los otros módulos |
| `analisis_mlp.py` | Notebook 01: repetición opcional del análisis; funciones de segmentos y pérdidas utilizadas por el notebook 02 |
| `aporte_mlp_s.py` | Notebook 02: mezclas fijas, bootstrap y comprobaciones de las predicciones persistidas |
| `optimizacion_ensemble.py` | Notebook 03: rejillas gruesa/fina, estabilidad, diagnóstico de finalistas e integridad |
| `blending_comparativo.py` | Notebook 04: reutilización de mezclas, comparación entre boosters y contrastes de aporte |

Los modelos `.pt`, transformadores `.joblib`, índices `.npz` y CSV por observación permanecen locales y excluidos de Git. Las OOF individuales conservan `row_index`, `ID`, `RECARGA`, `EDAD`, `ANTIG`, `fold` y `probabilidad`; el archivo conjunto conserva una columna por modelo o mezcla. No se promedian folds. El modelo y transformador de cada fold permiten reproducir sus predicciones.

## Entorno y uso

Desde la raíz del proyecto, con la `.venv` de Python 3.13.3:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r 08_Benchmark_MLP/requirements_torch.txt
```

Se utilizó una rueda oficial CUDA precompilada, sin compilar bibliotecas. Las versiones originales registradas fueron:

| Componente | Versión |
|---|---|
| torch | 2.11.0+cu128 |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| matplotlib | 3.11.2 |

GPU: NVIDIA GeForce RTX 3070, 8 GiB; driver 621.40; runtime CUDA 12.8. Cuatro hilos CPU. Float32, sin AMP ni TF32; algoritmos deterministas y `CUBLAS_WORKSPACE_CONFIG=:4096:8`. El resto de dependencias queda fijado en los dos requirements. Otro dispositivo o versión no garantiza identidad bit a bit.

Para repetir solo el análisis sobre OOF guardadas:

```powershell
python 08_Benchmark_MLP/soporte/analisis_mlp.py --run 08_Benchmark_MLP/00_resultados/MLP_20261130_025939_587466
```

Para comprobar las mezclas sin ejecutar otra prueba:

```powershell
python 08_Benchmark_MLP/soporte/aporte_mlp_s.py --verificar
```

El notebook 01 comprueba configuración, IDs, folds, aislamiento de escaladores, épocas elegidas y recarga de los 15 modelos externos. El notebook 02 comprueba la fórmula de nueve mezclas, las 65 métricas por fold y los intervalos bootstrap. La recarga original reprodujo todas las OOF externas con diferencia máxima 0.0, tolerancia absoluta 1e-7; no se repitió el entrenamiento completo para probar identidad entre ejecuciones.

Para inferencia de **un fold** persistido, sin entrenar ni construir ensembles:

```python
import sys
sys.path.insert(0, '08_Benchmark_MLP/soporte')
from benchmark_mlp import predict_saved
p = predict_saved(carpeta_del_fold, dataframe_con_los_14_predictores)
```

## Decisiones metodológicas

Estas decisiones se fijaron antes de consultar resultados neuronales externos.

| Arquitectura | Capas ocultas | Dropout entre capas ocultas |
|---|---|---:|
| MLP_S | 64 → 32 | 0.10 |
| MLP_M | 128 → 64 → 32 | 0.15 |
| MLP_L | 256 → 128 → 64 | 0.20 |

- **Alcance:** tres arquitecturas predefinidas, cinco folds, 15 selecciones internas y 15 reajustes externos. Sin búsqueda adicional, ensembles, ingeniería de características ni submissions.
- **Fuente de datos:** solo `00_data/split_80_20/train.csv`, 117 043 filas. Los roles de test local y test de Kaggle se verifican mediante metadatos; sus archivos no se abren. Tampoco se carga el train original completo.
- **Folds externos:** se recuperan de `oof_predicciones_diagnostico.csv` de la fase 05. Se comprueban ID, etiqueta, orden y coincidencia exacta con los cinco folds estratificados históricos, semilla 42. No se cambia la asignación.
- **Segmentos:** nuevos `ANTIG <= 3`, medios `3 < ANTIG <= 12`, antiguos `ANTIG > 12`; `EDAD == 80` y demás edades. Se conservan las seis intersecciones. Son diagnósticos posteriores al ajuste global, no rutas de entrenamiento.
- **Entrada:** 14 predictores originales en el orden del esquema histórico. ID y RECARGA se excluyen. No hay faltantes en desarrollo; se incluye imputación de mediana para tener un procedimiento persistido y explícito. Si una variable estuviera completamente vacía en un ajuste, se conserva con `keep_empty_features=True`. Infinitos provocan una interrupción, no una sustitución silenciosa.
- **Extremos:** se describen ceros, cuantiles y máximos sin recortar, transformar logarítmicamente ni eliminar filas. StandardScaler se aplica a las 14 variables, incluidas las binarias. Los extremos pueden seguir siendo difíciles para una MLP; se registra como limitación de este baseline.
- **Aislamiento interno:** 20 % estratificado del entrenamiento externo, con semilla `4200 + fold`. Se ajustan imputación y escalado solo en el 80 % interno. La subdivisión es común a las tres arquitecturas; se guardan índices exactos.
- **Selección de épocas:** mínimo estricto de BCE en validación interna, paciencia 15, máximo 150, sin min_delta adicional. BCE se elige por coherencia con la función de pérdida y la evaluación probabilística. El AUC interno se registra, pero no selecciona épocas. Empates exactos conservan la primera época. Alcanzar el límite no equivale a haber encontrado el óptimo.
- **Reajuste externo:** inicialización nueva, semilla `20000 + fold`, preprocesamiento reajustado sobre todo el entrenamiento externo, exactamente las épocas elegidas internamente. No se consulta OOF para decidir duración ni arquitectura. Aumentar la muestra cambia el número de pasos por época; este procedimiento práctico no garantiza que el óptimo interno se transfiera de forma exacta.
- **Redes:** ReLU; logits; dropout exclusivamente entre capas ocultas; AdamW, LR 0.001, weight decay 0.0001, batch 512, BCEWithLogitsLoss sin ponderación ni remuestreo. No hay dropout en la salida ni sigmoid dentro del modelo. No se usa scheduler, AMP ni TF32.
- **Semillas:** selección `10000 + fold`, reajuste `20000 + fold`, mismas fórmulas entre arquitecturas. Se fijan Python, NumPy y PyTorch; algoritmos deterministas y configuración cuBLAS. Esto permite reproducibilidad en el entorno registrado, no garantiza identidad bit a bit entre distintas GPU, versiones o plataformas.
- **Métricas:** probabilidades convertidas a float64 para pérdidas comparables; desviación entre folds con `ddof=1`, como en las fases 06–07. AUC de ajuste se calcula en todas las aproximadamente 93 634 filas del entrenamiento externo con el modelo reajustado y dropout desactivado. Es una medición resustitutiva, no otra validación. La brecha es ajuste menos AUC externo del mismo fold. Las cinco muestras de ajuste se solapan.
- **Referencias:** XGBP_06, CAT_07 y LGB_06, ganadores de sus búsquedas previas, más RandomForest_300. Se verifican hashes, orden y folds de sus OOF. Solo se recalculan métricas sobre predicciones congeladas; no se cargan modelos ni se usan métricas de holdout/submission para este benchmark. El modelo final de una submission fue entrenado con más datos y no es una referencia OOF válida.
- **Comparabilidad:** los boosters ya se seleccionaron sobre esta CV, por lo que su ranking puede tener optimismo de selección. Las redes tienen selección de épocas interna, pero comparar tres arquitecturas sobre estas OOF también reutiliza desarrollo. No es una estimación independiente posterior a la selección ni CV anidada de toda la investigación. Tiempos históricos de árboles y tiempos neuronales actuales no son un benchmark controlado de hardware.
- **Complementariedad:** correlaciones, residuos, diferencias y desacuerdos con boosters; análisis descriptivo sin ajustar mezclas. Correlación menor puede reflejar ruido, sesgo o escala. Casos extremos se seleccionan retrospectivamente, no constituyen una muestra representativa ni evidencia causal.
- **Persistencia:** se guardan checkpoint interno, modelo de reajuste y dos transformadores por fold, configuración, semillas, historiales y OOF por fila en orden original. Cada modelo externo se recarga y reproduce su fold con tolerancia absoluta 1e-7; esto no implica haber repetido todo el entrenamiento.
- **Fuentes técnicas:** [instalación oficial de PyTorch](https://pytorch.org/get-started/locally/), [reproducibilidad](https://docs.pytorch.org/docs/stable/notes/randomness.html). Se utiliza una rueda CUDA precompilada, sin compilación local.

## Protocolo del aporte incremental

### Pregunta y alcance

¿Añadir una proporción pequeña de las probabilidades de MLP_S mejora la discriminación y las pérdidas de los boosters ajustados? Este experimento continúa el benchmark, cuyo alcance original no incluía mezclas. No modifica sus resultados ni sus conclusiones retrospectivas.

Se reutilizan las OOF de `MLP_20261130_025939_587466`, con cinco folds históricos, mismos IDs, etiquetas y orden. No se cargan datasets de holdout o Kaggle, ni se ajustan modelos base. Las probabilidades se combinan en float64, sin transformación de logits, recalibración o entrenamiento por segmento.

### Comparación principal fijada antes de calcular mezclas

- Referencia: XGBP_06, líder previo de AUC CV.
- Candidato: **90 % XGBP_06 + 10 % MLP_S**.
- Métrica principal: diferencia de AUC medio en los cinco folds respecto de XGBP_06.
- Métricas secundarias: AUC OOF agrupado, log loss y Brier OOF; diferencias por fold y población.
- Interpretación: mejora observada si el delta de AUC es positivo; estabilidad descriptiva según signo en los cinco folds y coherencia de las pérdidas. No se declara éxito independiente ni superioridad poblacional por un máximo de desarrollo.

La proporción del 10 % es una decisión exploratoria conservadora, porque MLP_S tiene menor desempeño individual y alta correlación con los boosters. No procede de optimizar mezclas. Las OOF y las métricas de los modelos individuales ya se habían examinado; esta preespecificación evita ajustar pesos al resultado de las mezclas, pero no crea una muestra independiente.

### Sensibilidad acotada

Se evalúan también proporciones **5 % y 20 % de MLP_S**, y las mismas tres proporciones frente a **CAT_07 y LGB_06**. Total: nueve mezclas fijas, tres boosters individuales y MLP_S como contexto. No se amplía la rejilla, no se combinan boosters entre sí y no se elige un peso final ni se prepara una submission.

### Incertidumbre de la comparación principal

Bootstrap pareado estratificado por fold externo y clase, **1 000 réplicas, semilla 31042**. Se remuestrean filas con reemplazo dentro de cada estrato, conservando el tamaño y usando los mismos recuentos para referencia y candidato. Se informa el intervalo percentil 2.5–97.5 % de los deltas de AUC medio, log loss y Brier. El AUC ponderado trata empates con crédito 0.5, igual que ROC AUC.

El bootstrap es **condicional a estas probabilidades congeladas**. No vuelve a entrenar redes o árboles, no estima la variabilidad de entrenamiento y no resuelve el solapamiento de los entrenamientos de CV, la selección previa de boosters y MLP_S, ni la reutilización de desarrollo. Supone filas independientes; duplicados de predictores o dependencias entre clientes pueden limitarlo. El intervalo no es una validación independiente ni una prueba ajustada por todas las decisiones de investigación. Las comparaciones secundarias son descriptivas y múltiples; no se les atribuye confirmación estadística.

No se seleccionan pesos dejando fuera un fold de las OOF y se presenta ese resultado como validación anidada: las predicciones base de las otras filas pueden proceder de modelos entrenados con las etiquetas del fold excluido. Una evaluación posterior de pesos aprendidos requiere un diseño adicional que aísle también a los modelos base.

### Diagnósticos y artefactos

Se reutilizan las definiciones originales: nuevos ANTIG ≤3, medios >3–12, antiguos >12, EDAD=80, otras edades y seis intersecciones. Se informan tamaños, positivos, negativos, prevalencia, AUC, log loss y Brier; cambios frente al booster correspondiente y consistencia por fold. No se ajustan pesos diferentes por grupo.

Se guardan las configuraciones utilizadas por los notebooks, métricas, réplicas bootstrap, OOF de mezclas alineadas, gráficos, notebook ejecutado e interpretación en español. El contexto de ejecución se documenta aquí; las comprobaciones se realizan en los notebooks. Las pruebas conservan los modelos base y sus predicciones originales, sin nuevos entrenamientos ni envíos a Kaggle. La publicación del código se gestiona por separado de la ejecución experimental.

## Fuentes y trazabilidad

Los datos de desarrollo y los folds se contrastan con las fuentes históricas de las fases 05–07. Los boosters son los finalistas ajustados de la fase 07; Random Forest proviene de la fase 06. Sus modelos no se reentrenaron.

| Modelo | Ejecución de origen |
|---|---|
| XGBP_06 | `07_Optimizacion_de_modelos/00_resultados/TUNE_XGBP_20261124_233009_832989` |
| CAT_07 | `07_Optimizacion_de_modelos/00_resultados/TUNE_CAT_20261124_234135_611252` |
| LGB_06 | `07_Optimizacion_de_modelos/00_resultados/TUNE_LGB_20261124_234417_886315` |
| RandomForest_300 | `06_Modelos_avanzados/00_resultados/RUN_20261124_191946_164533` |

Huellas SHA-256 de datos y predicciones de referencia:

| Archivo | SHA-256 |
|---|---|
| `00_data/split_80_20/train.csv` | `4b492fc25630427e2c84ccc46ac4cfbce6bc57c71997282e44587acd2ce7f286` |
| `05_Evaluacion_errores_SUB_001/00_resultados/oof_predicciones_diagnostico.csv` | `15eb738e2c1c55dba83c8c86bb30c65635f9853dc4333312a84293cf3766a50b` |
| `08_Benchmark_MLP/00_resultados/MLP_20261130_025939_587466/predicciones_oof.csv` | `feb7badd2059f5fc371b970e54b9769de3992e2506be6d8c39d87410e64ddc84` |
| `08_Benchmark_MLP/00_resultados/MLP_20261130_025939_587466/comparacion_general.csv` | `f0ca39315a06a8a4bf97612f21f6addb6f4b9cd0dacc284d2edf090a8abe76e4` |
| `08_Benchmark_MLP/00_resultados/MLP_20261130_025939_587466/metricas_por_fold.csv` | `90e92c07078fd4488d4e362992b6d2f9d4d54ed39847fe7f808fbfab5e955a3c` |

Las tres últimas huellas se comprueban antes de reutilizar las predicciones del benchmark para las mezclas. Las comprobaciones restantes se realizan sobre los datos y artefactos que consume cada notebook, sin reportes auxiliares persistidos. No se ejecutaron entrenamientos ni experimentos nuevos al consolidar esta documentación.

## Optimización de ponderaciones: protocolo del notebook 03

Se amplía la búsqueda exclusivamente para XGBP_06 + MLP_S con las OOF congeladas, sin modificar los dos experimentos anteriores. La referencia principal es 90/10 y el objetivo es el AUC medio de los cinco folds históricos. Se incluyen ambos modelos individuales como extremos.

1. Búsqueda gruesa: 21 pesos de MLP_S entre 0 y 1, paso 0.05.
2. Refinamiento a paso 0.01 alrededor de todos los máximos locales cuyo AUC esté a no más de 0.0001 del mejor punto grueso, y de todos los puntos gruesos a no más de 0.00005. Se amplía cada punto en ±0.05, se fusionan intervalos solapados y se conservan regiones separadas. No se presupone unimodalidad ni se explora precisión mayor.
3. Se registra el máximo observado, con desempate exacto por menor log loss y luego menor peso. Se informa también una región competitiva con media a no más de 0.00001 del máximo y pérdida de AUC respecto al óptimo individual de cada fold no mayor que 0.00005. Este segundo criterio es un límite descriptivo de *regret*, no incertidumbre estadística.
4. Como candidata se toma el menor log loss dentro de esa región, con desempate por menor peso. Si la intersección es vacía, dentro de la banda de AUC medio se minimiza el peor regret por fold, luego log loss y peso. Se documenta explícitamente si se usa esta alternativa.
5. Se calcula el bootstrap pareado anterior para el máximo observado y la candidata si difieren: 1 000 réplicas, semilla 31042, estratos por fold y clase. Es condicional a OOF congeladas y **no corrige el sesgo por seleccionar el peso usando esas mismas OOF**, ni incluye incertidumbre de entrenamiento.

Los umbrales se fijaron antes de ejecutar esta búsqueda. Las métricas por población y la descomposición dentro/entre grupos son diagnósticos; no se ajustan pesos por segmento. Se guardan configuración, métricas de todos los pesos, OOF de finalistas y gráficos. El notebook carga `manifiesto.json` para recuperar la selección, las regiones refinadas y las huellas de integridad solicitadas para este experimento. No se crean reportes de ejecución separados.

Esta búsqueda es exploratoria sobre desarrollo reutilizado. No se reentrena, no se usa holdout ni test de Kaggle, no se recalibran probabilidades y no se realiza una submission, commit o push automáticamente.

## Resultados de la optimización de ponderaciones

La ejecución [PESOS_MLPS_20261130_144052_952531](00_resultados/PESOS_MLPS_20261130_144052_952531/) evaluó **41 pesos**: 21 gruesos y 20 nuevos al refinar [0.05, 0.30]. El máximo observado corresponde a **83 % XGBP_06 + 17 % MLP_S**, con AUC CV **0.918994218**. El 18 % difiere en apenas 0.000000029 de AUC; no se justifica interpretar el máximo como un peso poblacional preciso.

La región competitiva bajo los umbrales fijados es **15–21 % de MLP_S**. La regla recomienda **85/15** como candidata para el siguiente baseline experimental: AUC CV **0.918987914**, **+0.000040900 frente a 90/10**, con mejora en cinco folds y pérdida de solo 0.000006305 frente al máximo observado. Los mejores pesos individuales por fold son 22 %, 15 %, 16 %, 17 % y 19 %.

El compromiso es explícito: 85/15 tiene log loss **0.259940244** y Brier **0.074668579**, ligeramente peores que 90/10 (0.259890511 y 0.074661824), aunque mejores que XGBP_06 solo. Los mínimos de log loss y Brier en la rejilla aparecen con 9 % y 11 % de MLP_S. El AUC por población no mejora en todas las intersecciones.

El bootstrap condicional del delta de AUC frente a 90/10 da aproximadamente **[+0.000005, +0.000081] para 85/15** y **[−0.000002, +0.000104] para 83/17**. No corrige la selección de pesos en estas OOF ni incluye incertidumbre de entrenamiento. No se presenta como confirmación independiente. Se recomienda detener el afinamiento y validar posteriormente la candidata congelada o el procedimiento completo con aislamiento adecuado.

La [interpretación completa](02_conclusiones.md#optimizacion-ponderaciones) y el [notebook 03](notebooks/03_optimizacion_ponderaciones_ensemble.ipynb) incluyen la curva completa, top diez, pérdidas, poblaciones, descomposición del AUC y limitaciones. Para verificar esta ejecución sin repetir la búsqueda:

```powershell
python 08_Benchmark_MLP/soporte/optimizacion_ensemble.py --verificar 08_Benchmark_MLP/00_resultados/PESOS_MLPS_20261130_144052_952531
```

## Protocolo del blending comparativo: notebook 04

La extensión compara únicamente los pesos 10 %, 15 % y 20 % de MLP_S con XGBP_06, CAT_07 y LGB_06. Son nueve mezclas fijas, cuatro modelos individuales de referencia y XGBoost 83/17 como contexto del máximo observado. El baseline principal es XGBoost 85/15. No se refina ninguna rejilla ni se ajustan modelos o pesos.

Se reutilizan las OOF existentes cuando coinciden ID, etiqueta, fold y fórmula exacta con las cuatro fuentes base congeladas. Para los resultados del notebook 03 se contrastan además las huellas del manifiesto original. Solo CatBoost 85/15 y LightGBM 85/15 requieren calcular una combinación que no estaba persistida. Las métricas previas se contrastan antes de reutilizarlas; las diferencias respecto del nuevo baseline se calculan en esta comparación.

Se informan AUC CV medio, desviación muestral, AUC agrupado, pérdidas, deltas y número de folds que mejoran al booster propio, al baseline y a ambos simultáneamente. La comparación por población usa las definiciones originales, sin modificar pesos. Se distingue explícitamente mayor incremento sobre el booster propio de mayor AUC absoluto del ensemble.

Para determinar si cambia la ganancia neuronal entre algoritmos se fija el peso común del 15 %. Se reutiliza el bootstrap pareado por fold y clase, 1 000 réplicas y semilla 31042, con los mismos remuestreos para las tres familias. Se comparan las ganancias `(AUC mezcla − AUC booster)` mediante contrastes LightGBM−XGBoost, CatBoost−XGBoost y LightGBM−CatBoost. Los intervalos son condicionales a puntuaciones congeladas, no incorporan entrenamiento ni corrigen selección previa o multiplicidad; no establecen superioridad poblacional independiente.

Para decidir continuidad se mantiene la tolerancia descriptiva de AUC **0.00001** del notebook 03. Entre las nueve mezclas a esa distancia del mejor AUC se priorizan menor log loss y luego Brier. La referencia 83/17 se presenta como contexto, no como una décima combinación candidata. Esta regla se fija antes de calcular las dos mezclas nuevas. No se ejecutan aprendizaje residual, calibración, segmentación, stacking, submissions, commit o push en esta extensión.

## Resultados del blending comparativo

La ejecución [COMP_BLEND_20261130_150415_289461](00_resultados/COMP_BLEND_20261130_150415_289461/) comparó nueve mezclas y cinco referencias en **23.4 segundos**. Se reutilizaron siete mezclas y las cinco referencias; solo CatBoost 85/15 y LightGBM 85/15 requirieron combinaciones nuevas. No se ajustaron modelos o pesos adicionales.

**LightGBM recibe el mayor aporte incremental**, pero **XGBoost conserva el mayor AUC absoluto**. Al mismo peso neuronal del 15 %, LightGBM gana 0.000399754 de AUC respecto a su booster, CatBoost 0.000302241 y XGBoost 0.000265172. Todas las nueve mezclas superan a su booster individual en cinco folds.

Ninguna mezcla de CatBoost o LightGBM supera el baseline común de AUC CV **0.918987914**. XGBoost 80/20 alcanza **0.918990161**, una mejora de apenas **0.000002247**, con victoria en dos folds y pérdidas mayores. La referencia previa 83/17 sigue en 0.918994218, también con pérdidas mayores que 85/15. La regla de equivalencia práctica y pérdidas **conserva XGBoost 85/15**.

Los contrastes bootstrap de ganancias al 15 % son compatibles con mayor aporte a LightGBM en estas OOF; la diferencia CatBoost–XGBoost no queda separada de cero. Los intervalos son condicionales, sin corrección por selección o multiplicidad. Por población, CatBoost presenta algunas mejoras de AUC entre nuevos de otras edades y retrocesos en EDAD=80; no aparece una alternativa uniformemente superior ni con mejores pérdidas.

La [interpretación completa](02_conclusiones.md#blending-comparativo) responde las cinco preguntas de continuidad. Se cierra la extensión de blending manteniendo el baseline; no se inicia aprendizaje residual automáticamente. Para verificar sin repetir la comparación:

```powershell
python 08_Benchmark_MLP/soporte/blending_comparativo.py --verificar 08_Benchmark_MLP/00_resultados/COMP_BLEND_20261130_150415_289461
```
