# Fase 10 — Feature engineering

**Estado: fase cerrada para el concurso.** Diseño, screening, blending FE y combinación de familias completados y revisados. El notebook 01 utiliza exclusivamente desarrollo para diagnóstico; el 02 evaluó familias por separado y el 03 combinó componentes FE mediante OOF congeladas. El notebook 04 completó seis configuraciones cerradas y 33 ensembles; se recomienda omitir por ahora la ablación. No se consultaron conjuntos reservados. La ablación se omite por bajo retorno esperado. La fase 11 completó y revisó por separado la reoptimización selectiva de las representaciones elegidas.

El [notebook 01 ejecutado](notebooks/01_diseno_features.ipynb) presenta catálogo, controles, distribuciones completas, asociación descriptiva con RECARGA y comportamiento por las poblaciones históricas. Las [conclusiones únicas del diseño](02_conclusiones_diseno.md) distinguen observaciones, inferencias e hipótesis. La ejecución fijada es [FE_DISENO_20261130_182802_035968](00_resultados/FE_DISENO_20261130_182802_035968/), del 30/11/2026 a las 13:28, hora de Lima.

El [notebook 02 ejecutado](notebooks/02_screening_features.ipynb) completa las 29 configuraciones autorizadas y sus mezclas con componentes congelados. Las [conclusiones del screening](03_conclusiones_screening.md) responden las ocho preguntas y proponen candidatas para revisión. La ejecución [FE_SCREEN_20261130_185545_376826](00_resultados/FE_SCREEN_20261130_185545_376826/) comenzó a las 13:55, hora de Lima, y completó el entrenamiento en **38.9 minutos**.

## Resultado del screening y continuidad

| Modelo | Mejor familia individual | AUC CV individual | AUC CV de esa variante en ensemble |
|---|---|---:|---:|
| XGBP_06 | F04 | 0.919644163 | 0.919748548 |
| CAT_07 | F06 | **0.919749611** | **0.919823116** |
| LGB_06 | F06 | 0.919377090 | 0.919618239 |
| MLP_S | F07 adición | 0.916857804 | 0.919095236 |

El mejor ensemble observado en el screening mezcla **85 % CAT_07 + F06 y 15 % MLP_S original**. Supera al baseline global en **0.000835202** y en los cinco folds, con log loss **0.258537368** y Brier **0.074175162**. XGBoost + F06 tiene pérdidas ligeramente menores, con menor AUC; el criterio principal sigue siendo AUC. El máximo es una candidata exploratoria, no una sustitución operativa ni una evaluación independiente.

Se proponen **F04/F06 para los tres boosters** y **F07 adición/F06 para MLP_S** como candidatas principales. F03 mejora la red individual pero no su mezcla en la media, por lo que queda como reserva para discusión. Adición supera a sustitución de F07 en AUC individual por 0.000349989 y en cuatro folds; su ventaja en mezcla es menor, aproximadamente 0.000027745.

Las poblaciones matizan la decisión: CAT_07 + F06 mejora los cinco agregados históricos frente al global, pero pierde en edad 80 × nuevos. XGBoost + F04/F06 pierde en nuevos mientras mejora medios/antiguos. No se ajustan especialistas ni se convierten esos diagnósticos en reglas de entrenamiento.

Se recargaron los **145 modelos externos**, con diferencia máxima **0.0**, comprobando además muestras elegibles, escaladores, índices y épocas. Las referencias originales no se reentrenaron. No se modificaron las fórmulas aprobadas ni hubo instalaciones, búsquedas de pesos o submissions durante el screening. El blending posterior del notebook 03 se documenta más abajo como intervención separada.

## Baseline vigente y contexto

| Referencia verificada | AUC CV medio |
|---|---:|
| XGBP_06 | 0.918722741 |
| CAT_07 | 0.918559486 |
| LGB_06 | 0.918361444 |
| MLP_S | 0.913315117 |
| Horizontal 85/15 | **0.918987914** |

Se contrastaron los resultados arbóreos con la comparación de finalistas de la fase 07 y el benchmark de la fase 08, y el horizontal con la ejecución congelada de ponderaciones. El diseño retoma el diccionario, las dos iteraciones del EDA, el diagnóstico por poblaciones de la fase 05 y los resultados neuronales, de blending y residuales de las fases 08–09. El manifiesto registra sus huellas. No se usan modelos o predicciones del test de las submissions como entrada de esta fase.

## Familias y contratos

| Familia | Nuevas | Definición |
|---|---:|---|
| F01 | 1 | `ES_EDAD_80` |
| F02 | 1 | Pico en 28938.672875 segundos; `atol=1e-6`, `rtol=0` |
| F03 | 8 | Inactividad, activación, desactivación y persistencia de llamadas/MB |
| F04 | 4 | Deltas con signo en unidades originales y log1p |
| F05 | 13 | Tres segmentos históricos y diez interacciones explícitas |
| F06 | 5 | Totales de igual unidad, proporciones actuales y número de tráficos positivos |
| F07 | 6 | Log1p de cuatro tráficos, recarga anterior y antigüedad |

Son **38 características nuevas**. Las 14 originales se mantienen por defecto. Todas las familias en modo adición producen **52** columnas; con sustitución de F07 producen **46**. F07 sola produce 20 en adición o 14 en sustitución. Los nombres, fórmulas, fuentes, tipos, hipótesis y limitaciones están en `catalogo_features.json`; cada configuración tiene su esquema ordenado en `configuraciones.json`.

`feature_engineering.py` contiene únicamente transformaciones deterministas por fila y su catálogo. `controles_features.py` contiene los casos sintéticos y comprobaciones sobre desarrollo. `diagnostico_features.py` calcula tablas, gráficos, procedencia y comprobaciones de integridad. Los tres son dependencias funcionales del notebook; no hay scripts operativos de reporte ajenos a su ejecución.

El orden de activación no altera el orden de salida. F05 calcula sus dependencias desde las originales. F07 sustituye las seis columnas solo después de calcular las familias elegidas. Las entradas no se modifican, el índice y orden de filas se conservan y la salida excluye ID/RECARGA incluso si están presentes en el DataFrame de entrada.

Las entradas requieren los 14 predictores numéricos, finitos, no negativos y con indicadores originales válidos. No se aprende una imputación ni se toleran silenciosamente faltantes nuevos. Los denominadores nulos de F06 producen proporción cero; los estados/originales permiten distinguirlos de consumo exclusivamente anterior. Un desbordamiento produce un error explícito, sin clipping.

Las diferencias y proporciones de llamadas no deben interpretarse automáticamente como cambios reales: el pico anterior podría tener un origen de procesamiento desconocido. La edad 80 se conserva y no se interpreta automáticamente como faltante.

## Uso del módulo

Desde la raíz del proyecto, sin incluir ID ni objetivo como entradas predictivas:

```python
import sys
sys.path.insert(0, '10_Feature_engineering/soporte')
from feature_engineering import FeatureConfig, transform_features, feature_names

config = FeatureConfig(('F03', 'F05', 'F07'), f07_mode='add')
X_train = transform_features(train_predictores, config)
X_inferencia = transform_features(nuevos_predictores, config)
assert list(X_train.columns) == feature_names(config) == list(X_inferencia.columns)
```

Para reproducir una configuración persistida, se toman sus campos `families` y `f07_mode` y se construye el mismo `FeatureConfig`. El módulo no tiene `fit` ni guarda estadísticas poblacionales. El escalado, imputación u otros parámetros que se aprendan en experimentos posteriores deberán ajustarse dentro del fold, incluyendo su subdivisión de selección interna si corresponde.

El notebook 01 tiene `RECALCULAR=False`: abre la ejecución fijada, verifica hashes y muestra tablas y gráficos. Con `RECALCULAR=True` recalcula únicamente el diagnóstico en una carpeta nueva, sin sobrescribir resultados anteriores. No inicia modelos ni screening.

## Diagnóstico y hallazgos

- Se reprodujeron **35 296 edades 80** y **49 225 casos del pico**, todos los últimos en nuevos. No se cambió el criterio histórico.
- Las tasas de recarga por estado de MB cambian entre antigüedades; por ejemplo, MB 0 → 0 tiene 80.72 % en nuevos, 4.49 % en medios y 15.49 % en antiguos. Esto motiva evaluar interacciones, sin demostrar un efecto causal o ganancia incremental.
- El pico y nuevo × MB anterior cero tienen Spearman 0.994881. Se conservan ambos para posterior evaluación; no son columnas iguales.
- Totales, deltas, estados y logaritmos presentan redundancias algebraicas o de ranking. No se eliminaron automáticamente.
- Todos los predictores construidos son finitos. Algunas correlaciones por segmento no están definidas por constancia del indicador; no son NaN en los datos derivados.

Los continuos incluyen cuantiles, colas completas, estadísticos por clase y grupos descriptivos por signo con ceros separados. Los histogramas utilizan una escala visual con signo y bordes compartidos, sin cambiar datos ni descartar extremos. Los indicadores y otras variables discretas muestran frecuencias, positivos, negativos y tasas por valor en las doce poblaciones. No se interpretan asociaciones marginales como utilidad incremental.

## Artefactos e integridad del diseño

```text
10_Feature_engineering/
|-- README.md
|-- 02_conclusiones_diseno.md
|-- notebooks/01_diseno_features.ipynb
|-- soporte/
|   |-- feature_engineering.py
|   |-- controles_features.py
|   `-- diagnostico_features.py
`-- 00_resultados/FE_DISENO_20261130_182802_035968/
    |-- catalogo_features.json
    |-- configuraciones.json
    |-- manifiesto.json
    |-- metricas_*.csv
    `-- graficos/*.png
```

Se conservan **19 controles agrupados PASS**, 11 configuraciones, descriptivos para las 52 variables en 12 poblaciones, tablas por clase, frecuencias/intervalos, anomalías, sensibilidad al pico, 12 pares de alta correlación, identidades algebraicas y **53 gráficos**. Los casos sintéticos recorren los 128 subconjuntos de familias en ambos modos para probar independencia, sin crear familias nuevas ni evaluar combinaciones predictivas.

El manifiesto registra SHA-256 del train y las fuentes históricas, código, fuente del notebook —sin salidas—, configuración, tablas y gráficos. Se recupera exactamente la asignación histórica de folds, con ID y etiqueta alineados; no se genera una nueva partición. Los archivos históricos usados como fuentes se verifican al finalizar. No se persiste una matriz por observación: es reproducible mediante el módulo; los CSV individuales, si posteriormente se necesitaran, permanecerán excluidos de Git.

Se utilizó el entorno existente, sin instalaciones ni cambios en requirements. Las versiones efectivas están en el manifiesto. El aviso de deprecación de `float_precision` en pandas no cambia el diagnóstico; se conserva la lectura de precisión histórica para verificar la referencia decimal.

## Roadmap y estado de ejecución

1. **Notebook 02, completado:** screening incremental de F01–F07 sobre XGBP_06, CAT_07, LGB_06 y MLP_S, conservando sus hiperparámetros. Las 28 combinaciones iniciales se ampliaron, con autorización, a 29 al incluir F07 sustitución únicamente en la red.
2. **Notebook 03, completado y revisado:** blending de seis boosters FE con tres variantes neuronales; 18 candidatas con pesos 85/15 y cero entrenamientos.
3. **Notebook 04, completado y revisado:** seis combinaciones autorizadas, 45 ajustes y 33 ensembles OOF con pesos fijos.
4. **Notebook 05, omitido:** se cierra feature engineering sin ablación por bajo retorno esperado.
5. **Comparación posterior:** se traslada a la fase 11; no se crea otro notebook en fase 10.
6. **Fase 11, completada y revisada:** reoptimización selectiva de hiperparámetros; las ponderaciones permanecen 85/15 y no se optimizan en su notebook 01.

Los modelos podrán conservar conjuntos diferentes de características. El screening deberá valorar tanto el modelo individual como su aporte al blending con otros componentes congelados y OOF alineadas, usando los cinco folds históricos. Deberán separarse la selección interna de épocas neuronales y la validación externa, y mantener el preprocesamiento aprendido aislado.

Las hipótesis provienen de desarrollo reutilizado y de procesos temporales parcialmente documentados. Esta fase no aporta nuevas fuentes de información ni evaluación independiente. El diseño terminó antes de entrenar; el screening del notebook 02 se autorizó posteriormente como intervención separada. Sin optimización de parámetros, submissions, commit o push durante el screening.

## Protocolo del screening incremental

El [notebook 02](notebooks/02_screening_features.ipynb) evalúa **29 configuraciones**: siete familias independientes × cuatro modelos, más F07 sustitución únicamente en MLP_S. Son **145 ajustes externos**, más **40 selecciones neuronales internas**, sin reentrenar las referencias. Las fórmulas aprobadas de `feature_engineering.py` permanecen intactas.

La ejecución fijada es `FE_SCREEN_20261130_185545_376826`. Los parámetros completos de XGBP_06, CAT_07 y LGB_06 se recuperan de las selecciones de la fase 07, no se aproximan. Se conservan CUDA para XGBoost y MLP_S y CPU para CatBoost/LightGBM: se prioriza aislar el cambio de representación, sin agregar controles de backend ni instalaciones. Los tiempos históricos de CPU son de pocos segundos por fold; no se presupone una aceleración práctica de GPU para esas dos bibliotecas.

Las características se construyen en la precisión original antes de escalado o float32, verificando los 49 225 casos del pico en F02. Las redes usan exactamente las semillas y funciones de selección/reajuste de la fase 08, recuperando sus índices internos archivados. Cada variante selecciona nuevas épocas mediante BCE interna, reinicia la red y reajusta el preprocesador en todo el entrenamiento externo; el fold OOF solo evalúa.

La evaluación individual compara cada variante con su mismo modelo original. Para cada booster nuevo, la mezcla usa 85 % de sus OOF y 15 % de MLP_S original. Se compara con el ensemble original de ese booster y con el global XGBP_06 + MLP_S 85/15. Para cada red nueva, se congela XGBP_06 original al 85 %. No se cambian ponderaciones ni se juntan dos componentes modificados.

Antes de entrenar se fijó una clasificación práctica: **prometedora** con delta AUC CV >0.00005 y mejora en al menos cuatro folds; **perjudicial bajo la configuración actual** con delta <−0.00005 y pérdida en al menos cuatro; resto **incierta o prácticamente neutra**. El umbral organiza la revisión y no es una prueba de significación. Pérdidas, poblaciones, estabilidad y costo complementan el criterio principal sin vetar automáticamente una mejora de AUC.

`screening_features.py` reutiliza la infraestructura histórica y guarda modelos, preprocesadores, historiales y predicciones por fold. Cada fold completo y selector dispone de un comprobante con hashes y token del contexto experimental. Al reanudar se validan antes de recuperarlos; los artefactos incompletos no se declaran verificados. `analisis_screening.py` genera los dos rankings, métricas individuales y de mezclas, diagnósticos, descomposición y gráficos. Ambos son dependencias funcionales del notebook.

Para reanudar esta misma ejecución desde la raíz, únicamente si fuera necesario:

```powershell
.\.venv\Scripts\python.exe -B 10_Feature_engineering/soporte/screening_features.py --resume 10_Feature_engineering/00_resultados/FE_SCREEN_20261130_185545_376826
```

Los resultados completos se interpretan en [03_conclusiones_screening.md](03_conclusiones_screening.md). El blending del notebook 03 se completó posteriormente; las combinaciones de familias quedan para el notebook 04. Ninguna de esas etapas forma parte del screening histórico.

## Artefactos del screening y comprobación

Además de los artefactos del diseño se conservan dos módulos funcionales, `screening_features.py` y `analisis_screening.py`, el notebook 02 y el documento de conclusiones 03. En la ejecución de screening:

```text
FE_SCREEN_20261130_185545_376826/
|-- configuraciones.json              # 29 esquemas y parámetros históricos completos
|-- manifiesto_entrenamiento.json
|-- manifiesto_analisis.json
|-- particiones.npz                   # Índices externos e internos exactos
|-- predicciones_oof.csv              # Cuatro referencias + 29 variantes, alineadas por fila
|-- predicciones_ensembles.csv        # Tres referencias + 29 mezclas, pesos fijos
|-- historiales_neuronales.csv
|-- comparacion_general.csv
|-- metricas_*.csv                    # Folds, rankings, poblaciones, controles y costos
|-- graficos/*.png                    # Ocho visualizaciones de decisión
`-- modelos/<configuracion>/fold_<n>/
    |-- resultado.json               # Comprobante de fold terminado y hashes
    |-- predicciones.npz
    |-- modelo.joblib                # Booster, si corresponde
    |-- parametros_efectivos.json     # Booster, si corresponde
    `-- ...                          # Red, escaladores, selector, historiales y comprobante
```

Los checkpoints neuronales y transformadores mantienen el formato de la fase 08: `modelo.pt`, `preprocesador.joblib`, `seleccion_interna.pt`, `preprocesador_interno.joblib`, sus dos historiales y `seleccion.json`. Los comprobantes se consumen para verificar y reanudar, no son reportes operativos descartables. Modelos, arrays, OOF e historiales individuales permanecen locales y excluidos de Git; se versionan código, tablas agregadas, configuración, manifiestos y gráficos.

Las métricas incluyen 33 configuraciones individuales —cuatro originales y 29 variantes— y 32 ensembles —tres originales y 29 variantes—: **65 filas de resumen, 325 por fold y 1 170 diagnósticos poblacionales**. Las máscaras adicionales de pico y actividad anterior son solo diagnósticas. La descomposición del AUC se calcula para máximos por modelo y tipo más el global, reutilizando las funciones de la fase 05. La clasificación no es una prueba de significación; las pérdidas y el costo no vetan automáticamente una ganancia de AUC.

La recarga completa y auditoría ya se ejecutaron. Para comprobar huellas, alineación y métricas sin entrenar ni repetir inferencia de los 145 modelos:

```powershell
.\.venv\Scripts\python.exe -B 10_Feature_engineering/soporte/analisis_screening.py --run 10_Feature_engineering/00_resultados/FE_SCREEN_20261130_185545_376826 --verify
```

La opción adicional `--reload-models` repite únicamente inferencia y las comprobaciones de escaladores, sin entrenar. El notebook carga por defecto los artefactos terminados, con `REANUDAR_ENTRENAMIENTO=False`. Los tiempos de inferencia incluyen las predicciones de ajuste y validación necesarias para las métricas, según la convención histórica; las mezclas no implican un nuevo entrenamiento. Los tres selectores que llegaron a 150 épocas se documentan sin extender el límite.

## Notebook 03 — blending de componentes FE completado

El [notebook 03](notebooks/03_blending_componentes_fe.ipynb) fue ejecutado y sus resultados verificados. El [documento de conclusiones 04](04_conclusiones_blending_componentes.md) responde las seis preguntas y distingue máximo numérico de referencia recomendada. La ejecución es [FE_BLEND_COMPONENTES_20261130_211947_671969](00_resultados/FE_BLEND_COMPONENTES_20261130_211947_671969/), del 30/11/2026 a las 16:19, hora de Lima.

El máximo numérico es CAT_07 F06 + MLP_S F07 sustitución, AUC CV **0.919920824148**. Se recomienda provisionalmente **CAT_07 F06 + MLP_S F07 adición, 85/15**, con AUC CV **0.919920716528**, log loss **0.258171207** y Brier **0.074097457**. La diferencia de AUC entre ambas es aproximadamente 1.08e-7; adición mejora al screening en cinco folds frente a tres de sustitución y tiene menores pérdidas. La recomendación no altera el ranking numérico guardado ni el baseline operativo.

F07 añade valor local a los seis boosters FE en ambas modalidades. MLP_S F06, en cambio, empeora cuatro mezclas locales. Las interacciones son subaditivas para F06/F07 adición; F07 sustitución es superaditiva en cinco casos y aproximadamente aditiva en uno, según la tolerancia descriptiva. Esos signos no son efectos causales ni prueban qué ocurrirá al combinar familias dentro de un modelo.

En nuevos, adición prácticamente mantiene el AUC del screening y mejora edad 80 × nuevos; sustitución deteriora ambos. Ninguna variante domina todas las poblaciones. El efecto global es pequeño y seleccionado sobre desarrollo reutilizado, sin evaluación independiente. La auditoría de hashes, alineación, fórmulas y métricas pasó con cero modelos cargados y cero entrenamientos nuevos.

Se combinan XGBP_06/CAT_07/LGB_06 con F04 o F06, cada uno con MLP_S F06, F07 adición y F07 sustitución: **18 candidatas**, todas con `p = 0.85*p_booster_FE + 0.15*p_MLP_FE`. La referencia principal es **CAT_07 F06 + MLP_S original, AUC CV 0.919823116**; la global histórica conserva 0.918987914. Los seis boosters con la red original se recuperan del screening, con sus métricas y OOF verificadas.

La primera celda calcula y guarda los resultados cuando no existe una ejecución previa. Si ya existe una íntegra, la recupera; `RUN_ID` permite fijarla y `CREAR_NUEVA_EJECUCION=True` solicita otra carpeta sin sobrescribir anteriores. No se abre train.csv, test.csv o val.csv ni se carga ningún modelo; no se requieren instalaciones o benchmarks. El módulo reutiliza poblaciones y funciones métricas existentes sin importar la infraestructura de entrenamiento.

Además de las candidatas, se utilizan las cuatro esquinas por pareja para medir interacción descriptiva. Doce columnas de probabilidad ya existen —seis referencias FE, tres originales y tres esquinas XGBoost original + MLP FE— y se reutilizan. Se calculan seis esquinas auxiliares CatBoost/LightGBM originales + MLP FE solo para completar el contraste, **sin tratarlas como candidatas nuevas o ampliar la búsqueda**. El resumen tendrá 36 configuraciones únicas y 18 filas de ranking candidato.

Se persisten métricas por fold y agregadas, deltas frente a las tres referencias, interacciones, OOF, diagnósticos de finalistas y cinco gráficos: AUC, delta local e interacción en heatmaps, deltas por fold y comparación de AUC/pérdidas. Los finalistas descriptivos son los tres primeros y el mejor por algoritmo original, sin duplicados. Sus correlaciones de probabilidades/residuos no se interpretan automáticamente como complementariedad útil. La tolerancia ±0.00001 de interacción es descriptiva, no una prueba de significación ni causalidad.

Para revisar: abrir el notebook 03 con la venv existente. Por defecto recupera la ejecución íntegra y verifica sus resultados; no recalcula las mezclas en otra carpeta. Se conservan `configuraciones.json`, `comparacion_general.csv`, `metricas_*.csv`, `predicciones_oof.csv`, cinco gráficos y `manifiesto.json`. Las OOF permanecen excluidas de Git. Esa intervención terminó antes de preparar el notebook 04 y no modificó el baseline operativo.

## Notebook 04 — combinación de familias, ejecutado y revisado

El [notebook 04 ejecutado](notebooks/04_combinacion_features.ipynb) y sus [conclusiones revisadas](05_conclusiones_combinacion_features.md) corresponden a `FE_COMBINACION_20261130_215335_671010`, iniciada el 30/11/2026 a las 16:53, hora de Lima. Se completaron 45 ajustes y 33 mezclas; la invocación de entrenamiento registró 546.6 segundos. `soporte/combinacion_features.py` reutiliza el ajuste histórico; `soporte/analisis_combinacion_features.py` calcula comparaciones, interacciones y recargas. Los 30 modelos externos reprodujeron exactamente sus OOF. La revisión confirmó hashes y métricas desde las predicciones persistidas, sin repetir ajustes.

CAT F04+F06 lidera individualmente (AUC CV **0.919797243**), con mejora de solo +0.000047632 y tres folds frente a CAT F06. Las tres redes nuevas mejoran F07 individual en los cinco folds. El triple neuronal apenas supera a F06+F07 por 0.000001861; F03+F07 produce el mejor ensemble pese a su menor AUC individual.

El máximo nuevo **CAT F04+F06 + MLP F03+F07** alcanza **0.919998464**, Log Loss **0.258074779** y Brier **0.074071390**. Mejora +0.000077747 y tres folds frente al provisional. La alternativa **CAT F06 + MLP F03+F07** alcanza 0.919962760, con menores pérdidas y mejora en cuatro folds. Se conserva **CAT F06 + MLP F07 adición** como referencia experimental, reteniendo esas dos candidatas. Se recomienda omitir por ahora la ablación y discutir reoptimización selectiva; ninguna etapa posterior se inicia. La selección sigue siendo exploratoria sobre desarrollo reutilizado.

| Configuración | Familias | Predictores |
|---|---|---:|
| XGBP_F04_F06 | F04 + F06 | 23 |
| CAT_F04_F06 | F04 + F06 | 23 |
| LGB_F04_F06 | F04 + F06 | 23 |
| MLPS_F06_F07 | F06 + F07 adición | 25 |
| MLPS_F03_F07 | F03 + F07 adición | 28 |
| MLPS_F03_F06_F07 | F03 + F06 + F07 adición | 33 |

Se mantienen las 14 originales, fórmulas aprobadas, parámetros, semillas, cinco folds y subdivisiones internas. Las características se construyen antes de float32. Los índices, etiquetas e ID se verifican contra las OOF históricas; el metadato fold queda excluido de los predictores. Solo se usa `00_data/split_80_20/train.csv` como fuente de observaciones. Las redes seleccionan nuevas épocas mediante BCE interna, reinician pesos y reajustan el preprocesador sobre todo el entrenamiento externo. No se usan las OOF para early stopping.

Presupuesto cerrado: **15 ajustes externos de boosters, 15 selectores neuronales y 15 reajustes neuronales**, en total 45 ajustes. CUDA existente para XGBoost/MLP y CPU para CatBoost/LightGBM. Sin instalaciones, compilaciones, benchmarks, hiperparámetros nuevos o entrenamientos de referencias. Los comprobantes por fold y selector permiten recuperar resultados verificados y completar trabajos pendientes.

Las **33 mezclas** conservan 85/15: grupo A, tres boosters nuevos con F07 adición/sustitución históricas (6); grupo B, tres redes nuevas con los seis boosters FE históricos (18); grupo C, tres boosters nuevos con tres redes nuevas (9). No hay mezclas de múltiples boosters. Se comparan con el global original, el provisional **0.919920716528**, el máximo numérico anterior y referencias equivalentes que mantienen un componente fijo. Los contrastes locales de C reutilizan las mezclas A/B; no agregan otras candidatas.

Cada modelo se compara con su versión original, todas sus familias individuales y la mejor representación histórica del mismo modelo. Los rankings individual/ensemble se mantienen separados. Los cinco contrastes de dos familias usan la diferencia de diferencias en AUC, con tolerancia descriptiva ±0.00001. Para el triple se calculan tres incrementos solicitados: **no se entrena F03+F06 ni se identifica interacción de tercer orden**. Los términos no son causales ni pruebas estadísticas.

La ejecución guardó `00_resultados/FE_COMBINACION_20261130_215335_671010/` con configuración y esquemas, parámetros históricos, índices, modelos y transformadores, comprobantes, historiales, OOF individuales y de ensembles, métricas/contrastes por fold, interacciones, diagnósticos, seis gráficos y manifiestos. Los modelos, OOF y arrays permanecen locales; se versionan tablas agregadas y procedencia. El costo cero de una referencia reutilizada no implica costo histórico nulo.

Los diagnósticos cubren las poblaciones históricas, sus seis intersecciones, pico/no pico, descomposición del AUC y convergencia. Se seleccionan para diagnóstico los máximos nuevos por modelo, tres ensembles líderes y el mejor por algoritmo, sin duplicados. Una mejora local no prueba ganancia global o utilidad incremental. Posibles ablaciones solo se propondrán tras revisar resultados, sin ejecutarlas.

Para revisar: abrir el notebook 04 con la venv existente. Las salidas guardadas incluyen la interpretación; la ejecución existente se recupera y verifica por defecto. `RUN_ID=None` y `CREAR_NUEVA_EJECUCION=False` crean la primera ejecución o recuperan/reanudan la más reciente. Un RUN_ID fija una ejecución específica; cambiar fuentes o método provoca un error de integridad. Si el entrenamiento terminó pero falta el análisis o la auditoría, se completan esas etapas sin repetir ajustes. La primera ejecución verifica recarga de los 30 modelos externos, scalers, muestras elegibles, épocas y fórmulas de las 33 mezclas; las siguientes recuperan los resultados íntegros.

La revisión completó el documento de conclusiones 05 y la sección 8 del notebook. Las modificaciones editoriales están registradas en el manifiesto de análisis, sin alterar las métricas ni los artefactos experimentales. **No se ejecuta el notebook 05, no se optimizan pesos, no hay submissions ni commit/push automáticos.**

## Cierre para el concurso

Se omite la ablación y se conservan fórmulas, módulos y artefactos de fase 10. La [fase 11](../11_Reoptimizacion_de_modelos/README.md) preparó una búsqueda cerrada sobre CAT F06/F04+F06, XGBP F04, LGB F06 y MLP F03+F07/F06+F07. La ejecución de fase 11 se completó y revisó por separado; sus resultados constan en su propio README y documento de conclusiones. Este cierre no modifica las recomendaciones históricas ni el baseline operativo de SUB_003.
