# Fase 10 — Feature engineering

**Estado: diseño y diagnóstico completados; screening predictivo pendiente de autorización.** Se utilizaron exclusivamente las 117 043 filas de `00_data/split_80_20/train.csv` como datos de observación. No se entrenaron modelos, no se modificaron folds ni se abrieron holdout, test de Kaggle o train original completo.

El [notebook 01 ejecutado](notebooks/01_diseno_features.ipynb) presenta catálogo, controles, distribuciones completas, asociación descriptiva con RECARGA y comportamiento por las poblaciones históricas. Las [conclusiones únicas del diseño](02_conclusiones_diseno.md) distinguen observaciones, inferencias e hipótesis. La ejecución fijada es [FE_DISENO_20261130_182802_035968](00_resultados/FE_DISENO_20261130_182802_035968/), del 30/11/2026 a las 13:28, hora de Lima.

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

El notebook tiene `RECALCULAR=False`: abre la ejecución fijada, verifica hashes y muestra tablas y gráficos. Con `RECALCULAR=True` recalcula únicamente el diagnóstico en una carpeta nueva, sin sobrescribir resultados anteriores. No inicia modelos ni screening.

## Diagnóstico y hallazgos

- Se reprodujeron **35 296 edades 80** y **49 225 casos del pico**, todos los últimos en nuevos. No se cambió el criterio histórico.
- Las tasas de recarga por estado de MB cambian entre antigüedades; por ejemplo, MB 0 → 0 tiene 80.72 % en nuevos, 4.49 % en medios y 15.49 % en antiguos. Esto motiva evaluar interacciones, sin demostrar un efecto causal o ganancia incremental.
- El pico y nuevo × MB anterior cero tienen Spearman 0.994881. Se conservan ambos para posterior evaluación; no son columnas iguales.
- Totales, deltas, estados y logaritmos presentan redundancias algebraicas o de ranking. No se eliminaron automáticamente.
- Todos los predictores construidos son finitos. Algunas correlaciones por segmento no están definidas por constancia del indicador; no son NaN en los datos derivados.

Los continuos incluyen cuantiles, colas completas, estadísticos por clase y grupos descriptivos por signo con ceros separados. Los histogramas utilizan una escala visual con signo y bordes compartidos, sin cambiar datos ni descartar extremos. Los indicadores y otras variables discretas muestran frecuencias, positivos, negativos y tasas por valor en las doce poblaciones. No se interpretan asociaciones marginales como utilidad incremental.

## Artefactos e integridad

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

## Roadmap documentado, no ejecutado

1. **Notebook 02:** screening incremental de F01–F07 sobre XGBP_06, CAT_07, LGB_06 y MLP_S, conservando sus hiperparámetros: 28 combinaciones iniciales con F07 en adición. La sustitución será una variante adicional explícita solo si se autoriza.
2. **Notebook 03:** combinación de familias prometedoras para cada modelo.
3. **Notebook 04:** ablación y eliminación de redundancias que hayan resultado perjudiciales.
4. **Notebook 05:** comparación de finalistas y aporte individual y al ensemble.
5. **Fase 11:** reoptimización selectiva de hiperparámetros y ponderaciones.

Los modelos podrán conservar conjuntos diferentes de características. El screening deberá valorar tanto el modelo individual como su aporte al blending con otros componentes congelados y OOF alineadas, usando los cinco folds históricos. Deberán separarse la selección interna de épocas neuronales y la validación externa, y mantener el preprocesamiento aprendido aislado.

Las hipótesis provienen de desarrollo reutilizado y de procesos temporales parcialmente documentados. Esta fase no aporta nuevas fuentes de información ni evaluación independiente. **El diseño termina aquí; el notebook 02 requiere autorización posterior.** Sin selección supervisada, optimización, submissions, commit o push.
