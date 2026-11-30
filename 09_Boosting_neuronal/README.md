# Fase 09 — Boosting neuronal residual

Pregunta: ¿una red entrenada para corregir los logits de XGBP_06 puede mejorar el blending horizontal 85/15? Se utiliza únicamente `00_data/split_80_20/train.csv`, con 117 043 filas y 14 predictores. Los folds externos y la subdivisión de selección 80/20 se recuperan exactamente de la fase 08. No se utilizan holdout local, test de Kaggle o etiquetas externas para los ajustes de esta fase.

## Resultados y decisión

Se completó la ejecución [RES_20261130_152814_158226](00_resultados/RES_20261130_152814_158226/), iniciada el **30/11/2026 a las 10:28, hora de Lima**. El entrenamiento y la persistencia duraron **403.7 segundos**. Se ajustaron 40 boosters y se completaron 15 selecciones neuronales y 15 modelos externos, uno con época 0. Los offsets se compartieron entre las tres arquitecturas.

| Configuración | AUC CV medio | Log loss OOF | Brier OOF |
|---|---:|---:|---:|
| **Horizontal 85/15** | **0.918987914** | **0.259940244** | **0.074668579** |
| XGBP_06 | 0.918722741 | 0.260044395 | 0.074718566 |
| MLP_S | 0.913315117 | 0.273063521 | 0.078366149 |
| RES_MLP_S, mejor eta=0 | 0.918722741 | 0.260044395 | 0.074718566 |
| RES_MLP_M, mejor eta=0.25 | 0.918733108 | 0.260018882 | 0.074707011 |
| RES_MLP_S_LOGIT, mejor eta=0.25 | 0.918724612 | 0.260022638 | 0.074709786 |

**Observaciones:** ninguna configuración residual supera el AUC CV del horizontal, ni gana frente a él en ningún fold. El máximo residual mejora a XGBP_06 en solo 0.000010367 y en dos folds. Eta=1 empeora el AUC de las tres redes; amortiguar la corrección ayuda, sin alcanzar al horizontal. El logit como entrada no aporta una ventaja convincente.

**Decisión:** se conserva **XGBP_06 + MLP_S horizontal 85/15 como baseline para feature engineering**, se documenta el resultado negativo y se cierra la exploración arquitectónica. No se ejecutaron variantes adicionales. El [documento único de conclusiones](02_conclusiones.md) responde las seis preguntas, distingue observaciones e hipótesis y explica las limitaciones de la selección histórica.

La auditoría pasó controles de elegibilidad de todos los boosters, cobertura cross-fitted, aislamiento de escaladores, índices y épocas. Los cinco boosters externos reprodujeron las OOF históricas con diferencia máxima **0.0**. Los 15 sistemas recargados superaron los 75 controles arquitectura–fold–eta, también con diferencia máxima **0.0**. Esto no equivale a repetir el entrenamiento completo.

## Protocolo fijado antes del entrenamiento

La predicción sigue `logit_final = logit_XGBP + eta * residual(X)`. La red produce una corrección escalar libre de signo. Se minimiza **BCEWithLogitsLoss del logit combinado**, sin MSE sobre residuos de probabilidades. La última capa tiene pesos y sesgo cero al inicializarse. Los boosters no se actualizan durante el entrenamiento neuronal.

| Arquitectura | Capas ocultas | Entrada | Dropout entre capas ocultas |
|---|---|---|---:|
| RES_MLP_S | 64 → 32 | 14 predictores originales | 0.10 |
| RES_MLP_M | 128 → 64 → 32 | 14 predictores originales | 0.15 |
| RES_MLP_S_LOGIT | 64 → 32 | Los 14 predictores + logit del booster | 0.10 |

ReLU, AdamW, LR 0.001, weight decay 0.0001, batch 512, máximo 150 épocas y paciencia 15. **Eta durante el entrenamiento es siempre 1**. Después del ajuste se evalúan eta 0, 0.25, 0.50, 0.75 y 1, sin volver a entrenar ni optimizar la rejilla. La selección de arquitectura y eta sobre las OOF externas es exploratoria.

La época 0, que reproduce al booster con corrección nula, participa en la selección de mínimo BCE interno. Si ninguna actualización la mejora, se conserva una red con cero épocas; no se fuerza una corrección perjudicial. Los empates exactos conservan la primera época.

## Aislamiento anidado

Para cada fold externo se denotan **T** su entrenamiento y **V** su validación. Se subdivide T en **A** (ajuste del selector neuronal) y **B** (selección de épocas), con los índices históricos 80/20 de la fase 08.

1. Se entrena **B_T** exclusivamente en T, para producir el offset de V.
2. Se entrenan tres boosters cross-fitted dentro de T para producir offsets fuera de muestra de todas sus filas. Se usarán para el reajuste final de la red.
3. Para seleccionar épocas se entrenan otros tres boosters cross-fitted **solo dentro de A**. Ninguno utiliza etiquetas de B o V.
4. Se entrena **B_A** exclusivamente en A y se predice B. La validación interna de la red combina esos offsets con su corrección y compara con las etiquetas de B, que no participan en actualizaciones de red o booster del selector.
5. Con las épocas fijadas, se reinician red y escalador y se reajusta sobre T usando sus offsets cross-fitted. Se evalúa en V con B_T congelado.

Son **ocho boosters por fold externo (40 en total)** y **15 selecciones neuronales más 15 reajustes externos**. Los offsets se calculan una sola vez y se comparten entre arquitecturas. No se recupera un booster de submission entrenado con todo desarrollo, porque habría visto las etiquetas del fold externo.

Los índices A/B usan semilla `4200 + fold`, como en la fase 08. Cross-fitting de T: `9000 + fold`; cross-fitting de A: `19000 + fold`. Inicialización neuronal de selección: `10000 + fold`; reajuste: `20000 + fold`. Los boosters conservan los parámetros de XGBP_06 y random_state 42. Las particiones exactas y los hashes de sus índices se persisten.

La imputación de mediana y StandardScaler se ajustan exclusivamente en A durante selección y en T durante reajuste. Para RES_MLP_S_LOGIT, el logit cross-fitted se añade a la entrada y se estandariza con la misma elegibilidad. No se añade ninguna otra variable.

## Offsets y precisión

Se utilizan los márgenes crudos de XGBoost, sin reconstruirlos mediante clipping de probabilidades. En selección, los offsets de ajuste provienen de boosters entrenados con aproximadamente 2/3 de A y los de validación de B_A entrenado en todo A. En reajuste, los offsets de T provienen de 2/3 de T y los de V de B_T entrenado en todo T. Esta diferencia de fuerza/distribución del booster se registra mediante cuantiles, AUC y pérdidas; no se presupone que sea inocua.

El entrenamiento neuronal es float32, sin AMP ni TF32 y con algoritmos deterministas. Las probabilidades y métricas se calculan en float64. El sigmoid float64 del margen puede diferir del sigmoid float32 interno del booster: se comprueba una tolerancia de 2e-7. Cuando la corrección es exactamente cero, se conserva su probabilidad original para evitar ganancias artificiales por redondeo. El booster externo se contrasta con sus OOF históricas bajo tolerancia 1e-7.

## Referencias y límites

Antes de entrenar se verifican contra artefactos congelados: XGBP_06, AUC CV 0.918722741; MLP_S, 0.913315117; horizontal 85/15, 0.918987914. Estas predicciones globales **solo son referencias externas**, no offsets para entrenar las redes residuales.

La anidación aísla los nuevos ajustes y la selección de épocas. Sin embargo, **XGBP_06 ya se eligió históricamente sobre estos folds**, y el propio baseline horizontal también se seleccionó con desarrollo reutilizado. No se puede deshacer esa exposición manteniendo sus configuraciones fijas. Esta fase no constituye validación independiente o anidada de toda la investigación previa, aunque ninguna etiqueta de V interviene en los nuevos ajustes o en el selector interno de su fold.

Se mantienen nuevos ≤3 meses, medios >3–12, antiguos >12, EDAD=80, otras edades y sus seis intersecciones, exclusivamente como diagnósticos posteriores. No se entrenan especialistas ni se modifican pesos por población.

Como regla práctica previa para proponer una sustitución del baseline se exige superar 85/15 en más de 0.00001 de AUC CV, ganar en al menos cuatro folds y no empeorar log loss ni Brier OOF. Es un filtro descriptivo de consistencia y calidad, no una prueba de significación ni una corrección del sesgo de selección. Si ninguna configuración lo cumple, se conserva el baseline horizontal. Se evalúa además el costo y la complejidad; no se abren variantes nuevas después de ver resultados.

## Artefactos y uso

El notebook principal es `notebooks/01_benchmark_boosting_residual.ipynb`. La configuración y los manifiestos de integridad se consumen desde el notebook. Se conservan modelos base por fold y subfold, redes y transformadores, índices, offsets internos, OOF, historiales, métricas y gráficos. El método y el contexto se documentan aquí; las conclusiones se reúnen en `02_conclusiones.md`.

```text
09_Boosting_neuronal/
|-- README.md
|-- 02_conclusiones.md
|-- notebooks/01_benchmark_boosting_residual.ipynb
|-- soporte/
|   |-- boosting_residual.py
|   `-- analisis_residual.py
`-- 00_resultados/RES_20261130_152814_158226/
    |-- configuracion.json
    |-- manifiesto_entrenamiento.json
    |-- manifiesto_analisis.json
    |-- particiones.npz
    |-- offsets_outer_1.npz ... offsets_outer_5.npz
    |-- predicciones_oof.csv
    |-- correcciones_oof.csv
    |-- historiales_entrenamiento.csv
    |-- metricas_*.csv, comparacion_general.csv
    |-- boosters/*.joblib
    |-- modelos/RES_MLP_*/fold_*/
    |   |-- modelo.pt, preprocesador.joblib
    |   `-- seleccion_interna.pt, preprocesador_interno.joblib
    `-- graficos/*.png
```

`row_index` identifica la posición original desde cero; `ID`, `RECARGA`, edad, antigüedad y `fold` mantienen su correspondencia. Cada columna residual identifica arquitectura y eta de inferencia. `correcciones_oof.csv` conserva el margen base y la corrección cruda de cada red, reutilizables para comprobar las intensidades ya definidas. Los offsets internos incluyen los índices que fijan su orden. La procedencia de los 40 boosters se conserva en una tabla agregada que relaciona cada modelo con sus índices de ajuste/validación y hashes.

El notebook está ejecutado y, por defecto, carga esta ejecución con `REENTRENAR=False`. Comprueba la integridad y muestra una inferencia del sistema recargado, sin ajustar nada. Los checkpoints, transformadores, offsets y predicciones por observación permanecen locales y excluidos de Git; se versionan código, configuración, manifiestos, documentación, métricas agregadas y gráficos.

Los módulos de soporte son dependencias funcionales del notebook: entrenamiento/inferencia y análisis. Se reutilizan la arquitectura MLP, control de semillas, preprocesamiento y métricas de la fase 08. No se instalan paquetes ni se modifican sus fuentes.

Se utilizó el entorno existente: Python 3.13.3, PyTorch 2.11.0+cu128, XGBoost 3.4.1, NumPy 2.5.5, pandas 3.1.1 y scikit-learn 1.9.1. GPU RTX 3070 de 8 GiB, driver 621.40, cuatro hilos CPU. Las dependencias siguen fijadas en `requirements.txt` y `08_Benchmark_MLP/requirements_torch.txt`; no fue necesario cambiarlas. Los tiempos corresponden a esta ejecución y no son una comparación controlada de hardware con las fases históricas.

Para comprobar los artefactos y el aislamiento sin entrenar:

```powershell
python 09_Boosting_neuronal/soporte/analisis_residual.py --run 09_Boosting_neuronal/00_resultados/RES_20261130_152814_158226 --verificar
```

Para recalcular únicamente el análisis de las predicciones ya guardadas, se usa el mismo comando sin `--verificar`. El manifiesto de entrenamiento conserva las huellas de esos artefactos; el de análisis añade selección, métricas y gráficos. No se generan reportes operativos separados.

Para inferencia de un fold, desde la raíz y con un DataFrame que contenga los 14 predictores originales:

```python
import sys
sys.path.insert(0, '09_Boosting_neuronal/soporte')
from boosting_residual import predict_hybrid
predicciones = predict_hybrid(carpeta_ejecucion, 'RES_MLP_M', 1, datos, etas=[0.25])
p = predicciones[0.25]
```

Para entrenar una ejecución nueva, desde la raíz del proyecto y con su `.venv`:

```powershell
python 09_Boosting_neuronal/soporte/boosting_residual.py --ejecutar
```

No se realizan submissions, commit o push automáticamente. Esta fase debe cerrar la exploración arquitectónica y recomendar un baseline para feature engineering; no se ejecutan variantes adicionales.
