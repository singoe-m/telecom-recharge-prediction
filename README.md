# Desafío de Programación 2026-2

Diplomatura de Data Analytics — Fundamentos de Machine Learning.

El objetivo es predecir la probabilidad de que un cliente prepago realice una recarga de cualquier monto durante los próximos 30 días. La evaluación utiliza **ROC AUC**.

- [Competencia en Kaggle](https://www.kaggle.com/competitions/desafio-de-programacion-2026-2).
- [Enlace de invitación](https://www.kaggle.com/t/35c6e520120d48ca944ea3d70bfe59d7).
- Organizador: Luis Muroya.
- Cierre observado en Kaggle: **2 de diciembre de 2026 a las 19:00, hora de Lima**.
- Formato de submission: CSV con columnas `ID,RECARGA`, donde `RECARGA` es la probabilidad de la clase 1.

## Prioridades y estado

1. **ROC AUC > 0.80:** alcanzado; SUB_002 obtuvo **0.919** de puntaje público en Kaggle, frente a 0.884 de SUB_001.
2. **Aprender machine learning:** recorrido completado, desde EDA hasta ensembles, benchmark computacional y knowledge distillation con cross-fitting anidado.
3. **Competir por el mejor resultado:** optimización cerrada; SUB_004 (W00300) se conserva como referencia competitiva, con puntaje público 0.920. No se afirma una posición final antes del cierre de Kaggle.

Hay cinco submissions verificadas; SUB_005 está COMPLETE con puntaje público 0.920, como demostración de compresión. SUB_004 obtuvo puntaje público **0.920** con la configuración congelada W00300. SUB_002 utilizó `test.csv` para seleccionar entre tres configuraciones fijadas previamente y reentrenó al ganador con todas las filas etiquetadas. Esa partición ya tenía exposición en SUB_001 y no constituye una evaluación final independiente.

Se envió [SUB_003](99_Submissions/SUB_003/README.md), ensemble horizontal **85 % XGBP_06 + 15 % MLP_S**, para la tercera entrega: AUC local **0.924152712**, frente a **0.923900695** de SUB_002, con menores log loss y Brier. Kaggle confirmó **COMPLETE**, referencia **59169638** y puntaje público **0.919**, igual al valor mostrado para SUB_002. Se realizó un único envío el 30/11/2026 a las 13:04, hora de Lima. El test se reutilizó para esta decisión; no se establece una mejora pública a partir del puntaje redondeado.

## Resultados del baseline

Los modelos se compararon mediante cinco particiones estratificadas comunes, con mezcla y semilla 42, utilizando únicamente el nuevo entrenamiento y sus 14 predictores originales.

| Modelo | AUC medio de validación cruzada | Desviación entre particiones | AUC mínimo |
|---|---:|---:|---:|
| Referencia constante | 0.500000 | 0.000000 | 0.500000 |
| Regresión logística | 0.836905 | 0.002442 | 0.834138 |
| Árbol pequeño | **0.880587** | 0.003189 | 0.876243 |

Ambos modelos predictivos superaron 0.80 en todas las particiones. El árbol de profundidad máxima 5 es la mejor referencia de esta fase básica. En la comparación inicial de la fase 06, XGBoost paralelo 300×5 obtuvo la mayor media de AUC CV (**0.918385**); LightGBM GBDT (**0.918190**) conservó interés por su menor costo. Las versiones ajustadas se contrastan en la [fase 07](07_Optimizacion_de_modelos/README.md). Estos AUC de desarrollo no son puntajes de Kaggle.

Los resultados, sus interpretaciones y las hipótesis para continuar se recopilan en [02_conclusiones.md](04_Modelamiento_basico/02_conclusiones.md).

## Cierre de la evaluación inicial de modelos avanzados

Se completaron los tres experimentos de la fase 06: árboles y Random Forest, boosting tradicional y alternativas con bosques paralelos, Extra Trees y LightGBM DART. Se mantuvieron las mismas 117 043 filas de desarrollo, los 14 predictores y los cinco folds estratificados con semilla 42. Las referencias se reutilizaron mediante sus predicciones OOF guardadas.

| Configuración en la comparación final | AUC CV medio | Ajuste acumulado de cinco folds |
|---|---:|---:|
| XGBoost paralelo, 300 rondas × 5 árboles | **0.918385** | 34.81 s |
| LightGBM GBDT, referencia | 0.918190 | 3.20 s |
| LightGBM DART | 0.916784 | 21.03 s |
| Random Forest, referencia | 0.909422 | 22.31 s |
| XGBoost bosque, 1 ronda × 300 árboles | 0.901208 | 6.97 s |
| Extra Trees | 0.856448 | 5.89 s |

XGBoost paralelo mejora a LightGBM en **0.000196** unidades de AUC y en **3 de 5 folds**, con menor log loss y Brier. La ganancia observada es pequeña: no establece superioridad estadística ni una elección definitiva. Su costo de ajuste fue aproximadamente 10.9 veces el registro histórico de LightGBM. Los tiempos corresponden a ejecuciones y dispositivos distintos; no miden una aceleración controlada de CPU frente a GPU.

Las configuraciones probadas de DART, Extra Trees y el bosque XGBoost no mejoraron al GBDT de referencia. Esto cierra la comparación inicial, sin descartar otras configuraciones de esas familias. El [índice de la fase](06_Modelos_avanzados/README.md) reúne los resultados y la lectura por segmento. La ejecución final es [ALT_20261124_224117_873478](06_Modelos_avanzados/00_resultados/ALT_20261124_224117_873478/).

La fase 06 no evaluó nuevamente el holdout ni realizó submissions. Posteriormente, la fase 07 ajustó los finalistas y la operación SUB_002 completó su selección y envío.

## Primera submission verificada — SUB_001

- Fecha de ejecución: **23/11/2026 13:56, hora de Lima**.
- Modelo: `DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, random_state=42)`, con los 14 predictores originales.
- Evaluación única: entrenamiento con **117 043** filas y holdout de **29 261** filas.
- ROC AUC del holdout: **0.885734892772**; CV previamente registrado: **0.880587**; diferencia holdout menos CV: **+0.005147892772**.
- La condición estricta de AUC > 0.80 se cumplió. Un modelo nuevo se reentrenó con las **146 304** filas etiquetadas originales y produjo **62 702** probabilidades.
- Kaggle: identificador **58791609**, estado **COMPLETE**, puntuación pública **0.884**. Se efectuó **una sola submission**.
- El modelo final persistido se recargó y reprodujo las probabilidades del CSV con diferencia máxima **0.0**, bajo tolerancia absoluta **1e-12** y relativa **0**.

Artefactos de [SUB_001](99_Submissions/SUB_001/):

| Archivo | Contenido |
|---|---|
| [holdout_model.joblib](99_Submissions/SUB_001/holdout_model.joblib) | Árbol entrenado en el 80 %, usado para evaluar el holdout |
| [final_model.joblib](99_Submissions/SUB_001/final_model.joblib) | Modelo exacto reentrenado con el 100 % y utilizado para el envío |
| [SUB_001.csv](99_Submissions/SUB_001/SUB_001.csv) | CSV exacto enviado a Kaggle |
| [submission_manifest.json](99_Submissions/SUB_001/submission_manifest.json) | Métricas, procedencia, rutas, estado y hashes SHA-256 |
| [run_sub001.py](99_Submissions/SUB_001/run_sub001.py) | Código de verificación, evaluación única, reentrenamiento y persistencia |
| [kaggle_verification.json](99_Submissions/SUB_001/kaggle_verification.json) | Evidencia de las consultas oficiales del resultado |

La carpeta incluye configuración efectiva, versiones, esquema y orden de características, predicciones del holdout, comprobación de reproducibilidad y respuesta del envío. Un fallo de codificación de consola posterior al envío se resolvió consultando su estado, sin volver a enviar; queda registrado en `operational_events.json`.

Los scripts operativos tienen protecciones para evitar repetir la evaluación y el envío. No se deben volver a ejecutar como un experimento. Los notebooks y las conclusiones de fases anteriores permanecen intactos.

## Segunda submission verificada — SUB_002

| Finalista fijado antes de evaluar test | AUC CV previo | AUC en test local |
|---|---:|---:|
| **XGBP_06** | 0.918723 | **0.923901** |
| LGB_06 | 0.918361 | 0.923564 |
| CAT_07 | 0.918559 | 0.923276 |

Se entrenó cada candidato una vez con 117 043 filas y se evaluó una vez sobre las 29 261 de `test.csv`. La regla de selección priorizó ROC AUC. XGBP_06 también obtuvo las menores pérdidas en esta comparación; las diferencias pequeñas no establecen significación estadística.

El ganador conserva 300 rondas, cinco árboles por ronda, profundidad 6, tasa 0.05 y `reg_lambda=10`, con los 14 predictores originales. Un modelo nuevo se entrenó con las **146 304 filas etiquetadas** y produjo **62 702 probabilidades**. El CSV se reprodujo desde el modelo persistido con diferencia máxima **0.0**.

- Kaggle: **COMPLETE**, referencia **58858044**, puntaje público **0.919**.
- Fecha: **24/11/2026 19:42, hora de Lima**; un único intento de envío.
- Mejora sobre SUB_001 según puntajes públicos registrados: **+0.035**.
- [Documentación de SUB_002](99_Submissions/SUB_002/README.md), [métricas](99_Submissions/SUB_002/metrics.json), [configuración](99_Submissions/SUB_002/training_config.json), [evidencia oficial](99_Submissions/SUB_002/kaggle_verification.json) y [manifiesto](99_Submissions/SUB_002/submission_manifest.json).

El test se utilizó para selección, con exposición previa; su AUC no es una evaluación final independiente. Los datos, modelos y artefactos de SUB_001 se conservaron intactos. El [checkpoint posterior al envío](00_trazabilidad/20261124_post_SUB_002/README.md) recoge el estado verificable del proyecto.

## Benchmark neuronal y aporte incremental

La [fase 08](08_Benchmark_MLP/README.md) comparó tres MLP globales mediante selección interna de épocas y los mismos cinco folds externos históricos, utilizando solo desarrollo. MLP_S obtuvo el mejor AUC CV neuronal (**0.913315**), por encima de Random Forest y por debajo de los tres boosters ajustados. Sus [conclusiones](08_Benchmark_MLP/02_conclusiones.md#benchmark-mlp) distinguen el resultado global del comportamiento por población.

El [notebook 02](08_Benchmark_MLP/notebooks/02_aporte_incremental_mlp_s.ipynb) evaluó nueve mezclas fijas sin reentrenar modelos. La comparación principal, **90 % XGBP_06 + 10 % MLP_S**, mejoró AUC CV de **0.918723 a 0.918947**, con mejora en los cinco folds y menores pérdidas globales. El bootstrap es condicional a las OOF congeladas; no representa validación independiente de todo el entrenamiento y selección. No se eligió un peso final ni se preparó otra submission.

El [notebook 03: optimización de ponderaciones](08_Benchmark_MLP/notebooks/03_optimizacion_ponderaciones_ensemble.ipynb) exploró 41 pesos de XGBP_06 + MLP_S. El máximo observado se sitúa en 17 % de MLP_S (**0.918994218**); la región competitiva abarca 15–21 %. Se recomienda **85/15** como candidata experimental (**0.918987914**), con mejora de AUC en cinco folds frente a 90/10 y pérdidas ligeramente mayores. La [interpretación](08_Benchmark_MLP/02_conclusiones.md#optimizacion-ponderaciones) distingue la selección sobre OOF reutilizadas de una evaluación independiente.

El [notebook 04: blending comparativo](08_Benchmark_MLP/notebooks/04_blending_comparativo_boosters.ipynb) extendió los pesos fijos 10 %, 15 % y 20 % a CatBoost y LightGBM, reutilizando siete mezclas y calculando solo dos combinaciones nuevas. LightGBM recibe la mayor ganancia marginal de MLP_S, pero sus ensembles y los de CatBoost quedan por debajo de XGBoost 85/15. XGBoost 80/20 mejora apenas 0.000002247 de AUC medio, con mayores pérdidas y victoria en dos folds. Se conserva **85/15** y se cierra esta exploración acotada; [las conclusiones](08_Benchmark_MLP/02_conclusiones.md#blending-comparativo) distinguen el aporte incremental del AUC absoluto y sus límites por población.

La fase conserva cuatro notebooks, cinco módulos funcionales y una configuración por ejecución. Los notebooks 03 y 04 utilizan además manifiestos para recuperar selección e integridad. Método y entorno se reúnen en su README; los modelos, transformadores y predicciones por observación permanecen locales. Los notebooks se ejecutan por defecto sobre resultados guardados, con entrenamiento y repetición de búsquedas desactivados.

## Boosting neuronal residual y cierre arquitectónico

La [fase 09](09_Boosting_neuronal/README.md) evaluó tres redes que corrigen el logit de XGBP_06. Se anidaron los nuevos ajustes y la selección de épocas: 40 boosters con offsets cross-fitted compartidos, 15 selectores neuronales y 15 modelos externos. La configuración del booster proviene de la investigación anterior; la anidación no elimina esa selección histórica.

El mejor residual, RES_MLP_M con eta de inferencia 0.25, obtuvo AUC CV **0.918733108**, frente a **0.918722741** de XGBP_06 y **0.918987914** del horizontal 85/15. Ninguna configuración residual supera al horizontal en la media ni en alguno de los cinco folds. Los modelos recargados reprodujeron sus probabilidades con diferencia máxima 0.0.

Se conserva **XGBP_06 + MLP_S horizontal 85/15 como baseline para feature engineering** y se cierra la exploración arquitectónica sin abrir variantes nuevas. El [notebook ejecutado](09_Boosting_neuronal/notebooks/01_benchmark_boosting_residual.ipynb) y las [conclusiones](09_Boosting_neuronal/02_conclusiones.md) documentan el resultado negativo, las intensidades de corrección, las poblaciones y sus límites. No se usó el holdout local ni el test de Kaggle, ni se realizó otra submission.

## Feature engineering: diseño y screening incremental

La [fase 10](10_Feature_engineering/README.md) implementó siete familias de representaciones e interacciones de los 14 predictores: **38 características nuevas**, para un total de **52** en adición o **46** con sustitución de las seis originales por log1p. El [notebook ejecutado](10_Feature_engineering/notebooks/01_diseno_features.ipynb) diagnosticó exclusivamente las 117 043 filas de desarrollo; pasaron 19 controles agrupados, incluidas las frecuencias históricas de edad 80 y llamadas anteriores. No se entrenaron modelos ni se accedió al holdout o al test de Kaggle.

Las [conclusiones de diseño](10_Feature_engineering/02_conclusiones_diseno.md) documentan heterogeneidad por antigüedad, colas, redundancias y limitaciones de las anomalías. Sus asociaciones no demostraban utilidad incremental. Posteriormente se autorizó y completó el [screening del notebook 02](10_Feature_engineering/notebooks/02_screening_features.ipynb): **29 configuraciones, 145 ajustes externos y 40 selecciones neuronales internas**, con los folds originales y sin acceder a conjuntos reservados.

F04/F06 mejoraron consistentemente los tres boosters; en la red destacan F07 adición y F06. El mayor AUC CV del screening es **0.919823116**, obtenido por **85 % CAT_07 con F06 + 15 % MLP_S original**, frente al baseline global histórico **0.918987914**, con mejora en los cinco folds. Los modelos recargados reprodujeron las predicciones con diferencia máxima 0.0. Las [conclusiones del screening](10_Feature_engineering/03_conclusiones_screening.md) distinguen mejora individual, aporte al ensemble y cambios por población. El resultado es exploratorio y el baseline histórico continúa como referencia.

El [notebook 03 de blending FE](10_Feature_engineering/notebooks/03_blending_componentes_fe.ipynb) completó 18 mezclas con ambos componentes mejorados, pesos 85/15 y cero entrenamientos. El máximo numérico es CAT_07 F06 + MLP_S F07 sustitución, AUC CV **0.919920824**. Se recomienda provisionalmente **CAT_07 F06 + MLP_S F07 adición**, AUC CV **0.919920717**, por su empate práctico, menores pérdidas y mejora sobre el screening en los cinco folds. La [interpretación](10_Feature_engineering/04_conclusiones_blending_componentes.md) conserva el ranking numérico, los contrastes poblacionales y la naturaleza exploratoria de la recomendación. La combinación de familias se evaluó después en el notebook 04; el baseline operativo permanece intacto.

El [notebook 04 de combinación](10_Feature_engineering/notebooks/04_combinacion_features.ipynb) completó seis configuraciones, 45 ajustes y 33 ensembles 85/15. CAT F04+F06 lidera individualmente (**0.919797243**); su mezcla con MLP F03+F07 alcanza **0.919998464**, apenas +0.000077747 y tres folds frente al provisional. Se conserva la referencia experimental anterior y se retienen dos candidatas con F03+F07. Las [conclusiones](10_Feature_engineering/05_conclusiones_combinacion_features.md) recomiendan omitir por ahora la ablación y discutir una reoptimización acotada. No se inició otra etapa.

La fase de feature engineering queda **cerrada para el concurso, sin ablación**. La [fase 11](11_Reoptimizacion_de_modelos/README.md) completó 23 configuraciones, 145 ajustes y 46 mezclas 85/15. El máximo es **CAT F04+F06 histórico + MLP F03+F07 dropout 0.20**, AUC CV **0.920036873**, Log Loss **0.258013148** y Brier **0.074055014**: mejora +0.000038409 y cuatro folds frente al máximo histórico. Las [conclusiones](11_Reoptimizacion_de_modelos/02_conclusiones_reoptimizacion.md) retienen decay 0.001 como reserva y recomiendan cerrar esta ronda sin ampliar el tuning. Los 115 modelos externos reprodujeron exactamente sus OOF. La selección es exploratoria; el baseline operativo y SUB_003 permanecen intactos.

La reoptimización de hiperparámetros permanece cerrada. El [notebook 02 multibooster](11_Reoptimizacion_de_modelos/notebooks/02_ensemble_multibooster.ipynb) completó 19 estructuras arbóreas y 76 horizontales OOF sin entrenamiento ni inferencia. El máximo **C4+X1+L1 con N4** obtiene AUC CV **0.920310859**, Log Loss **0.257509236** y Brier **0.073905426**: mejora +0.000273985 y cuatro folds frente al máximo anterior. Las [conclusiones](11_Reoptimizacion_de_modelos/03_conclusiones_ensemble_multibooster.md) proponen compararlo con alternativas de cinco y cuatro componentes, muy próximas en AUC, antes de adoptar mayor complejidad. La auditoría verificó 109 vectores; no se optimizaron pesos ni se realizó otra submission.

El [notebook 03 de ponderaciones](11_Reoptimizacion_de_modelos/notebooks/03_optimizacion_ponderaciones.ipynb) completó 1215 vectores efectivos y las etapas A–D. Se recomienda **W00300**, con **CAT/XGB/LGB/MLP 37.5/20/20/22.5 %**, AUC CV **0.920350647439**, Log Loss **0.257417599** y Brier **0.073874382**: mejora +0.000039789 y los cinco folds frente al multibooster. El máximo numérico, **0.920352571200**, apenas aventaja 0.000001924. Las [conclusiones](11_Reoptimizacion_de_modelos/04_conclusiones_ponderaciones.md) conservan una alternativa compacta, explicitan el LOFO reducido (0.920317580193) y recomiendan cerrar la optimización. El JSON fija pesos y procedencia; evaluar localmente o reajustar requiere autorización posterior.

La [fase 12](12_Evaluacion_final/README.md) completó la evaluación congelada de W00300 y preparó **SUB_004**, posteriormente enviada y verificada con puntaje público **0.920** (referencia **59184470**). El holdout obtuvo **AUC 0.925073841319**, Log Loss **0.250861757** y Brier **0.072034772**, frente al AUC 0.924152712493 de SUB_003. Se completaron 14 ajustes nuevos y la reconstrucción del CSV desde los siete modelos definitivos fue exacta. Las [conclusiones](12_Evaluacion_final/02_conclusiones_evaluacion.md) conservan la limitación de exposición histórica del holdout. No hubo cambios de configuración según el resultado ni envío automático.

## Estructura del proyecto

```text
desafio-kaggle/
├── .venv/
├── 00_data/
│   ├── raw/                           # Originales y diccionario
│   └── split_80_20/                   # Datos separados y trazabilidad
├── 00_trazabilidad/                   # Inventarios, migración y verificaciones
├── 01_EDA_primera_iteracion/
│   ├── 01_exploracion_datos.ipynb
│   └── 02_conclusiones.md
├── 02_Train_test_split/
│   └── 01_train_test_split.ipynb
├── 03_EDA_segunda_iteracion/
│   ├── 01_eda_segunda_iteracion.ipynb
│   └── 02_conclusiones.md
├── 04_Modelamiento_basico/
│   ├── 01_modelamiento_basico.ipynb
│   └── 02_conclusiones.md
├── 05_Evaluacion_errores_SUB_001/
│   ├── 00_archivo/                    # Diagnósticos anteriores
│   ├── 00_resultados/                 # Predicciones OOF, métricas y procedencia
│   ├── 01_diagnostico_roc_SUB_001.ipynb
│   └── metricas_oof.py                # Funciones auxiliares importables
├── 06_Modelos_avanzados/
│   ├── README.md                      # Índice de experimentos y estado
│   ├── notebooks/                     # 01 árboles/RF, 02 boosting, 03 alternativas
│   └── 00_resultados/                 # Ejecuciones históricas y predicciones OOF
├── 07_Optimizacion_de_modelos/
│   ├── README.md                      # Optimización inicial completada
│   └── notebooks/                     # Tres búsquedas y comparación de finalistas
├── 08_Benchmark_MLP/
│   ├── notebooks/                     # Benchmark y tres comparaciones de blending
│   ├── soporte/                       # Cinco módulos utilizados por los notebooks
│   ├── 00_resultados/                 # Modelos, transformadores, OOF y gráficos
│   └── 02_conclusiones.md             # Conclusiones de los cuatro experimentos
├── 09_Boosting_neuronal/
│   ├── notebooks/01_benchmark_boosting_residual.ipynb
│   ├── soporte/                       # Entrenamiento, inferencia y análisis anidado
│   ├── 00_resultados/                 # Boosters, offsets internos, redes y OOF
│   └── 02_conclusiones.md
├── 10_Feature_engineering/
│   ├── notebooks/                     # 01 diseño; 02 screening; 03 blending; 04 combinaciones
│   ├── soporte/                       # Transformaciones, entrenamiento y análisis
│   ├── 00_resultados/                 # Diseño, modelos, OOF, métricas y gráficos
│   ├── 02_conclusiones_diseno.md
│   ├── 03_conclusiones_screening.md
│   ├── 04_conclusiones_blending_componentes.md
│   └── 05_conclusiones_combinacion_features.md
├── 11_Reoptimizacion_de_modelos/
│   ├── notebooks/                     # 01–02 revisados; 03 ponderaciones revisado
│   ├── soporte/                       # Ajuste selectivo, análisis y recuperación
│   ├── README.md
│   ├── 02_conclusiones_reoptimizacion.md
│   ├── 03_conclusiones_ensemble_multibooster.md
│   └── 04_conclusiones_ponderaciones.md
├── 12_Evaluacion_final/
│   ├── notebooks/01_evaluacion_holdout.ipynb
│   ├── soporte/                       # Ajuste, evaluación, inferencia y preparación
│   ├── 00_resultados/                 # Cierre local congelado, modelos y diagnósticos
│   └── 02_conclusiones_evaluacion.md
├── 13_Benchmark_computacional/
├── 14_Knowledge_distillation/
├── 15_Optimizacion_destilacion/
├── 16_Capacidad_neuronal/
├── 99_Submissions/
│   ├── SUB_001/                       # Baseline enviado: puntaje público 0.884
│   ├── SUB_002/                       # XGBoost ajustado enviado: puntaje público 0.919
│   ├── SUB_003/                       # Horizontal 85/15 enviado: puntaje público 0.919
│   ├── SUB_004/                       # W00300, referencia competitiva: 0.920
│   └── SUB_005/                       # Student destilado definitivo
├── scripts/                          # Preparación de Git y verificación sin entrenar
├── .gitignore
├── .gitattributes
├── requirements.txt
└── README.md
```

## Convención de nombres y referencias

Las carpetas de fases conservan su secuencia (`01_` a `16_`) y cada una cuenta con un README de navegación. Las fases pequeñas mantienen sus notebooks y conclusiones en su ubicación original. Las fases 06 a 16 agrupan sus notebooks bajo `notebooks/`, con prefijos numéricos según su orden de ejecución. Las carpetas auxiliares existentes conservan `00_`, como `00_archivo` y `00_resultados`. Los módulos Python mantienen nombres importables y descriptivos, como `metricas_oof.py`.

Las submissions se organizan en `99_Submissions/SUB_XXX`; modelos, CSV y metadatos conservan sus nombres de función para mantener estables los identificadores de artefactos. Los registros originales de SUB_001 y las versiones anteriores a la reparación de referencias se conservan en `99_Submissions/SUB_001/00_historial/20261124_nomenclatura`. Los manifiestos actuales registran la migración y las huellas vigentes sin cambiar modelos, datos ni resultados.

El [diagnóstico OOF ampliado](05_Evaluacion_errores_SUB_001/01_diagnostico_roc_SUB_001.ipynb) utiliza probabilidades congeladas de `00_resultados` y requiere `metricas_oof.py` en su carpeta. Su ejecución actual calcula diagnósticos, sin volver a entrenar modelos.

## Datos y convención de nombres

Los originales permanecen en `00_data/raw`: `train.csv` contiene 146 304 filas con objetivo conocido, `test.csv` contiene 62 702 filas sin etiquetas y `submission.csv` es la plantilla de submission. El [diccionario](00_data/raw/diccionario_columnas.md) recoge las definiciones proporcionadas.

La separación 80/20 es estratificada por `RECARGA`, con semilla 42:

| Archivo en `00_data/split_80_20` | Origen | Filas | Función |
|---|---|---:|---|
| `train.csv` | 80 % del train original | 117 043 | Segundo EDA, entrenamiento y validación cruzada |
| `test.csv` | 20 % del train original | 29 261 | Evaluación de SUB_001 y selección entre tres finalistas para SUB_002; no es una reserva intacta |
| `val.csv` | Test original de Kaggle | 62 702 | Predicciones para el concurso; no tiene etiquetas |
| `submission.csv` | Ejemplo original | 62 702 | Referencia del formato; sus probabilidades no son respuestas reales |

**`val.csv` es una convención del proyecto: no es un conjunto de validación local y no permite calcular AUC.** La carpeta de separación también incluye el diccionario, un README y metadatos con parámetros, versiones y huellas de archivos.

## Entorno y uso

Se utiliza una `.venv` con **Python 3.13.3**. Desde la raíz del desafío, en PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

La instalación solo es necesaria al preparar o sincronizar el entorno. Para el componente neuronal de la fase 08 se instala adicionalmente `python -m pip install -r 08_Benchmark_MLP/requirements_torch.txt`, que fija la rueda oficial CUDA utilizada en Windows. En VS Code, se debe seleccionar como kernel el Python de `.venv`.

Los notebooks están organizados para ejecutarse manualmente de arriba hacia abajo. La ejecución de las celdas de entrenamiento ajusta modelos en memoria. El notebook de separación escribe los datos derivados y se detiene si la carpeta de destino ya existe; no es necesario repetir esa fase para continuar el proyecto.

## Git, archivos locales y comprobaciones

El primer commit de este repositorio representa un proyecto que ya estaba en marcha: SUB_001 estaba completada y las primeras comparaciones de modelos ya tenían resultados. Los dos commits técnicos previos de la refactorización se conservan en un respaldo local, documentado en el [registro de la base Git](00_trazabilidad/20261124_base_git.json). Para preparar el filtro en otra copia, desde la raíz:

```powershell
python scripts/preparar_git.py
python 08_Benchmark_MLP/soporte/aporte_mlp_s.py --verificar
```

El filtro de Git conserva el código y el texto de los notebooks, omitiendo outputs y metadatos locales únicamente en la versión que se guarda en Git. Los notebooks de trabajo mantienen sus resultados. Se versionan configuraciones, documentación, manifiestos y métricas agregadas; se excluyen credenciales, CSV por observación, datos originales y derivados, modelos, entornos y cachés.

Una copia local de los 91 archivos previos está en `.local_backups/20261124_pre_refactor.zip`. El [registro estructural](00_trazabilidad/README.md) contiene inventarios, mapa de movimientos, manifiestos anteriores y verificaciones. No se deben repetir los scripts operativos de SUB_001 para comprobar rutas.

Los hashes científicos se refieren a los archivos locales completos. Una copia obtenida solo de Git no incluye datasets, modelos, OOF individuales ni outputs históricos; para restaurar ese estado se necesitan sus copias autorizadas. La comprobación estructural no equivale a reproducir entrenamientos completos.

Los inventarios de la refactorización y el checkpoint post-SUB_002 son registros históricos. `scripts/verificar_checkpoint.py` contrasta las huellas de aquel estado; los cambios posteriores en documentación y dependencias impiden usarlo como verificación del estado actual. La fase 08 comprueba fuentes, índices, escaladores y OOF desde sus notebooks; el método y la trazabilidad se documentan en su README. El hash del README conservado en SUB_001 corresponde a su [snapshot anterior al checkpoint](00_trazabilidad/20261124_post_SUB_002/README_proyecto_anterior.md); los manifiestos de ambas submissions permanecen intactos.

## Recorrido completado

- **Primer EDA:** estructura, calidad básica, balance de clases, distribuciones y comparación de originales. [Conclusiones](01_EDA_primera_iteracion/02_conclusiones.md).
- **Separación:** reserva del test local y definición de funciones de cada archivo. [Notebook](02_Train_test_split/01_train_test_split.ipynb).
- **Segundo EDA:** antigüedad y actividad, concentración de llamadas anteriores, edad 80, canal, ceros y extremos. Las intuiciones de negocio se registraron como hipótesis. [Conclusiones](03_EDA_segunda_iteracion/02_conclusiones.md).
- **Modelamiento básico:** referencia constante, regresión logística y árbol pequeño, con evaluación comparable y revisión de estabilidad. [Notebook y resultados](04_Modelamiento_basico/01_modelamiento_basico.ipynb).
- **Diagnóstico OOF:** discriminación por segmento, pérdidas probabilísticas y comparación dentro y entre grupos. [Índice](05_Evaluacion_errores_SUB_001/README.md).
- **Modelos avanzados, evaluación inicial completada:** árboles, RF, LightGBM, CatBoost, XGBoost tradicional y paralelo, Extra Trees y DART. XGBoost paralelo obtuvo el mayor AUC CV observado (0.918385); LightGBM GBDT quedó muy cerca (0.918190) con menor costo histórico. [Índice y resultados](06_Modelos_avanzados/README.md).
- **Feature engineering, combinación completada:** diseño, screening de 29 configuraciones, blending de 18 mezclas y seis combinaciones con 33 ensembles adicionales. [Conclusiones de combinaciones](10_Feature_engineering/05_conclusiones_combinacion_features.md).

## Recorrido histórico y decisiones de cierre

La investigación y optimización están cerradas. SUB_004 fue enviada una sola vez y Kaggle confirmó COMPLETE, referencia 59184470 y puntaje público 0.920. El CSV tiene 62 702 filas y conserva la huella verificada en fase 12. No se cambiaron decisiones según holdout o leaderboard. Los registros de preparación se mantienen como evidencia histórica y el estado vigente consta en el manifiesto; el envío no cambia automáticamente la declaración de baseline operativo.


La fase 09 cerró la exploración arquitectónica con resultado negativo para el boosting residual frente al blending. La fase 10 completó diseño, screening, blending de componentes FE y combinación de familias. El máximo nuevo, **CAT F04+F06 + MLP F03+F07, 85/15**, obtiene AUC CV **0.919998464**, con mejora pequeña y tres folds frente a **CAT F06 + MLP F07 adición (0.919920717)**, que se conserva como referencia experimental. Se decidió cerrar feature engineering sin ablación e iniciar la preparación de la fase 11; sus experimentos ya se completaron y revisaron por separado. El baseline operativo **85 % XGBP_06 + 15 % MLP_S original** y SUB_003 permanecen intactos.

El notebook 04 de la fase 08 confirmó la continuidad de **XGBoost 85/15** tras comparar los tres boosters con los mismos pesos neuronales. Se cerró el blending acotado sin sustituir el baseline ni abrir más rejillas. El aprendizaje residual posterior se evaluó en la fase 09 y tampoco justificó sustituirlo.

La búsqueda de ponderaciones del notebook 03 propone **85 % XGBP_06 + 15 % MLP_S** como candidata al siguiente baseline experimental, dentro de una meseta competitiva de 15–21 %. El máximo del 17 % apenas mejora su AUC y tiene pérdidas mayores. Se recomienda congelar la candidata y detener el refinamiento sobre estas OOF; 90/10 conserva menores pérdidas y sirve de referencia para una validación posterior. Ninguna ponderación se validó de forma independiente ni se envió a Kaggle en esta fase.

La [fase 08](08_Benchmark_MLP/README.md) completó sus tres arquitecturas y una prueba de aporte incremental de MLP_S. Individualmente obtuvo AUC CV medio 0.913315, superior a Random Forest y por debajo de los tres boosters ajustados. Su mezcla predefinida de 10 % con XGBP_06 mejoró AUC CV en 0.000224, con mejora en cinco folds y menores pérdidas globales. Las [conclusiones de la continuación](08_Benchmark_MLP/02_conclusiones.md#aporte-incremental) justifican conservarla como componente candidato, sin seleccionar un peso final ni afirmar validación independiente. No se probó TabM ni especialización neuronal. El recorrido de árboles y optimización que sustenta las referencias se conserva a continuación.

La evaluación de [bosques paralelos de XGBoost, Extra Trees y LightGBM DART](06_Modelos_avanzados/notebooks/03_bosques_paralelos_extra_trees_y_dart.ipynb) está completada y sus métricas se exportaron. XGBoost se ejecutó con CUDA en la RTX 3070; DART y Extra Trees utilizaron CPU. No hace falta compilar bibliotecas para continuar.

La [fase 07: optimización de modelos](07_Optimizacion_de_modelos/README.md) cuenta con resultados persistidos de las búsquedas de [XGBoost paralelo](07_Optimizacion_de_modelos/notebooks/01_finetuning_xgboost_paralelo.ipynb), [CatBoost](07_Optimizacion_de_modelos/notebooks/02_finetuning_catboost.ipynb) y [LightGBM GBDT](07_Optimizacion_de_modelos/notebooks/03_finetuning_lightgbm.ipynb). Cada una evaluó ocho configuraciones frente a su propia versión sin finetuning, manteniendo los cinco folds originales.

El [notebook 04: comparación de finalistas](07_Optimizacion_de_modelos/notebooks/04_comparacion_finalistas.ipynb) contrasta `XGBP_06`, `CAT_07` y `LGB_06` e incorpora XGBoost paralelo sin finetuning como baseline común. Reutiliza las probabilidades OOF guardadas para revisar AUC, diferencias pareadas, pérdidas, segmentos y costo histórico, sin reentrenar. La selección sobre CV reutilizada puede ser optimista y no constituye una evaluación independiente. La preparación y el envío posteriores se documentan por separado en SUB_002.

La optimización inicial queda cerrada con 120 ajustes nuevos y las interpretaciones de los cuatro notebooks. XGBP_06 alcanza AUC CV **0.918723**, CatBoost ajustado **0.918559**, el baseline común **0.918385** y LightGBM ajustado **0.918361**. XGBP_06 mejora al baseline en los cinco folds y presenta las menores pérdidas globales; la magnitud pequeña de las diferencias y el costo se consideran en la [discusión final](07_Optimizacion_de_modelos/notebooks/04_comparacion_finalistas.ipynb). Los resultados y su procedencia se conservan en [FINALISTAS_20261124_235735_400995](07_Optimizacion_de_modelos/00_resultados/FINALISTAS_20261124_235735_400995/).

Se priorizan mejora esperada, costo de implementación, tiempo de entrenamiento y aprendizaje. Las hipótesis pendientes incluyen:

- Ajustes acotados de capacidad y regularización de los modelos globales más prometedores.
- Segmentación por antigüedad frente a modelos globales e interacciones.
- Representaciones de edad 80 y del valor concentrado de llamadas anteriores.
- Patrones de ceros y cambios de actividad entre períodos.
- Variantes con y sin columnas anteriores y tratamientos de extremos.

SUB_002 completa esta etapa operativa con XGBP_06 y puntaje público 0.919. Las nuevas exploraciones se retomarán cuando ayuden a diseñar o interpretar una hipótesis concreta, priorizando ROI. El test ya se utilizó en SUB_001 y en la selección de SUB_002; no debe presentarse como una evaluación final intacta. Los dos modelos operativos incorporan esas filas en su entrenamiento completo. Futuras búsquedas se plantearán sobre el entrenamiento de desarrollo, y cualquier nuevo envío será una decisión separada.

## Herramientas de apoyo

Se emplearon herramientas de inteligencia artificial como apoyo en la elaboración de código y documentación. La evidencia experimental se documenta mediante configuraciones, versiones, métricas y archivos de trazabilidad; las hipótesis y limitaciones se distinguen de los resultados observados.

## Supuestos y documentación

Se interpreta cada fila como un cliente independiente y se asumen poblaciones comparables. No hay fechas disponibles para una validación temporal. El primer EDA examinó las etiquetas del train original completo; la separación posterior limita nuevas consultas al test reservado, pero no elimina esa exposición inicial.

Las conclusiones distinguen hallazgos, intuiciones e hipótesis de experimentación, con redacción neutra. Las concentraciones de edad 80 y llamadas anteriores continúan documentadas como patrones de origen abierto.

## Investigación posterior al concurso — Benchmark computacional

La [fase 13](13_Benchmark_computacional/README.md) caracteriza W00300 sin reentrenar, destilar ni abrir etiquetas reservadas. El [notebook ejecutado](13_Benchmark_computacional/notebooks/01_benchmark_teacher.ipynb) conserva 13 260 mediciones temporales y pruebas de memoria en 16 procesos independientes, sobre desarrollo y con CPU/RTX 3070.

El payload de modelos y preprocesadores ocupa **8.967 MiB**. La latencia individual E2E mediana fue **11.75 ms en CPU** y **19.04 ms en híbrido**. Para 117 043 registros, el throughput fue aproximadamente **120 mil/s en CPU** y **179 mil/s en híbrido**. Las [conclusiones](13_Benchmark_computacional/02_conclusiones.md) documentan componentes dominantes, memoria, referencias de entrenamiento y limitaciones de instrumentación y actividad de fondo. Estas cifras no representan un SLA ni una evaluación predictiva independiente. La destilación se estudia posteriormente en la [fase 14](14_Knowledge_distillation/README.md).

## Knowledge Distillation — Prueba de concepto completada

La [fase 14](14_Knowledge_distillation/README.md) completó diez teachers internos de tres folds (70 componentes) y 45 students de arquitectura N1 fija. Se verificaron cinco contextos de targets, nueve OOF individuales, 56 épocas y quince comparaciones pareadas de inicialización, optimizador, batches y RNG. No se usó el teacher definitivo para targets ni se abrieron etiquetas reservadas.

| Configuración | AUC CV medio entre semillas | Δ frente al control |
|---|---:|---:|
| Control supervisado, α=0 | 0.917872355 | — |
| Destilación híbrida, α=0.5 | 0.918893379 | +0.001021024 |
| Destilación pura, α=1 | **0.919172768** | **+0.001300413** |

Ambas variantes mejoran en 15/15 pares fold-semilla, sin tratarlos como muestras independientes. α=1 conserva una brecha de 0.001177879 respecto a W00300: no alcanza aún la pérdida máxima preliminar de 0.0005. Cada student+preprocesador ocupa **21 418 bytes**, unos **439× menos payload**, sin afirmar un ahorro proporcional de latencia o RAM. El [notebook 02](14_Knowledge_distillation/notebooks/02_prueba_de_concepto.ipynb) y las [conclusiones](14_Knowledge_distillation/03_conclusiones.md) documentan probabilidades, fidelidad, poblaciones, convergencia, costos y límites. La optimización se completó posteriormente en fases 15 y 16, descritas a continuación.

## Destilación definitiva y cierre oficial — 2 de diciembre de 2026

La [fase15](15_Optimizacion_destilacion/notebooks/01_alpha_temperatura.ipynb) completó la rejilla acotada α×T con 150 ajustes nuevos y referencias reutilizadas. MLP_S con **α=0.75, T=4** obtuvo AUC CV **0.919265786355**, Log Loss OOF **0.259858556** y Brier **0.074522598**. No alcanzó el objetivo preliminar de retención.

La [fase16](16_Capacidad_neuronal/README.md) aisló el efecto del ancho: 30 ajustes nuevos, tres semillas, cinco folds históricos, mismos targets, batches, pérdida, preprocesamiento y 56 épocas. MLP_M obtuvo **0.919719636765** y **MLP_L**, **0.919843457517**. Se congeló L (28→256→128→1, 40449 parámetros), sin seleccionar la mejor semilla ni ensamblar students.

| Comparación final | W00300 | MLP_L destilada |
|---|---:|---:|
| AUC CV medio | 0.920350647439 | 0.919843457517 |
| AUC OOF (media de métricas para student) | 0.920322733391 | 0.919782503695 |
| Log Loss OOF | 0.257417599 | 0.258475452 |
| Brier OOF | 0.073874382 | 0.074157803 |
| Payload modelos+preprocesadores | 9402434 bytes | 167210 bytes |
| Latencia CPU E2E individual, instancia definitiva | 11.753 ms histórica | 2.343 ms |
| Throughput CPU E2E, 117043 filas | ≈120 mil/s histórico | ≈1.128 millones/s |

Brecha de AUC: **0.000507189922**. El objetivo de pérdida ≤0.0005 queda pendiente por **0.000007189922**; no se abre otra búsqueda. La compresión en disco es **56.23×**. Los tiempos comparan sesiones distintas y no garantizan ahorro proporcional de RAM o latencia.

[SUB_005](99_Submissions/SUB_005/README.md) está **COMPLETE**, referencia **59256227**, puntaje público **0.920**. Se generaron targets OOS sobre cuatro folds del train original mediante 28 componentes teacher, y se entrenó **un único student** sobre las 146304 filas, con semilla20001 prefijada. El test oficial solo se transformó y predijo. Hubo un único envío; No se solicitó cambiar la selección de SUB_004.

El [notebook académico final](99_Submissions/SUB_004/Solucion_final.ipynb) conserva el procedimiento de SUB_004 y añade la reproducción completa de SUB_005, con reanudación verificable y envío desactivado. La fase16 consumió exactamente **59 ajustes**, sin nuevas dependencias, commit o push.

**Objetivos:** superar AUC 0.80 y completar el recorrido de aprendizaje están cumplidos; queda pendiente la pérdida de AUC ≤0.0005 y no se afirma victoria en el concurso. **Limitaciones:** desarrollo reutilizado durante la selección, antiguo holdout expuesto y ahora incorporado al ajuste final, ausencia de validación temporal, un único dataset y diferencias pequeñas sin prueba de superioridad estadística. M/L no tienen controles supervisados de igual ancho. El score público redondeado no es una evaluación de significación ni decide nuevos ajustes.

La investigación del diplomado queda **oficialmente cerrada**. Las [conclusiones de fase16](16_Capacidad_neuronal/02_conclusiones.md) distinguen observaciones, inferencias, hipótesis y pendientes de validación. No se inicia otra fase.
