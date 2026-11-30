# Conclusiones — boosting neuronal residual

## Decisión de la fase

**Se conserva el ensemble horizontal 85 % XGBP_06 + 15 % MLP_S como baseline para feature engineering.** Ninguna configuración residual supera su AUC medio ni gana frente a él en alguno de los cinco folds externos. La mejor corrección residual mejora marginalmente a XGBP_06 individual, sin consistencia entre folds y con pérdidas peores que el horizontal.

La ejecución `RES_20261130_152814_158226` comenzó el **30/11/2026 a las 10:28, hora de Lima**. Se completaron **40 boosters**, **15 selecciones internas de épocas** y **15 modelos residuales externos**, uno de ellos con cero actualizaciones por selección de la época inicial. El entrenamiento y la persistencia duraron **403.7 segundos**, unos 6.7 minutos, en la RTX 3070. No se accedió al holdout local ni al test de Kaggle y no se realizaron submissions.

## 1. Metodología y alcance de la anidación

Se mantuvieron las 117 043 filas, los 14 predictores y los cinco folds históricos. Cada entrenamiento externo T se dividió en A/B para seleccionar épocas, con los mismos índices internos de la fase 08. Se entrenaron tres boosters cross-fitted exclusivamente en A para producir sus offsets y otro en todo A para predecir B. Así, las etiquetas de B no intervinieron en ninguno de los boosters utilizados por el selector neuronal. Las etiquetas de la validación externa V quedaron fuera de todos los nuevos ajustes y de la selección de épocas.

Después de fijar las épocas, se reiniciaron red y escalador sobre T, utilizando otros tres offsets cross-fitted de T. V se predijo con el booster entrenado en todo T. Los ocho boosters por fold y sus offsets se compartieron entre las tres arquitecturas. Las OOF históricas globales se utilizaron **solo como referencias**, no como datos para aprender residuos dentro de los folds.

La red minimizó BCEWithLogitsLoss de `logit_XGBP + residual`, con **eta de entrenamiento siempre igual a 1**. No se usó MSE sobre residuos de probabilidades. La salida fue escalar, libre de signo y sin sigmoid; la última capa se inicializó en cero. Los cinco eta de inferencia modularon el mismo modelo de cada arquitectura y fold, sin ajustes adicionales.

La selección incluyó la época 0. Si entrenar no mejoraba BCE interna, se conservaba la identidad del booster. Las imputaciones y escaladores se ajustaron exclusivamente en A durante selección y T durante reajuste. En RES_MLP_S_LOGIT, el margen cross-fitted se añadió y estandarizó con esa misma elegibilidad.

**Limitación histórica:** los parámetros XGBP_06 y el baseline horizontal fueron elegidos antes mediante estos mismos folds. La anidación controla los nuevos ajustes y épocas, pero no elimina aquella selección previa ni convierte toda la investigación en evaluación independiente.

## 2. ¿Mejora a XGBP_06 y supera al horizontal?

| Configuración | AUC CV medio | DE entre folds | AUC OOF agrupado | Log loss OOF | Brier OOF |
|---|---:|---:|---:|---:|---:|
| **Horizontal 85/15** | **0.918987914** | **0.002796390** | **0.918972028** | **0.259940244** | **0.074668579** |
| XGBP_06 individual | 0.918722741 | 0.002804237 | 0.918704870 | 0.260044395 | 0.074718566 |
| MLP_S individual | 0.913315117 | 0.002931499 | 0.913116868 | 0.273063521 | 0.078366149 |
| RES_MLP_S, mejor eta: 0 | 0.918722741 | 0.002804237 | 0.918704870 | 0.260044395 | 0.074718566 |
| **RES_MLP_M, eta 0.25** | **0.918733108** | **0.002785589** | **0.918710789** | **0.260018882** | **0.074707011** |
| RES_MLP_S_LOGIT, eta 0.25 | 0.918724612 | 0.002794197 | 0.918707795 | 0.260022638 | 0.074709786 |

**Observación:** el mayor AUC residual corresponde a RES_MLP_M con eta 0.25. Su delta CV frente a XGBP_06 es **+0.000010367**, y frente al horizontal **−0.000254806**. La mejora de AUC agrupado frente al booster es aún menor, aproximadamente **+0.000005918**. Ambas agregaciones se conservan porque comparan pares de observaciones de forma distinta.

El modelo mejora AUC frente a XGBP_06 en **dos de cinco folds**, no en todos. Sus deltas de AUC frente al horizontal son aproximadamente −0.000366, −0.000202, −0.000230, −0.000253 y −0.000223: pierde en los cinco. Las otras catorce combinaciones arquitectura–eta tampoco superan al horizontal en algún fold.

La mejor corrección reduce ligeramente las pérdidas respecto de XGBP_06, pero frente al horizontal aumenta log loss en **0.000078638** y Brier en **0.000038432**. No existe una ganancia convincente que permita sustituir el baseline. La regla práctica de adopción fijada antes del entrenamiento no admite ninguna configuración.

**Inferencia:** hay una mejora numérica marginal sobre el booster individual en el máximo exploratorio, sin evidencia de una mejora estable entre particiones. La hipótesis de superar al blending horizontal no queda respaldada para estas configuraciones y este protocolo.

## 3. ¿Influye la intensidad de corrección?

| Eta de inferencia | RES_MLP_S | RES_MLP_M | RES_MLP_S_LOGIT |
|---|---:|---:|---:|
| 0.00 | 0.918722741 | 0.918722741 | 0.918722741 |
| 0.25 | 0.918718786 | **0.918733108** | **0.918724612** |
| 0.50 | 0.918708304 | 0.918723930 | 0.918714203 |
| 0.75 | 0.918689557 | 0.918700815 | 0.918694386 |
| 1.00 | 0.918666105 | 0.918663004 | 0.918665213 |

Son AUC CV medios de modelos entrenados con eta=1. Reducir eta durante inferencia amortigua una corrección que, con su intensidad completa, empeora el AUC de las tres arquitecturas respecto del booster. RES_MLP_S logra su mayor AUC con eta=0, es decir, sin usar la corrección. Las otras dos alcanzan su máximo con 0.25, aunque ninguno se acerca al horizontal.

La pérdida también depende de eta. Por ejemplo, RES_MLP_M pasa de log loss 0.260103056 con eta=1 a 0.260018882 con eta=0.25. Esto respalda una corrección conservadora **dentro de este experimento**, no la selección independiente de eta: se eligió comparando las mismas OOF externas.

## 4. ¿Aporta valor incluir el logit como entrada?

RES_MLP_S_LOGIT usa 15 entradas, frente a las 14 de RES_MLP_S. Con eta=0.25 su AUC supera al de la red pequeña sin logit por aproximadamente **0.000005826**, pero solo mejora al booster en dos folds y queda **0.000263302** por debajo del horizontal en la media CV. Con eta=1 no mejora a RES_MLP_S.

**Conclusión:** no se observa un valor adicional convincente del logit como predictor. Hay diferencias pequeñas en algunas intensidades, pero no una ventaja que justifique adoptar esta variante. No se afirma que el logit nunca pueda ser útil en otros problemas o protocolos.

## 5. Convergencia y magnitud de las correcciones

| Arquitectura | Épocas seleccionadas, folds 1–5 | Selección interna | Reajuste externo |
|---|---|---:|---:|
| RES_MLP_S | 6, 5, 3, 0, 12 | 23.0 s | 7.2 s |
| RES_MLP_M | 7, 18, 11, 1, 9 | 31.6 s | 14.6 s |
| RES_MLP_S_LOGIT | 6, 9, 11, 1, 4 | 23.1 s | 8.9 s |

Los ajustes internos se detuvieron por paciencia, sin alcanzar 150 épocas. En el fold 4 de RES_MLP_S, la mejor opción fue la época 0. Las pérdidas de ajuste suelen bajar mientras la validación se estabiliza o empeora tras pocas épocas, patrón compatible con sobreajuste de la corrección.

Las curvas de ajuste y validación parten de boosters de distinta fuerza: los offsets de ajuste A proceden de modelos entrenados en 2/3 de A, mientras que B usa el modelo entrenado en todo A. Por ello una pérdida de validación inicialmente menor no debe interpretarse como una contradicción o como una brecha resustitutiva convencional.

La corrección cruda de RES_MLP_M tiene media aproximadamente **0.003673 logits**, media absoluta **0.026420**, percentiles 1–99 **[−0.155386, +0.180179]** y máximo absoluto **5.937486**. Suele ser pequeña, pero existen colas grandes; no se recortaron. Con eta=0.25, la media absoluta efectiva es **0.006605 logits** y el cambio absoluto medio de probabilidad **0.000546**. Con eta=1, este último aumenta a **0.002163**.

RES_MLP_S mantiene corrección exactamente cero en aproximadamente el 20 % de las OOF, por el fold con época 0. La salida de las otras redes presenta ambos signos. No se restringió la corrección a aumentar o disminuir probabilidades.

**Hipótesis:** parte de la degradación con eta=1 podría relacionarse con correcciones demasiado fuertes en ciertos casos o con aprender fluctuaciones de los offsets. No se identificó causalmente ese mecanismo ni se probaron modificaciones adicionales.

## 6. Distribución de offsets cross-fitted y de inferencia

Los promedios descriptivos de los cinco folds muestran:

| Origen del offset | Media del logit | DE del logit | AUC | Log loss |
|---|---:|---:|---:|---:|
| Cross-fitted sobre T, entrenado con 2/3 de T | 1.961397 | 2.301630 | 0.918085 | 0.261120 |
| Validación externa V, booster entrenado en todo T | 1.954472 | 2.298281 | 0.918723 | 0.260044 |
| Cross-fitted sobre A, entrenado con 2/3 de A | 1.969735 | 2.303358 | 0.917538 | 0.262309 |
| Validación interna B, booster entrenado en todo A | 1.954315 | 2.300261 | 0.918175 | 0.260551 |

La media y desviación de logits son próximas, pero no idénticas. También cambian la muestra evaluada y el tamaño de entrenamiento del booster. No se puede atribuir toda diferencia de pérdidas exclusivamente al tamaño de entrenamiento, ni concluir igualdad de distribuciones a partir de dos momentos.

**Hipótesis pendiente:** el cambio entre offsets de cross-fitting y offsets de un booster reajustado podría dificultar la transferencia de la corrección. Se registró como limitación del procedimiento; no se afirma que explique por sí solo el resultado negativo.

## 7. ¿Hay mejoras consistentes entre poblaciones?

Para el mejor residual observado, RES_MLP_M con eta=0.25:

| Población | AUC residual | AUC horizontal 85/15 | Delta vs XGBP_06 | Delta vs horizontal |
|---|---:|---:|---:|---:|
| Nuevos | 0.815709 | 0.816018 | −0.000021 | −0.000308 |
| Medios | 0.912649 | 0.912873 | +0.000035 | −0.000224 |
| Antiguos | 0.886694 | 0.887322 | +0.000018 | −0.000628 |
| EDAD=80 | 0.923747 | 0.923974 | −0.000015 | −0.000227 |
| Otras edades | 0.916009 | 0.916297 | +0.000015 | −0.000288 |

La mejor corrección global queda por debajo del horizontal en esos cinco grupos y en las seis intersecciones. Frente al booster, las mejoras son mixtas y pequeñas. Las métricas de las otras arquitecturas y de todos los eta se conservan en las tablas; no se entrenaron modelos por población.

Las pérdidas no siguen necesariamente al AUC: en medios, el mejor residual reduce log loss frente al horizontal en aproximadamente **0.000343** y Brier en **0.000025**, aunque tenga menor AUC. En antiguos empeora ambas pérdidas. La mejora de una métrica local no constituye una superioridad general de la arquitectura.

La descomposición del AUC separa pares dentro de grupos y entre poblaciones, y conserva sus contribuciones ponderadas. Esos diagnósticos no modifican la decisión global ni identifican efectos causales de antigüedad o edad 80.

## 8. Complejidad, integridad y baseline para feature engineering

Los 40 boosters consumieron **263.4 segundos de ajuste** y se compartieron entre las arquitecturas. Los costos neuronales de la tabla anterior no vuelven a sumar esa preparación tres veces; cambiar eta tampoco requiere entrenar otra red. La infraestructura anidada es necesaria para la honestidad de la comparación, pero aumenta el costo y la complejidad del procedimiento sin una mejora sobre el baseline.

La verificación comprobó exclusión de V de todos los nuevos entrenamientos, exclusión de B de los boosters del selector, cobertura cross-fitted exactamente una vez por fila, índices históricos, aislamiento de escaladores y coincidencia de las métricas persistidas. Los cinco boosters externos reprodujeron sus OOF históricas con diferencia máxima **0.0**. Los 15 sistemas persistidos se recargaron para las cinco intensidades: **75 controles, diferencia máxima 0.0**.

**Decisión:** el incremento de complejidad no justifica adoptar la arquitectura híbrida. Se conserva **XGBP_06 + MLP_S horizontal 85/15** como baseline para la siguiente fase de feature engineering y se cierra la exploración arquitectónica. El resultado negativo queda documentado; no se proponen ni ejecutan nuevas arquitecturas residuales, intensidades o búsquedas para intentar revertirlo.

El alcance se limita a estas configuraciones, una inicialización por fold y las condiciones registradas. La selección de arquitectura y eta se hizo sobre desarrollo reutilizado; las cinco particiones se solapan en entrenamiento y no son cinco pruebas independientes. Los parámetros del booster y el baseline ya tuvieron selección histórica sobre estas etiquetas. No se presenta el máximo residual como rendimiento independiente del proceso completo.

Evidencia: [notebook ejecutado](notebooks/01_benchmark_boosting_residual.ipynb), [protocolo](README.md), [ejecución completa](00_resultados/RES_20261130_152814_158226/), [configuración](00_resultados/RES_20261130_152814_158226/configuracion.json), [manifiesto de entrenamiento](00_resultados/RES_20261130_152814_158226/manifiesto_entrenamiento.json) y [manifiesto de análisis](00_resultados/RES_20261130_152814_158226/manifiesto_analisis.json). Modelos, transformadores, índices y predicciones por observación permanecen locales conforme a Git.
