# Conclusiones — benchmark MLP

La fase se ejecutó el **29/11/2026, hora de Lima**, con identificador UTC `MLP_20261130_025939_587466`. Se completaron 15 selecciones internas de épocas y 15 reajustes externos desde cero, sobre 117 043 filas de desarrollo y 14 predictores. No se cargaron el holdout local, el test de Kaggle ni los modelos de las submissions. El proceso completo de entrenamiento y persistencia duró **561.6 segundos** (9.4 minutos), usando PyTorch 2.11.0+cu128 y una RTX 3070.

## Observaciones: resultado global

| Modelo | AUC CV medio | DE entre folds | AUC OOF agrupado | Log loss OOF | Brier OOF |
|---|---:|---:|---:|---:|---:|
| XGBP_06 | 0.918723 | 0.002804 | 0.918705 | 0.260044 | 0.074719 |
| CAT_07 | 0.918559 | 0.002966 | 0.918530 | 0.260671 | 0.074907 |
| LGB_06 | 0.918361 | 0.002948 | 0.918337 | 0.260807 | 0.074986 |
| **MLP_S** | **0.913315** | **0.002931** | **0.913117** | **0.273064** | **0.078366** |
| MLP_M | 0.912871 | 0.003191 | 0.912737 | 0.273642 | 0.078569 |
| MLP_L | 0.911523 | 0.003246 | 0.910837 | 0.275336 | 0.078937 |
| RandomForest_300 | 0.909422 | 0.002546 | 0.909400 | 0.287928 | 0.084421 |

Los boosters corresponden a las configuraciones ganadoras posteriores al ajuste de la fase 07; Random Forest es la referencia congelada de la fase 06. No se reentrenó ningún árbol. Las pérdidas se calcularon sobre las probabilidades OOF guardadas, en float64 y con las mismas etiquetas.

Las tres redes superan el AUC medio de Random Forest y reducen sus pérdidas globales, pero quedan por debajo de los tres boosters. Frente a XGBP_06, la diferencia media de AUC es **−0.005408** para MLP_S, **−0.005852** para MLP_M y **−0.007199** para MLP_L. XGBP_06 supera a cada red en los cinco folds; la diferencia con MLP_S varía entre −0.006003 y −0.004722. Es un patrón consistente en estas particiones, no una prueba formal de superioridad poblacional.

MLP_S supera a Random Forest en AUC CV medio por **0.003893**. Su diferencia respecto de MLP_M es solo **0.000444**; el orden observado no demuestra que la arquitectura pequeña sea universalmente mejor. El AUC OOF agrupado y la media de AUC por fold responden a agregaciones diferentes: el agrupado compara también puntuaciones producidas por modelos distintos. Por ello ambos se informan y no se espera igualdad exacta.

El AUC mínimo/máximo neuronal es 0.909519/0.916238 para MLP_S, 0.909142/0.916524 para MLP_M y 0.908420/0.915735 para MLP_L. Los promedios de log loss y Brier por fold, casi iguales a sus valores agrupados por el equilibrio de tamaños, se conservan sin redondeo en `comparacion_general.csv`.

## Observaciones: convergencia y generalización

| Modelo | Épocas elegidas, folds 1–5 | AUC de ajuste medio | Brecha ajuste − validación | Selección + reajuste |
|---|---|---:|---:|---:|
| MLP_S | 86, 91, 129, 90, 96 | 0.919526 | 0.006210 | 229.7 s |
| MLP_M | 49, 54, 61, 59, 58 | 0.919882 | 0.007011 | 166.4 s |
| MLP_L | 41, 45, 65, 42, 62 | 0.921780 | 0.010257 | 156.3 s |

El AUC de ajuste utiliza **todas las filas de entrenamiento externo de cada fold** (93 634 o 93 635), con el modelo reajustado y dropout desactivado. No se calcula en la validación interna ni sobre la unión de predicciones de ajuste. Es una medición resustitutiva; las cinco muestras se solapan.

Todas las pérdidas registradas son finitas. Los 15 ajustes internos se detuvieron por paciencia de 15 épocas, antes de alcanzar 150. Las pérdidas internas descienden con fuerza al inicio y después se estabilizan o fluctúan. La pérdida de ajuste sigue bajando mientras la validación se estanca; la separación es más marcada en MLP_L, especialmente en los folds 3 y 5. No fue necesario cambiar la configuración por inestabilidad o memoria.

**Inferencia:** el aumento de capacidad y los cambios simultáneos de dropout se asocian con mayor ajuste resustitutivo y peor desempeño externo en este experimento. El patrón es compatible con mayor sobreajuste; no permite atribuir el efecto exclusivamente al número de neuronas. También intervienen regularización, optimización, inicialización y épocas seleccionadas.

La menor brecha de MLP_S frente a los boosters no implica que generalice mejor: su AUC externo y sus pérdidas son peores. Una brecha pequeña puede acompañar a una capacidad predictiva insuficiente. Tampoco se transfieren de manera exacta los óptimos internos al reajuste externo: éste tiene más filas y más pasos por época.

Las curvas de calibración OOF por deciles de MLP y boosters están próximas a la diagonal agregada. Las mayores pérdidas neuronales indican menor calidad probabilística conjunta, **no demuestran por sí solas un problema exclusivo de calibración**; también reflejan resolución/discriminación. Los deciles pueden ocultar errores locales y no tienen intervalos de confianza. No se aplicó recalibración.

## Observaciones: poblaciones

Los segmentos se conservan exactamente como en las fases anteriores. Todos los segmentos globales y sus folds tienen ambas clases; no fue necesario declarar AUC no definido. La tabla completa conserva tamaños, positivos, negativos, prevalencia y variación por fold, además de log loss y Brier para cada modelo.

Los nuevos tienen **52 602** observaciones, **49 526** positivos y **3 076** negativos (94.15 % de recarga); medios, **28 470**, **14 690** y **13 780** (51.60 %); antiguos, **35 971**, **27 297** y **8 674** (75.89 %). EDAD=80 reúne **35 296** filas (26 744 positivos, 8 552 negativos); otras edades, **81 747** (64 769 y 16 978). Las categorías de edad se solapan con las de antigüedad.

| Población | MLP_S | MLP_M | MLP_L | XGBP_06 | CAT_07 | LGB_06 | RF |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nuevos | 0.804391 | 0.802150 | 0.790766 | 0.815731 | 0.815782 | 0.815079 | 0.813861 |
| Medios | 0.902396 | 0.901673 | 0.901597 | 0.912614 | 0.912378 | 0.912118 | 0.897000 |
| Antiguos | 0.878505 | 0.879395 | 0.876808 | 0.886676 | 0.886687 | 0.885930 | 0.868496 |
| EDAD=80 | 0.918243 | 0.917671 | 0.916650 | 0.923762 | 0.923287 | 0.923610 | 0.914879 |
| Otras edades | 0.910416 | 0.910086 | 0.907802 | 0.915994 | 0.915987 | 0.915524 | 0.906509 |

Son **AUC OOF agrupados dentro de cada población**, no promedios de AUC de sus folds. El ordenamiento interno es más débil en nuevos para todas las familias. Las tres redes quedan por debajo de los tres boosters en los cinco grupos principales y en las seis intersecciones. MLP_M mejora ligeramente a MLP_S en antiguos (0.879395 frente a 0.878505), y en EDAD=80 × antiguos (0.880983 frente a 0.877571); ambas siguen por debajo de los boosters. No aparece una población donde estas redes justifiquen reemplazar al mejor modelo arbóreo.

| Población | Log loss MLP_S | Log loss XGBP_06 | Brier MLP_S | Brier XGBP_06 |
|---|---:|---:|---:|---:|
| Nuevos | 0.170631 | 0.166195 | 0.043231 | 0.042221 |
| Medios | 0.386105 | 0.360139 | 0.118540 | 0.111486 |
| Antiguos | 0.333387 | 0.318063 | 0.097950 | 0.093141 |
| EDAD=80 | 0.279439 | 0.266696 | 0.080796 | 0.077485 |
| Otras edades | 0.270311 | 0.257173 | 0.077317 | 0.073524 |

Las pérdidas menores en nuevos no significan que su ordenamiento sea más fácil: con 94.15 % de positivos, predecir una alta probabilidad para muchos casos ya produce pérdidas relativamente pequeñas. Las comparaciones de pérdidas entre modelos dentro del mismo segmento sí comparten esa referencia. En MLP_S la mayor desventaja probabilística frente a XGBP_06 aparece en medios: +0.025965 de log loss y +0.007054 de Brier.

La descomposición exacta del AUC por antigüedad muestra que **74.68 % de los pares positivo–negativo** pertenecen a segmentos distintos. En MLP_S, el AUC condicionado a pares entre grupos es 0.928551 y dentro de grupos 0.867594; sus contribuciones ponderadas reconstruyen 0.913117. En XGBP_06 son 0.932749 y 0.877281. El AUC global alto recoge mucha discriminación entre poblaciones y no equivale a lograr 0.91 dentro de cada una. Los pesos son de pares positivo–negativo, no proporciones de filas ni efectos causales de antigüedad.

La diferencia por edad 80 es un hecho predictivo condicionado al grupo; no establece que 80 sea una edad literal, un valor censurado o un código. Esas explicaciones siguen siendo hipótesis sobre el origen de los datos.

## Observaciones e hipótesis: complementariedad

Para MLP_S frente a XGBP_06, la correlación Pearson de probabilidades es **0.975197**, Spearman **0.951755** y la correlación de residuos `y − p` **0.969736**. La diferencia absoluta media entre probabilidades es **0.035092**, y el percentil 95 es **0.137630**. El desacuerdo de clase con umbral descriptivo 0.5 afecta al 2.24 % de las filas; ese umbral no fue elegido por costos de negocio.

La correlación de probabilidades entre cualquiera de las MLP y los tres boosters va aproximadamente de **0.9707 a 0.9758**. Hay diferencias, pero predomina el acuerdo global. Dentro de nuevos, MLP_S y XGBP_06 correlacionan 0.954790 en probabilidades y **0.986521 en residuos**: una correlación algo menor de las probabilidades no equivale a errores independientes.

MLP_S tiene menor pérdida individual que XGBP_06 en **44.60 %** de las observaciones, pero su pérdida media es mayor. En nuevos gana individualmente en 51.88 % y aun así empeora el log loss medio en 0.004436. La magnitud de los errores importa, no solo contar aciertos o casos favorables. Los 100 mayores desacuerdos de cada par red–booster quedan guardados con ID, fold y ambas probabilidades, como diagnóstico retrospectivo.

**Hipótesis abierta:** las discrepancias podrían contener señal útil para un ensemble pequeño. También podrían reflejar mayor ruido, errores de escala o subajuste. Ninguna explicación queda identificada por la correlación o los casos extremos. No se construyó ninguna mezcla y no se midió ninguna mejora de ensemble.

## Conclusiones respaldadas y siguiente decisión

1. **Aprendizaje competitivo parcial:** las tres redes aprenden relaciones que superan esta configuración de Random Forest en el resultado global. No superan los boosters ajustados ni muestran liderazgo en las poblaciones examinadas.
2. **Capacidad adicional sin ganancia observada:** MLP_M y MLP_L no mejoran el promedio de MLP_S bajo este preprocesamiento y presupuesto. Se conserva MLP_S como referencia neuronal de esta fase, sin declararla óptima ni seleccionarla para una nueva submission.
3. **Heterogeneidad confirmada como diagnóstico:** nuevos, medios y antiguos tienen prevalencias y capacidad de ordenamiento distintas. Esto respalda seguir informando métricas por población; **no demuestra que entrenar especialistas mejore al modelo global**.
4. **Ensembles:** merece la pena, si se autoriza una fase posterior, un experimento acotado que contraste boosters solos con boosters más MLP_S. Debe separar la selección de pesos de su evaluación, por ejemplo con una capa de validación apropiada. No conviene buscar muchas mezclas sobre estas OOF y presentar su máximo como ganancia independiente. Con la correlación alta y las pérdidas peores, el beneficio esperado es incierto; incluir las tres MLP aumenta complejidad sin respaldo actual.
5. **Especialización neuronal:** prioridad baja por ahora. Ningún segmento muestra ventaja sobre boosters. Una pequeña mejora de MLP_M en antiguos motiva una hipótesis sobre capacidad por población, pero no basta para justificar redes separadas ni mixture of experts.
6. **TabM:** permanece como alternativa de investigación si el objetivo incluye aprendizaje de Deep Learning tabular. Este benchmark de MLP convencionales no prueba ni descarta su utilidad. Para maximizar AUC con ROI acotado, se prioriza primero comprobar si la diversidad ya disponible aporta valor antes de abrir otra familia y su preparación experimental.

Estas recomendaciones no se ejecutaron dentro de esta fase.

## Limitaciones y evidencia

Se comparan configuraciones concretas, con escalado estándar y sin transformaciones de colas, nuevas variables, scheduler o búsqueda adicional. La anchura, profundidad, dropout y duración cambian conjuntamente. Se usa una sola inicialización por fold; no se separa la incertidumbre de muestra de la del optimizador. Los cinco folds se solapan en entrenamiento, y su desviación no es un intervalo de confianza ni justifica un test t ingenuo.

Los boosters ya se seleccionaron sobre la misma CV; las tres arquitecturas también se comparan sobre desarrollo reutilizado. La selección de épocas sí está aislada internamente, pero toda la investigación no constituye una evaluación anidada independiente. El primer EDA había visto etiquetas del train original completo. Esta fase no accedió al holdout ni elimina esa exposición histórica. Los tiempos de árboles son históricos y no permiten afirmar una aceleración controlada de GPU frente a CPU.

La verificación comprobó hashes, OOF alineadas, índices internos, tamaños y medias de los escaladores, métricas y certificados de recarga. Los 15 modelos externos recargados reprodujeron su fold con diferencia máxima **0.0**, bajo tolerancia absoluta 1e-7. No se repitió el entrenamiento completo para demostrar identidad entre ejecuciones.

Evidencia principal: [notebook ejecutado](notebooks/01_benchmark_mlp.ipynb), [método y trazabilidad](README.md), [comparación global](00_resultados/MLP_20261130_025939_587466/comparacion_general.csv), [métricas por población](00_resultados/MLP_20261130_025939_587466/metricas_por_segmento.csv) y [complementariedad](00_resultados/MLP_20261130_025939_587466/metricas_complementariedad.csv). Las comprobaciones se ejecutan en el notebook; los CSV por observación y pesos permanecen locales conforme a Git.
