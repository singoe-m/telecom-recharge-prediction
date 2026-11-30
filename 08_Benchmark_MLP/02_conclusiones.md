# Conclusiones de la fase 08 — redes MLP y blending

## Síntesis y decisión vigente

La fase evaluó tres redes globales y tres extensiones de blending sobre las mismas **117 043 filas de desarrollo** y cinco folds históricos. La configuración final de referencia experimental se conserva en **85 % XGBP_06 + 15 % MLP_S**:

| Métrica del baseline vigente | Resultado |
|---|---:|
| ROC AUC CV medio | **0.918987914** |
| ROC AUC OOF agrupado | **0.918972028** |
| Log loss OOF | **0.259940244** |
| Brier OOF | **0.074668579** |

**Observaciones:** MLP_S fue la mejor red individual, con AUC CV 0.913315, por encima de Random Forest y por debajo de los tres boosters. Las mezclas mostraron aporte complementario en estas OOF. El máximo observado de XGBoost + MLP_S fue 83/17, con AUC CV 0.918994218, pero su diferencia frente a 85/15 es pequeña y sus pérdidas son mayores. LightGBM recibió la mayor ganancia marginal de la red, sin alcanzar el mayor AUC absoluto.

**Conclusión de continuidad:** se conserva 85/15 y se cierra la exploración acotada de blending. No se inició aprendizaje residual neuronal, ni se realizaron nuevas submissions durante esta fase.

**Límite común:** el ranking y las ponderaciones se examinaron sobre desarrollo reutilizado. Los bootstrap son condicionales a predicciones congeladas; no incorporan toda la incertidumbre del entrenamiento ni corrigen selección previa o multiplicidad. El resultado no es una evaluación independiente de generalización.

## Recorrido experimental

- [Benchmark de las tres MLP](#benchmark-mlp).
- [Aporte incremental de MLP_S](#aporte-incremental).
- [Optimización de ponderaciones](#optimizacion-ponderaciones).
- [Comparación de blending entre boosters](#blending-comparativo).

Los apartados conservan las observaciones, inferencias e hipótesis de cada etapa en orden experimental. Las decisiones o pruebas pendientes descritas en una etapa reflejan ese momento; la síntesis anterior y la comparación final recogen la decisión vigente.


<a id="benchmark-mlp"></a>

## 1. Benchmark de redes MLP

[Notebook correspondiente](notebooks/01_benchmark_mlp.ipynb).

La fase se ejecutó el **29/11/2026, hora de Lima**, con identificador UTC `MLP_20261130_025939_587466`. Se completaron 15 selecciones internas de épocas y 15 reajustes externos desde cero, sobre 117 043 filas de desarrollo y 14 predictores. No se cargaron el holdout local, el test de Kaggle ni los modelos de las submissions. El proceso completo de entrenamiento y persistencia duró **561.6 segundos** (9.4 minutos), usando PyTorch 2.11.0+cu128 y una RTX 3070.

### Observaciones: resultado global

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

### Observaciones: convergencia y generalización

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

### Observaciones: poblaciones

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

### Observaciones e hipótesis: complementariedad

Para MLP_S frente a XGBP_06, la correlación Pearson de probabilidades es **0.975197**, Spearman **0.951755** y la correlación de residuos `y − p` **0.969736**. La diferencia absoluta media entre probabilidades es **0.035092**, y el percentil 95 es **0.137630**. El desacuerdo de clase con umbral descriptivo 0.5 afecta al 2.24 % de las filas; ese umbral no fue elegido por costos de negocio.

La correlación de probabilidades entre cualquiera de las MLP y los tres boosters va aproximadamente de **0.9707 a 0.9758**. Hay diferencias, pero predomina el acuerdo global. Dentro de nuevos, MLP_S y XGBP_06 correlacionan 0.954790 en probabilidades y **0.986521 en residuos**: una correlación algo menor de las probabilidades no equivale a errores independientes.

MLP_S tiene menor pérdida individual que XGBP_06 en **44.60 %** de las observaciones, pero su pérdida media es mayor. En nuevos gana individualmente en 51.88 % y aun así empeora el log loss medio en 0.004436. La magnitud de los errores importa, no solo contar aciertos o casos favorables. Los 100 mayores desacuerdos de cada par red–booster quedan guardados con ID, fold y ambas probabilidades, como diagnóstico retrospectivo.

**Hipótesis abierta:** las discrepancias podrían contener señal útil para un ensemble pequeño. También podrían reflejar mayor ruido, errores de escala o subajuste. Ninguna explicación queda identificada por la correlación o los casos extremos. No se construyó ninguna mezcla y no se midió ninguna mejora de ensemble.

### Conclusiones respaldadas y siguiente decisión

1. **Aprendizaje competitivo parcial:** las tres redes aprenden relaciones que superan esta configuración de Random Forest en el resultado global. No superan los boosters ajustados ni muestran liderazgo en las poblaciones examinadas.
2. **Capacidad adicional sin ganancia observada:** MLP_M y MLP_L no mejoran el promedio de MLP_S bajo este preprocesamiento y presupuesto. Se conserva MLP_S como referencia neuronal de esta fase, sin declararla óptima ni seleccionarla para una nueva submission.
3. **Heterogeneidad confirmada como diagnóstico:** nuevos, medios y antiguos tienen prevalencias y capacidad de ordenamiento distintas. Esto respalda seguir informando métricas por población; **no demuestra que entrenar especialistas mejore al modelo global**.
4. **Ensembles:** merece la pena, si se autoriza una fase posterior, un experimento acotado que contraste boosters solos con boosters más MLP_S. Debe separar la selección de pesos de su evaluación, por ejemplo con una capa de validación apropiada. No conviene buscar muchas mezclas sobre estas OOF y presentar su máximo como ganancia independiente. Con la correlación alta y las pérdidas peores, el beneficio esperado es incierto; incluir las tres MLP aumenta complejidad sin respaldo actual.
5. **Especialización neuronal:** prioridad baja por ahora. Ningún segmento muestra ventaja sobre boosters. Una pequeña mejora de MLP_M en antiguos motiva una hipótesis sobre capacidad por población, pero no basta para justificar redes separadas ni mixture of experts.
6. **TabM:** permanece como alternativa de investigación si el objetivo incluye aprendizaje de Deep Learning tabular. Este benchmark de MLP convencionales no prueba ni descarta su utilidad. Para maximizar AUC con ROI acotado, se prioriza primero comprobar si la diversidad ya disponible aporta valor antes de abrir otra familia y su preparación experimental.

Estas recomendaciones no se ejecutaron dentro de esta fase.

### Limitaciones y evidencia

Se comparan configuraciones concretas, con escalado estándar y sin transformaciones de colas, nuevas variables, scheduler o búsqueda adicional. La anchura, profundidad, dropout y duración cambian conjuntamente. Se usa una sola inicialización por fold; no se separa la incertidumbre de muestra de la del optimizador. Los cinco folds se solapan en entrenamiento, y su desviación no es un intervalo de confianza ni justifica un test t ingenuo.

Los boosters ya se seleccionaron sobre la misma CV; las tres arquitecturas también se comparan sobre desarrollo reutilizado. La selección de épocas sí está aislada internamente, pero toda la investigación no constituye una evaluación anidada independiente. El primer EDA había visto etiquetas del train original completo. Esta fase no accedió al holdout ni elimina esa exposición histórica. Los tiempos de árboles son históricos y no permiten afirmar una aceleración controlada de GPU frente a CPU.

La verificación comprobó hashes, OOF alineadas, índices internos, tamaños y medias de los escaladores, métricas y certificados de recarga. Los 15 modelos externos recargados reprodujeron su fold con diferencia máxima **0.0**, bajo tolerancia absoluta 1e-7. No se repitió el entrenamiento completo para demostrar identidad entre ejecuciones.

Evidencia principal: [notebook ejecutado](notebooks/01_benchmark_mlp.ipynb), [método y trazabilidad](README.md), [comparación global](00_resultados/MLP_20261130_025939_587466/comparacion_general.csv), [métricas por población](00_resultados/MLP_20261130_025939_587466/metricas_por_segmento.csv) y [complementariedad](00_resultados/MLP_20261130_025939_587466/metricas_complementariedad.csv). Las comprobaciones se ejecutan en el notebook; los CSV por observación y pesos permanecen locales conforme a Git.

<a id="aporte-incremental"></a>

## 2. Aporte incremental de MLP_S

[Notebook correspondiente](notebooks/02_aporte_incremental_mlp_s.ipynb).

Se ejecutó la continuación el 29/11/2026 a las 22:22, hora de Lima, con identificador UTC `APORTE_MLPS_20261130_032221_820985`. Se evaluaron nueve mezclas de probabilidades con pesos fijos sobre las OOF ya existentes. No se entrenaron modelos ni pesos, no se consultaron holdout o test de Kaggle y no se modificaron artefactos del benchmark original. La ejecución de métricas, bootstrap, gráficos y persistencia duró aproximadamente 10 segundos, más la verificación.

### Pregunta y diseño

La pregunta fue si MLP_S podía aportar información útil a los boosters pese a su desempeño individual inferior y su alta correlación con ellos. Antes de calcular mezclas se fijó como comparación principal **90 % XGBP_06 + 10 % MLP_S** frente a XGBP_06. La sensibilidad se limitó a pesos de MLP_S de 5 %, 10 % y 20 % con XGBP_06, CAT_07 y LGB_06. No se seleccionó un peso óptimo ni se agregaron configuraciones tras ver resultados.

El [protocolo previo](README.md#protocolo-del-aporte-incremental) distingue comparación principal, sensibilidad e incertidumbre condicional. La selección de MLP_S y de los boosters ya había utilizado desarrollo; los resultados siguientes no son una evaluación independiente posterior a toda esa selección.

### Observaciones: comparación principal

| Métrica | XGBP_06 | 90 % XGBP_06 + 10 % MLP_S | Cambio mezcla − referencia |
|---|---:|---:|---:|
| AUC CV medio | 0.918723 | **0.918947** | **+0.000224** |
| Desviación entre folds | 0.002804 | 0.002801 | −0.000003 |
| AUC OOF agrupado | 0.918705 | **0.918930** | **+0.000225** |
| Log loss OOF | 0.260044 | **0.259891** | **−0.000154** |
| Brier OOF | 0.074719 | **0.074662** | **−0.000057** |

Los deltas se calcularon antes de redondear; pueden no coincidir con restas de cifras ya redondeadas.

El AUC mejora en los **cinco folds**, con deltas de +0.000287, +0.000206, +0.000193, +0.000221 y +0.000214. El log loss y Brier mejoran en cuatro folds y empeoran en el tercero. Por tanto, la mejora de ordenamiento es consistente entre particiones, pero no todas las métricas mejoran en todas ellas.

**Inferencia:** en estas OOF, MLP_S aporta correcciones útiles al combinarse con XGBP_06; su menor AUC individual no impedía ese aporte. Esta observación es más informativa sobre complementariedad que la correlación de probabilidades por sí sola. La ganancia absoluta es pequeña y no demuestra una mejora futura en Kaggle, nuevos clientes o reentrenamientos completos.

### Incertidumbre condicional

Se ejecutaron 1 000 réplicas bootstrap pareadas, con semilla 31042, estratificadas por fold externo y clase. Se conservó el tamaño de cada estrato y se usó el mismo remuestreo para ambas predicciones. El AUC rápido ponderado se contrastó con sklearn, incluidos los empates y los recuentos de remuestreo.

| Delta, mezcla − XGBP_06 | Estimación | Intervalo percentil 95 % condicional |
|---|---:|---:|
| AUC CV medio | +0.000224 | [+0.000149, +0.000309] |
| Log loss OOF | −0.000154 | [−0.000264, −0.000047] |
| Brier OOF | −0.000057 | [−0.000092, −0.000022] |

Los tres intervalos favorecen la mezcla **condicionados a estas puntuaciones fijas y al esquema de remuestreo**. No son intervalos de incertidumbre total del procedimiento de entrenamiento y selección. No incorporan nuevas inicializaciones, dependencia por entrenamientos solapados, reutilización histórica de CV o selección previa de modelos. Tampoco son probabilidades posteriores de que el ensemble sea superior. Se presupone independencia de filas; clientes relacionados o predictores duplicados pueden limitar esa aproximación.

### Observaciones: sensibilidad predefinida

| Booster | Peso MLP_S | AUC CV mezcla | Delta AUC frente a su booster | Log loss OOF | Brier OOF |
|---|---:|---:|---:|---:|---:|
| XGBP_06 | 5 % | 0.918859 | +0.000136 | 0.259922 | 0.074678 |
| XGBP_06 | 10 % | 0.918947 | +0.000224 | 0.259891 | 0.074662 |
| XGBP_06 | 20 % | 0.918990 | +0.000267 | 0.260066 | 0.074699 |
| CAT_07 | 5 % | 0.918720 | +0.000161 | 0.260538 | 0.074864 |
| CAT_07 | 10 % | 0.918816 | +0.000256 | 0.260495 | 0.074843 |
| CAT_07 | 20 % | 0.918861 | +0.000301 | 0.260645 | 0.074871 |
| LGB_06 | 5 % | 0.918554 | +0.000193 | 0.260612 | 0.074920 |
| LGB_06 | 10 % | 0.918681 | +0.000320 | 0.260513 | 0.074879 |
| LGB_06 | 20 % | 0.918796 | +0.000435 | 0.260568 | 0.074871 |

Las nueve mezclas aumentan el AUC CV frente a su booster en los cinco folds. Son comparaciones muy relacionadas: comparten filas, modelos y pesos próximos, por lo que no constituyen 45 pruebas independientes.

El 20 % de MLP_S obtiene el mayor AUC de cada una de las tres rejillas, pero **no domina en todas las métricas**. En XGBoost, el 20 % empeora ligeramente el log loss frente al booster solo (+0.000022), mientras que el 10 % lo mejora. El AUC depende del ordenamiento; las pérdidas dependen también de la magnitud de las probabilidades. Más AUC no garantiza mejor calidad probabilística en todos sus aspectos.

Las diferencias secundarias son descriptivas, sin ajuste por multiplicidad. No se adopta el 20 % como peso final por ser el máximo de esta tabla. La mezcla principal sigue siendo la que se fijó previamente y se mantiene separada de los hallazgos de sensibilidad.

### Observaciones: poblaciones de la comparación principal

Se mantienen nuevos ANTIG ≤3, medios >3–12 y antiguos >12, junto con EDAD=80, otras edades y sus seis intersecciones. Se usa un peso global común, no pesos por segmento.

| Población | n | Positivos | Negativos | AUC mezcla | Delta AUC | Delta log loss | Delta Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nuevos | 52 602 | 49 526 | 3 076 | 0.815991 | +0.000260 | −0.000034 | −0.000004 |
| Medios | 28 470 | 14 690 | 13 780 | 0.912848 | +0.000234 | +0.000023 | −0.000048 |
| Antiguos | 35 971 | 27 297 | 8 674 | 0.887181 | +0.000505 | −0.000470 | −0.000141 |
| EDAD=80 | 35 296 | 26 744 | 8 552 | 0.923951 | +0.000189 | −0.000100 | −0.000051 |
| Otras edades | 81 747 | 64 769 | 16 978 | 0.916244 | +0.000250 | −0.000177 | −0.000059 |

Todos los deltas comparan con XGBP_06 dentro del mismo grupo. La tabla persistida incluye prevalencia y todas las intersecciones. Hay ambas clases en todos los segmentos, por lo que sus AUC están definidos.

El AUC mejora en los cinco grupos principales y en las seis intersecciones. El mayor incremento entre los tres grupos de antigüedad aparece en antiguos; dentro de otras edades × antiguos el delta es +0.000606. Las pérdidas no mejoran uniformemente: medios tiene un pequeño aumento de log loss, y otras edades × nuevos presenta un aumento de Brier de aproximadamente 0.000009.

**Hipótesis:** la red puede corregir algunos órdenes relativos o suavizar errores del booster de forma distinta según población. El mayor aporte descriptivo en antiguos motiva revisar ese comportamiento, pero no demuestra que ajustar pesos por antigüedad o entrenar redes especializadas mejore. No se realizaron esas pruebas ni se estimaron intervalos por cada intersección.

### Conclusiones y decisión siguiente

1. **La complementariedad queda respaldada de forma exploratoria:** las mezclas fijas mejoran el AUC sobre sus boosters en estas OOF. La combinación principal mejora también las pérdidas globales y el AUC de los cinco folds.
2. **MLP_S merece conservarse como componente candidato de un ensemble**, aunque no reemplace a los boosters individualmente. La utilidad incremental de un modelo y su posición en un ranking individual son preguntas diferentes.
3. **No se recomienda ampliar automáticamente la búsqueda de pesos.** La ganancia pequeña y el desarrollo reutilizado aconsejan una validación posterior que aísle cualquier nueva selección de pesos y sus modelos base. Una simple selección dejando fuera un fold de la tabla OOF no garantiza ese aislamiento.
4. **La especialización por población sigue pendiente.** Los cambios por segmento son descriptivos y las pérdidas no mejoran de manera uniforme. No justifican todavía implementar gating, redes por grupo o mixture of experts.
5. **No hay evidencia nueva sobre TabM.** La señal positiva de estas mezclas permite investigar primero el uso de las predicciones ya disponibles, con costo menor que abrir otra familia. Cualquier experimento adicional requiere definir su alcance.

No se eligió un modelo de producción ni se realizó una submission. Los resultados completos están en [la carpeta de esta prueba](00_resultados/APORTE_MLPS_20261130_032221_820985/), y el [notebook 02](notebooks/02_aporte_incremental_mlp_s.ipynb) contiene las tablas y gráficos ejecutados. El [README](README.md) reúne fuentes, protocolo, pesos y trazabilidad. Las comprobaciones del notebook validan alineación, fórmulas, métricas e intervalos persistidos.

<a id="optimizacion-ponderaciones"></a>

## 3. Optimización de ponderaciones

[Notebook correspondiente](notebooks/03_optimizacion_ponderaciones_ensemble.ipynb).

La ejecución `PESOS_MLPS_20261130_144052_952531` comenzó el **30/11/2026 a las 09:40, hora de Lima**. Se evaluaron **41 ponderaciones distintas**: 21 puntos gruesos entre 0 y 1, con paso 0.05, y 20 puntos nuevos en el refinamiento con paso 0.01. Se utilizaron exclusivamente las OOF congeladas de 117 043 observaciones y los cinco folds históricos. No se reentrenaron modelos ni se consultaron holdout o test de Kaggle. La búsqueda, los diagnósticos, el bootstrap y la persistencia duraron aproximadamente **31.7 segundos**, más las comprobaciones del notebook.

### Observaciones: curva completa y regiones refinadas

La búsqueda gruesa identificó una región competitiva alrededor del 20 % de MLP_S. Las reglas predefinidas condujeron a refinar el intervalo **[0.05, 0.30]**. No aparecieron otras regiones competitivas separadas bajo esos criterios. Esto describe la rejilla observada; no demuestra unimodalidad de la función de AUC entre puntos no evaluados.

El máximo observado es **w = 0.17**, con **AUC CV medio 0.918994218**. El 18 % alcanza **0.918994190**: la diferencia es solo **0.000000029**, sin una relevancia práctica establecida. El refinamiento mejora al punto grueso 20 % en aproximadamente **0.000004058** de AUC. Es una meseta estrecha en valor de AUC, no una evidencia de que 17 % sea un óptimo poblacional identificable con precisión.

![Curva completa de AUC](00_resultados/PESOS_MLPS_20261130_144052_952531/graficos/01_auc_intervalo_completo.png)

### Diez mejores configuraciones observadas

Se ordenan por AUC CV medio, con log loss como desempate exacto. El peso es la proporción de MLP_S; el resto corresponde a XGBP_06. La desviación entre folds usa ddof=1. El baseline 90/10 obtiene 0.918947014.

| Peso MLP_S | AUC CV medio | DE | Delta AUC vs 90/10 | Log loss OOF | Brier OOF | Folds mejora |
|---|---:|---:|---:|---:|---:|---:|
| 17 % | 0.918994218 | 0.002799 | +0.000047204 | 0.259982 | 0.074678 | 5/5 |
| 18 % | 0.918994190 | 0.002798 | +0.000047175 | 0.260007 | 0.074684 | 5/5 |
| 19 % | 0.918993305 | 0.002798 | +0.000046291 | 0.260035 | 0.074691 | 5/5 |
| 16 % | 0.918993129 | 0.002798 | +0.000046115 | 0.259959 | 0.074673 | 5/5 |
| 20 % | 0.918990161 | 0.002797 | +0.000043147 | 0.260066 | 0.074699 | 5/5 |
| **15 %** | **0.918987914** | **0.002796** | **+0.000040900** | **0.259940** | **0.074669** | **5/5** |
| 21 % | 0.918985851 | 0.002795 | +0.000038836 | 0.260100 | 0.074708 | 5/5 |
| 14 % | 0.918983469 | 0.002796 | +0.000036455 | 0.259924 | 0.074665 | 5/5 |
| 22 % | 0.918979475 | 0.002795 | +0.000032461 | 0.260137 | 0.074717 | 4/5 |
| 13 % | 0.918976967 | 0.002796 | +0.000029953 | 0.259911 | 0.074663 | 5/5 |

Las cifras con nueve decimales permiten auditar el ranking; no atribuyen a esa precisión una certeza estadística equivalente. Las tablas persistidas contienen todos los puntos, sus AUC por fold y AUC agrupados.

### Estabilidad del máximo y candidata recomendada

Los mejores pesos retrospectivos de los folds 1–5 son **22 %, 15 %, 16 %, 17 % y 19 %**, respectivamente. No hay un máximo idéntico en las cinco particiones. Esos óptimos se calculan sobre las mismas rejillas y no son pesos que se apliquen por fold.

La región que cumple simultáneamente las reglas predefinidas es **15–21 % de MLP_S**, a paso 0.01:

- AUC medio a no más de 0.00001 del máximo observado.
- Regret máximo por fold no superior a 0.00005. El regret es la diferencia respecto del mejor AUC observado en ese fold; no es un intervalo de confianza.

Dentro de esa región, la regla de menor log loss recomienda **85 % XGBP_06 + 15 % MLP_S**. No fue necesario utilizar la alternativa prevista para una intersección vacía. La candidata sacrifica **0.000006305** de AUC medio frente al máximo del 17 %, mantiene mejora frente a 90/10 en los cinco folds y reduce las pérdidas respecto del 17 %.

Su regret máximo por fold es aproximadamente **0.00003221**, frente a **0.00001351** del máximo puntual. Por tanto, la candidata no minimiza el peor regret dentro de la región: cumple el margen de estabilidad fijado y luego prioriza menor log loss. No se atribuye una estabilidad absoluta superior al 17 % en todos los criterios.

**Inferencia:** es más defendible hablar de una región competitiva que identificar 17 % como un peso exacto generalizable. El 15 % es una candidata de compromiso según reglas explícitas, no una estimación independiente de rendimiento ni el máximo puntual.

### Discriminación frente a calidad probabilística

| Configuración | AUC CV medio | AUC OOF agrupado | Log loss OOF | Brier OOF |
|---|---:|---:|---:|---:|
| XGBP_06 individual | 0.918722741 | 0.918704870 | 0.260044395 | 0.074718566 |
| Baseline 90/10 | 0.918947014 | 0.918929718 | **0.259890511** | **0.074661824** |
| **Candidata 85/15** | **0.918987914** | **0.918972028** | 0.259940244 | 0.074668579 |
| Máximo observado 83/17 | 0.918994218 | 0.918977824 | 0.259981702 | 0.074677837 |
| Referencia 80/20 | 0.918990161 | 0.918972453 | 0.260066160 | 0.074698750 |
| MLP_S individual | 0.913315117 | 0.913116868 | 0.273063521 | 0.078366149 |

La candidata mejora el AUC CV frente a XGBP_06 individual por **0.000265172** y frente a 90/10 por **0.000040900**. Sin embargo, frente a 90/10 empeora log loss en **0.000049733** y Brier en **0.000006754**. Frente al booster individual, sí mejora las tres métricas.

El mínimo log loss de la rejilla ocurre con **9 % de MLP_S** (0.259890141) y el mínimo Brier con **11 %** (0.074661302). Estas dos referencias son cercanas al baseline 90/10 y no coinciden con el máximo de AUC. El objetivo principal favorece más participación neuronal que las pérdidas probabilísticas. No existe un peso que domine todos los criterios examinados.

La desventaja probabilística no se interpreta exclusivamente como descalibración: log loss y Brier combinan aspectos de calibración y resolución. No se aplicó calibración adicional.

### Poblaciones y descomposición del AUC

Se conservan los segmentos originales, sin cambiar pesos por grupo. La candidata 85/15 obtiene:

| Población | AUC OOF | Delta AUC vs 90/10 | Delta log loss | Delta Brier |
|---|---:|---:|---:|---:|
| Nuevos | 0.816018 | +0.000026 | +0.000020 | +0.000007 |
| Medios | 0.912873 | +0.000025 | +0.000231 | +0.000039 |
| Antiguos | 0.887322 | +0.000141 | −0.000051 | −0.000019 |
| EDAD=80 | 0.923974 | +0.000024 | +0.000069 | +0.000006 |
| Otras edades | 0.916297 | +0.000053 | +0.000041 | +0.000007 |

Los tamaños, positivos, negativos y prevalencias se incluyen en el notebook y en `metricas_por_segmento.csv`, junto con las seis intersecciones. Todos los segmentos examinados contienen ambas clases.

El AUC mejora en los cinco grupos principales, con mayor incremento en antiguos. La mejora no es uniforme en las intersecciones: cae en **EDAD=80 × nuevos** (−0.000068), **EDAD=80 × antiguos** (−0.000012) y **otras edades × medios** (−0.000018). Otras edades × antiguos mejora en +0.000196. La mayor pérdida probabilística aparece en medios; no hay justificación para afirmar mejora por cliente o por población en todos los sentidos.

Por antigüedad, **74.68 % de los pares positivo–negativo** pertenecen a grupos distintos. Entre 90/10 y 85/15, el AUC condicionado a pares del mismo grupo aumenta aproximadamente de **0.877630 a 0.877702**, y entre grupos de **0.932932 a 0.932964**. Las contribuciones ponderadas aumentan alrededor de **0.000018** dentro y **0.000024** entre grupos; suman el cambio de AUC agrupado de **0.00004231**. No es una media simple de AUC de segmentos ni un efecto causal de antigüedad.

**Hipótesis pendiente:** parte del aporte adicional podría proceder de corregir ordenamientos entre antiguos o entre grupos de comportamiento. El diagnóstico no identifica el mecanismo y no demuestra que redes especializadas, pesos por segmento o gating aporten mejora.

### Bootstrap pareado: alcance y limitaciones

Se reutilizaron 1 000 réplicas, semilla 31042, con remuestreo pareado por fold y clase. Se calcularon intervalos percentiles para ambos candidatos frente a 90/10:

| Candidato | Delta | Estimación | Intervalo 95 % condicional |
|---|---|---:|---:|
| 85/15 | AUC CV medio | +0.00004090 | [+0.000005, +0.000081] |
| 85/15 | Log loss OOF | +0.00004973 | [−0.000002, +0.000099] |
| 85/15 | Brier OOF | +0.00000675 | [−0.000011, +0.000024] |
| 83/17 | AUC CV medio | +0.00004720 | [−0.000002, +0.000104] |
| 83/17 | Log loss OOF | +0.00009119 | [+0.000019, +0.000160] |
| 83/17 | Brier OOF | +0.00001601 | [−0.000008, +0.000040] |

La candidata del 15 % tiene menor delta puntual de AUC pero también menor variación del delta en este remuestreo que el 17 %. Que un intervalo incluya cero y otro no **no constituye una comparación estadística entre ambos candidatos**. La recomendación no se eligió a partir de esos intervalos: procede de la regla predefinida de región y pérdidas.

Los intervalos son **condicionales a estas OOF congeladas**. No corrigen el sesgo de seleccionar pesos y modelos con las mismas etiquetas, ni reflejan nuevas inicializaciones o entrenamiento de los modelos base. Los folds tienen entrenamientos solapados y las filas se tratan como independientes. No son intervalos de generalización de todo el procedimiento, ni pruebas ajustadas por todas las comparaciones realizadas. La evidencia sobre el pequeño incremento frente a 90/10 debe leerse con esas limitaciones, incluso donde el intervalo condicional no cruza cero.

### Recomendación y validación posterior

Se recomienda **85 % XGBP_06 + 15 % MLP_S como candidata para el siguiente baseline experimental**, priorizando AUC y evitando perseguir la diferencia prácticamente indistinguible entre 17 % y 18 %. La región 15–21 % es competitiva bajo los umbrales descriptivos usados. El baseline 90/10 se conserva como referencia probabilística fuerte: sus pérdidas son menores que las de la candidata.

Conviene **detener aquí el afinamiento de pesos**: pasos menores que 0.01 no tienen respaldo por la magnitud de las diferencias observadas. El mayor retorno siguiente consiste en comprobar la estabilidad del procedimiento, no en maximizar más decimales sobre estas OOF.

Una validación posterior puede congelar 85/15 y contrastarlo con 90/10 en observaciones genuinamente no utilizadas, si están disponibles. Si se evalúa una selección de pesos, un diseño anidado debe aislar tanto los ajustes base como la selección dentro de cada entrenamiento externo; seleccionar sobre cuatro columnas/particiones de las actuales OOF no garantiza ese aislamiento. El test local ya tuvo exposición histórica y no se debe presentar como una nueva reserva independiente. Ninguna de estas validaciones se ejecutó aquí.

El resultado demuestra una **meseta prometedora en desarrollo reutilizado**, no superioridad futura ni una expectativa garantizada de mejorar el puntaje de Kaggle. No se realizó una submission, commit o push.

Evidencia: [notebook 03](notebooks/03_optimizacion_ponderaciones_ensemble.ipynb), [resultados completos](00_resultados/PESOS_MLPS_20261130_144052_952531/), [configuración](00_resultados/PESOS_MLPS_20261130_144052_952531/configuracion.json), [manifiesto utilizado por el notebook](00_resultados/PESOS_MLPS_20261130_144052_952531/manifiesto.json), [deltas emparejados](00_resultados/PESOS_MLPS_20261130_144052_952531/diferencias_pareadas_vs_90_10.csv) y [descomposición del AUC](00_resultados/PESOS_MLPS_20261130_144052_952531/metricas_descomposicion_auc.csv).

<a id="blending-comparativo"></a>

## 4. Blending comparativo entre boosters

[Notebook correspondiente](notebooks/04_blending_comparativo_boosters.ipynb).

La ejecución `COMP_BLEND_20261130_150415_289461` comenzó el **30/11/2026 a las 10:04, hora de Lima**. Se compararon nueve mezclas fijas, cuatro modelos individuales y la referencia XGBoost 83/17, sobre las mismas 117 043 filas OOF y cinco folds históricos. Se reutilizaron **siete mezclas y las cinco referencias** tras comprobar procedencia, fórmulas y métricas; solo CatBoost 85/15 y LightGBM 85/15 requerían combinaciones lineales nuevas. No se reentrenaron modelos ni se exploraron otros pesos. La comparación y persistencia duraron **23.4 segundos**, más las comprobaciones del notebook.

### 1. ¿Qué booster recibe el mayor aporte de MLP_S?

**LightGBM LGB_06 presenta la mayor ganancia incremental** en los tres pesos examinados. La comparación justa con el mismo peso neuronal del 15 % muestra:

| Booster | AUC individual | AUC con 15 % MLP_S | Aporte de AUC CV | Folds mejora |
|---|---:|---:|---:|---:|
| LGB_06 | 0.918361444 | 0.918761197 | **+0.000399754** | 5/5 |
| CAT_07 | 0.918559486 | 0.918861727 | +0.000302241 | 5/5 |
| XGBP_06 | 0.918722741 | **0.918987914** | +0.000265172 | 5/5 |

El mayor incremento entre las nueve mezclas corresponde a **LightGBM 80/20: +0.000435036** respecto de LGB_06. Sin embargo, su AUC absoluto sigue por debajo del baseline XGBoost 85/15. Mayor ganancia marginal no equivale a mejor ensemble final.

Se compararon también las diferencias entre ganancias al 15 %, con bootstrap pareado por fold y clase, 1 000 réplicas, semilla 31042 y los mismos remuestreos entre familias:

| Diferencia entre aportes | Estimación | Intervalo percentil 95 % condicional | Folds con diferencia positiva |
|---|---:|---:|---:|
| LightGBM − XGBoost | +0.000134581 | [+0.000086, +0.000194] | 5/5 |
| CatBoost − XGBoost | +0.000037069 | [−0.000034, +0.000104] | 3/5 |
| LightGBM − CatBoost | +0.000097512 | [+0.000021, +0.000183] | 4/5 |

**Inferencia limitada:** hay evidencia condicional de mayor aporte de MLP_S a LGB_06 en estas OOF. La diferencia CatBoost–XGBoost no queda claramente separada de cero en ese remuestreo. Los intervalos no corrigen selección previa o multiplicidad y no incluyen incertidumbre de entrenamiento. Por ello no se afirma una dependencia estadísticamente demostrada para nuevas muestras o para todas las configuraciones de estas familias.

**Hipótesis:** las diferencias podrían relacionarse con errores y ordenamientos distintos, regularización o capacidad de las configuraciones individuales. Este análisis no identifica un mecanismo causal ni demuestra que LightGBM siempre sea más complementario con redes neuronales.

### 2. ¿Alguna combinación supera al baseline 85/15?

| Booster | Peso MLP_S | AUC CV medio | Delta vs booster | Delta vs baseline | Folds mejora baseline | Log loss OOF | Brier OOF |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBP_06 | 10 % | 0.918947014 | +0.000224273 | −0.000040900 | 0/5 | 0.259891 | 0.074662 |
| **XGBP_06** | **15 %** | **0.918987914** | **+0.000265172** | **0** | — | **0.259940** | **0.074669** |
| XGBP_06 | 20 % | **0.918990161** | +0.000267419 | **+0.000002247** | **2/5** | 0.260066 | 0.074699 |
| CAT_07 | 10 % | 0.918815935 | +0.000256449 | −0.000171979 | 0/5 | 0.260495 | 0.074843 |
| CAT_07 | 15 % | 0.918861727 | +0.000302241 | −0.000126187 | 0/5 | 0.260532 | 0.074846 |
| CAT_07 | 20 % | 0.918860969 | +0.000301484 | −0.000126945 | 0/5 | 0.260645 | 0.074871 |
| LGB_06 | 10 % | 0.918681210 | +0.000319767 | −0.000306704 | 1/5 | 0.260513 | 0.074879 |
| LGB_06 | 15 % | 0.918761197 | +0.000399754 | −0.000226717 | 1/5 | 0.260500 | 0.074863 |
| LGB_06 | 20 % | 0.918796479 | +0.000435036 | −0.000191434 | 1/5 | 0.260568 | 0.074871 |

**Ninguna mezcla de CatBoost o LightGBM supera al baseline en AUC CV medio.** XGBoost 80/20 es el mayor AUC absoluto de las nueve mezclas, pero su ventaja es solo 0.000002247, menor que la tolerancia descriptiva predefinida de 0.00001, y empeora log loss y Brier frente a 85/15.

La referencia **XGBoost 83/17** obtiene 0.918994218, delta +0.000006305 frente al baseline, con mejora en cuatro folds. Su log loss es 0.259981702 y Brier 0.074677837, ambos mayores que en 85/15. Es el mayor AUC entre todas las referencias incluidas, pero ya era conocido y no constituye una nueva configuración candidata de esta extensión.

Los cuatro modelos individuales se mantienen en las tablas y el notebook: XGBP_06 0.918722741, CAT_07 0.918559486, LGB_06 0.918361444 y MLP_S 0.913315117 de AUC CV medio. Las desviaciones, AUC agrupados y métricas por fold de las catorce configuraciones se conservan completos en `comparacion_general.csv` y `metricas_por_fold.csv`.

### 3. ¿Las mejoras son consistentes entre folds?

Las **nueve mezclas superan a su booster individual en los cinco folds**. Esto respalda el aporte neuronal en estas predicciones, pero las comparaciones comparten datos y modelos; no son 45 pruebas independientes.

Frente al baseline común, la conclusión es distinta:

- XGBoost 80/20 gana en dos folds y pierde en tres.
- Las tres mezclas de CatBoost pierden en los cinco folds.
- Las tres de LightGBM ganan solo en el fold 1 y pierden en los otros cuatro.
- Como todas las mezclas mejoran a su propio booster en los cinco folds, su cantidad de victorias frente a **ambas referencias simultáneamente** coincide con las victorias frente al baseline.

La mayor ganancia neuronal de LightGBM no elimina la desventaja de su nivel de partida. Su ganancia al 15 % supera la de XGBoost en los cinco folds, pero su AUC absoluto supera al baseline común en uno solo.

### 4. ¿Existen diferencias relevantes por población?

Las definiciones originales permanecen fijas: nuevos ≤3 meses, medios >3–12, antiguos >12, EDAD=80 y otras edades, además de sus seis intersecciones. Todos los segmentos examinados tienen ambas clases; los tamaños, positivos, negativos y prevalencias se incluyen en los artefactos y en el notebook.

Las mejores mezclas por AUC de cada booster muestran el siguiente cambio de AUC OOF respecto de XGBoost 85/15:

| Población | XGBoost 80/20 | CatBoost 85/15 | LightGBM 80/20 |
|---|---:|---:|---:|
| Nuevos | −0.000049 | **+0.000220** | −0.000451 |
| Medios | −0.000028 | −0.000268 | −0.000352 |
| Antiguos | **+0.000069** | +0.000020 | −0.000215 |
| EDAD=80 | −0.000016 | −0.000393 | −0.000056 |
| Otras edades | +0.000012 | −0.000004 | −0.000268 |

CatBoost 85/15 mejora especialmente en **otras edades × nuevos** (+0.000983) y **otras edades × antiguos** (+0.000399), pero pierde en **EDAD=80 × nuevos** (−0.001168) y **EDAD=80 × antiguos** (−0.000840). No hay una ventaja uniforme por población. Su mejora de AUC en nuevos tampoco implica mejores probabilidades: allí aumenta log loss en aproximadamente 0.000284 y Brier en 0.000126 respecto del baseline.

LightGBM 80/20 recibe una ganancia de AUC sobre su booster de aproximadamente **0.001177 en antiguos**, pero aun así queda por debajo del baseline en todos los cinco grupos principales y las seis intersecciones. XGBoost 80/20 mejora principalmente en antiguos, a costa de menores AUC en nuevos y medios y mayores pérdidas en los cinco grupos principales.

**Observación:** el aporte y el ordenamiento absoluto varían por población. **Hipótesis pendiente:** una representación o mecanismo de corrección podría explotar esas diferencias. No se probaron especialistas, pesos por segmento, calibración o aprendizaje residual; estos resultados no demuestran que esos procedimientos vayan a mejorar.

### 5. ¿Conservar o sustituir el baseline?

**Se conserva XGBoost 85/15.** Entre las nueve mezclas, solo 85/15 y 80/20 quedan a no más de 0.00001 del mayor AUC. La regla fijada antes de la comparación elige el menor log loss y luego Brier dentro de esa banda; ambos favorecen 85/15. El 83/17 previo tampoco aporta una diferencia práctica establecida que compense sus pérdidas mayores.

La elección no descarta que LightGBM sea más complementario: distingue la ganancia marginal del resultado final. Tampoco convierte 85/15 en un modelo validado independientemente o en una decisión de producción.

Esta extensión **cierra la exploración acotada de blending** sin ampliar pesos o incorporar otros modelos. Si se continúa con aprendizaje residual neuronal, corresponde definir otra pregunta y un protocolo que aísle objetivos residuales, entrenamiento base y evaluación externa. No se inició esa fase. El holdout local ya tuvo exposición histórica y no debe tratarse como una reserva final intacta.

### Alcance y evidencia

La evaluación reutiliza desarrollo, modelos y pesos previamente examinados. El bootstrap remuestrea filas con probabilidades fijas, supone independencia de observaciones y no representa toda la variabilidad de entrenamiento. No hay validación temporal ni nueva evaluación independiente; no se atribuyen efectos causales al algoritmo o a los segmentos. Se priorizó AUC con una tolerancia descriptiva para pequeñas diferencias, seguida por pérdidas, sin buscar más configuraciones.

Los resultados reales están en [COMP_BLEND_20261130_150415_289461](00_resultados/COMP_BLEND_20261130_150415_289461/). El [notebook 04](notebooks/04_blending_comparativo_boosters.ipynb) contiene las tablas y gráficos ejecutados; [configuración](00_resultados/COMP_BLEND_20261130_150415_289461/configuracion.json), [manifiesto](00_resultados/COMP_BLEND_20261130_150415_289461/manifiesto.json), [procedencia de cada configuración](00_resultados/COMP_BLEND_20261130_150415_289461/metricas_procedencia.csv) y [contrastes de aporte](00_resultados/COMP_BLEND_20261130_150415_289461/metricas_contrastes_aporte.csv) permiten comprobar su correspondencia. Se preservaron modelos y resultados anteriores. No se realizaron submissions, commit ni push.
