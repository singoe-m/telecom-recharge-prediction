# Conclusiones — aporte incremental de MLP_S

Se ejecutó la continuación el 29/11/2026 a las 22:22, hora de Lima, con identificador UTC `APORTE_MLPS_20261130_032221_820985`. Se evaluaron nueve mezclas de probabilidades con pesos fijos sobre las OOF ya existentes. No se entrenaron modelos ni pesos, no se consultaron holdout o test de Kaggle y no se modificaron artefactos del benchmark original. La ejecución de métricas, bootstrap, gráficos y persistencia duró aproximadamente 10 segundos, más la verificación.

## Pregunta y diseño

La pregunta fue si MLP_S podía aportar información útil a los boosters pese a su desempeño individual inferior y su alta correlación con ellos. Antes de calcular mezclas se fijó como comparación principal **90 % XGBP_06 + 10 % MLP_S** frente a XGBP_06. La sensibilidad se limitó a pesos de MLP_S de 5 %, 10 % y 20 % con XGBP_06, CAT_07 y LGB_06. No se seleccionó un peso óptimo ni se agregaron configuraciones tras ver resultados.

El [protocolo previo](README.md#protocolo-del-aporte-incremental) distingue comparación principal, sensibilidad e incertidumbre condicional. La selección de MLP_S y de los boosters ya había utilizado desarrollo; los resultados siguientes no son una evaluación independiente posterior a toda esa selección.

## Observaciones: comparación principal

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

## Incertidumbre condicional

Se ejecutaron 1 000 réplicas bootstrap pareadas, con semilla 31042, estratificadas por fold externo y clase. Se conservó el tamaño de cada estrato y se usó el mismo remuestreo para ambas predicciones. El AUC rápido ponderado se contrastó con sklearn, incluidos los empates y los recuentos de remuestreo.

| Delta, mezcla − XGBP_06 | Estimación | Intervalo percentil 95 % condicional |
|---|---:|---:|
| AUC CV medio | +0.000224 | [+0.000149, +0.000309] |
| Log loss OOF | −0.000154 | [−0.000264, −0.000047] |
| Brier OOF | −0.000057 | [−0.000092, −0.000022] |

Los tres intervalos favorecen la mezcla **condicionados a estas puntuaciones fijas y al esquema de remuestreo**. No son intervalos de incertidumbre total del procedimiento de entrenamiento y selección. No incorporan nuevas inicializaciones, dependencia por entrenamientos solapados, reutilización histórica de CV o selección previa de modelos. Tampoco son probabilidades posteriores de que el ensemble sea superior. Se presupone independencia de filas; clientes relacionados o predictores duplicados pueden limitar esa aproximación.

## Observaciones: sensibilidad predefinida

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

## Observaciones: poblaciones de la comparación principal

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

## Conclusiones y decisión siguiente

1. **La complementariedad queda respaldada de forma exploratoria:** las mezclas fijas mejoran el AUC sobre sus boosters en estas OOF. La combinación principal mejora también las pérdidas globales y el AUC de los cinco folds.
2. **MLP_S merece conservarse como componente candidato de un ensemble**, aunque no reemplace a los boosters individualmente. La utilidad incremental de un modelo y su posición en un ranking individual son preguntas diferentes.
3. **No se recomienda ampliar automáticamente la búsqueda de pesos.** La ganancia pequeña y el desarrollo reutilizado aconsejan una validación posterior que aísle cualquier nueva selección de pesos y sus modelos base. Una simple selección dejando fuera un fold de la tabla OOF no garantiza ese aislamiento.
4. **La especialización por población sigue pendiente.** Los cambios por segmento son descriptivos y las pérdidas no mejoran de manera uniforme. No justifican todavía implementar gating, redes por grupo o mixture of experts.
5. **No hay evidencia nueva sobre TabM.** La señal positiva de estas mezclas permite investigar primero el uso de las predicciones ya disponibles, con costo menor que abrir otra familia. Cualquier experimento adicional requiere definir su alcance.

No se eligió un modelo de producción ni se realizó una submission. Los resultados completos están en [la carpeta de esta prueba](00_resultados/APORTE_MLPS_20261130_032221_820985/), y el [notebook 02](notebooks/02_aporte_incremental_mlp_s.ipynb) contiene las tablas y gráficos ejecutados. El [README](README.md) reúne fuentes, protocolo, pesos y trazabilidad. Las comprobaciones del notebook validan alineación, fórmulas, métricas e intervalos persistidos.
