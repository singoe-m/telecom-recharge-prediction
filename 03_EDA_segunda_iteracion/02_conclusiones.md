# Conclusiones de la segunda iteración del EDA

La segunda iteración identificó patrones que permiten avanzar al modelado: un segmento relevante de clientes de baja antigüedad con comportamiento particular, una concentración de llamadas anteriores ligada a ese segmento, una acumulación anómala en edad 80 y asociaciones entre actividad, canal y recarga que dependen de la antigüedad.

Las intuiciones de negocio y de procesamiento de datos se conservan como hipótesis para experimentar. El siguiente paso es construir un baseline y contrastar esas hipótesis mediante validación, sin prolongar la exploración hasta explicar el origen de cada patrón.

## 1. Datos y método

El análisis se realizó sobre las **117 043 filas del nuevo entrenamiento**, con una tasa de recarga de aproximadamente **78.19 %**. No se cargaron el test local reservado, el test de Kaggle ni el train original completo.

Se utilizaron cruces por segmento, frecuencias, tasas de recarga e intervalos de Wilson del 95 %. Estos intervalos describen incertidumbre bajo el supuesto de observaciones independientes; no representan efectos causales. Las comparaciones por clase emplearon histogramas con bordes comunes y un rango visual explícito.

Fuente: resultados y observaciones guardados en [01_eda_segunda_iteracion.ipynb](01_eda_segunda_iteracion.ipynb). Antecedente: [conclusiones de la primera iteración](../01_EDA_primera_iteracion/02_conclusiones.md).

## 2. Baja antigüedad y actividad

El segmento de **2–3 meses** reúne **52 602 clientes**, aproximadamente el **44.94 %** del entrenamiento, y presenta **94.15 % de recarga**. Su peso dentro de la muestra y su perfil diferente respaldan la relevancia de estudiar clientes recientes como segmento particular.

| Variable | Ceros en clientes de 2–3 meses | Ceros en el resto |
|---|---:|---:|
| Recarga anterior | 97.18 % | 34.06 % |
| Megas anteriores | 94.14 % | 15.09 % |
| Llamadas anteriores | 0.44 % | 9.72 % |
| Llamadas actuales | 1.09 % | 13.24 % |
| Megas actuales | 2.94 % | 17.90 % |

**H-1 recibe respaldo parcial:** los clientes recientes concentran ceros de monto recargado y megas anteriores, pero no una ausencia general de actividad previa. También presentan menos ceros de actividad actual.

La baja actividad actual se asocia con menor recarga en ambos segmentos, con magnitudes diferentes. Para llamadas actuales mínimas, las tasas son 86.64 % frente a 94.51 % entre clientes recientes y 7.64 % frente a 74.89 % en el resto.

La relación de megas anteriores con recarga cambia de dirección: entre clientes recientes, quienes tienen consumo anterior cero presentan 96.28 % de recarga frente a 59.95 % para positivos; en el resto, las tasas son 10.71 % y 74.83 %. Esto motiva interacciones entre antigüedad y actividad.

El grupo de clientes recientes con llamadas anteriores cero tiene 234 registros, con 47.01 % de recarga e IC 95 % de 40.71 %–53.40 %. Sus estimaciones son menos precisas que las de los segmentos grandes.

**Hipótesis de negocio:** el perfil podría reflejar altas recientes, condiciones comerciales de incorporación o una selección particular de la cartera.

**H-2 — Modelado segmentado:** modelos separados para baja antigüedad y resto podrían representar mejor sus comportamientos. Se contrastarán con un modelo global y con un modelo global que incorpore interacciones, usando las mismas particiones de validación.

## 3. Concentración en llamadas anteriores

El valor mostrado como **28 938.672875 segundos** aparece en **49 225 registros**, el **42.06 %** del entrenamiento. Es aproximadamente 7.58 veces más frecuente que el cero, presente en 6 498 registros. El indicador de cercanía utiliza una tolerancia absoluta de 0.000001 segundos.

Los 49 225 casos cercanos al valor de referencia pertenecen al segmento de 2–3 meses y representan aproximadamente el **93.58 %** de ese segmento. Presentan **96.56 % de recarga**, frente a **59.05 %** entre los 3 377 clientes recientes que quedan fuera de esa concentración.

La repetición de un decimal tan específico en una proporción tan grande es anómala en frecuencia y aporta una señal asociada al objetivo, incluso dentro del segmento de baja antigüedad.

**Hipótesis de origen:** imputación, valor por defecto o procesamiento previo aplicado a clientes recientes. El mecanismo concreto y su disponibilidad temporal permanecen abiertos.

**Experimentos propuestos:** comparar la variable original, un indicador del valor concentrado, interacciones con antigüedad y una variante sin la columna.

## 4. Concentración anómala en edad 80

`EDAD=80` reúne **35 296 clientes**, el **30.16 %** del entrenamiento. Las edades 75–79 suman 885 y no hay registros mayores de 80. El salto abrupto y la ausencia de edades superiores hacen que este valor destaque como una anomalía de distribución.

La intuición demográfica sugiere que esa acumulación sería poco plausible si cada valor correspondiera a una edad real en una muestra de población urbana general. La cartera analizada puede tener una composición particular; no se realizó una comparación censal.

**Hipótesis de origen:** edad topada en 80, código de edad desconocida, imputación o transformación previa. Son explicaciones candidatas, no mecanismos identificados.

| Medida | Edad 80 | Edades 75–79 |
|---|---:|---:|
| Tasa de recarga | 75.77 % | 83.50 % |
| IC 95 % de la tasa | 75.32 %–76.21 % | 80.91 %–85.80 % |
| Mediana de megas actuales | 12 501.35 | 1 850.13 |
| Mediana de megas anteriores | 0 | 276.12 |
| Mediana de antigüedad | 4 meses | 10 meses |

El intervalo más estrecho de edad 80 responde principalmente a su mayor tamaño de grupo. Las medidas de consumo son **medianas**: una mediana cero describe una concentración de ceros, no consumo nulo de todos los integrantes.

**Hipótesis comercial y de composición:** campañas de adopción de datos, mayor presencia de clientes recientes o un proceso de codificación compartido podrían explicar el perfil. Una campaña dirigida a adultos mayores es una posibilidad si 80 representa una edad real; si funciona como código, el grupo podría representar otra población.

**Experimentos propuestos:** indicador de edad 80, interacciones con antigüedad y actividad, y tratamiento segmentado como alternativa al uso exclusivamente numérico de edad.

## 5. Canal y antigüedad

La diferencia global de recarga entre Agentes y Otros es aproximadamente **13.04 puntos porcentuales**. Al utilizar una distribución común de antigüedad, se reduce a **2.99 puntos**, con tasas estandarizadas de 79.89 % y 76.90 % y cobertura del 100 % de los estratos.

Las diferencias Agentes menos Otros se concentran en los primeros meses: +3.40 puntos en 2–3 meses, +11.59 en mayores de 3 y hasta 5, y +3.90 en mayores de 5 y hasta 8. En los demás segmentos oscilan entre -0.17 y +0.71 puntos.

**Hipótesis comercial:** condiciones de adquisición, acompañamiento o campañas del canal podrían tener una relación particular con la recarga durante los primeros meses. Las asociaciones observadas motivan esta explicación sin identificar causalidad.

**Experimento propuesto:** interacción canal–antigüedad, tanto en un modelo global como en la alternativa segmentada.

## 6. Líneas, ceros y actividad positiva

Las tasas por cantidad de líneas muestran poca separación marginal: 78.06 %–78.40 % en prepago y 78.04 %–78.41 % en postpago. Su contribución individual se plantea como baja, conservando la posibilidad de aporte conjunto.

| Variable | Recarga con cero | Recarga con valor positivo |
|---|---:|---:|
| Recarga anterior | 85.19 % | 66.56 % |
| Llamadas actuales | 9.03 % | 84.02 % |
| Llamadas anteriores | 7.96 % | 82.32 % |
| Megas actuales | 16.39 % | 85.96 % |
| Megas anteriores | 82.23 % | 74.04 % |

La falta de llamadas y datos actuales se asocia con menor recarga futura. Como intuición de negocio, podría reflejar menor necesidad o intención de recarga. La dirección inversa en recarga anterior y megas anteriores requiere considerar la composición por antigüedad.

Entre valores positivos, megas actuales muestran una tendencia creciente de recarga y llamadas actuales una tendencia general creciente. Llamadas anteriores presentan un pico en el intervalo que contiene el valor concentrado. Megas anteriores no muestran una tendencia creciente clara.

**Hipótesis pendientes:** actividad irregular entre períodos, relación entre edad 80 y ceros de consumo anterior, campañas de datos y procesamiento compartido de las variables `ANTERIOR`.

**Experimentos propuestos:** combinaciones cero/positivo entre períodos, interacciones y comparación de modelos con y sin variables anteriores. Estas variantes permiten trasladar las intuiciones a pruebas predictivas.

## 7. Extremos

Se observaron colas largas con máximos muy superiores al percentil 99. En cada variable de tráfico hay 1 171 registros por encima de ese percentil, aproximadamente **1.0005 %**. En recarga anterior hay 882 (0.7536 %) y en antigüedad 1 164 (0.9945 %). Los conteos son por columna y pueden compartir clientes.

No se identificó un impedimento para iniciar el baseline conservando los registros. La sensibilidad a extremos dependerá del modelo; el escalado y las transformaciones se podrán evaluar dentro de validación cruzada.

## 8. Cierre y siguiente fase

**La segunda iteración del EDA queda cerrada y corresponde pasar al baseline.** Los patrones relevantes están documentados y las explicaciones abiertas se conservan como hipótesis de experimentación.

La siguiente fase utilizará validación cruzada dentro del nuevo train para comparar modelos, preparación de datos y las variantes propuestas. El `test.csv` local seguirá reservado para la evaluación de la solución elegida; `val.csv` seguirá siendo el test de Kaggle sin etiquetas.

Se comenzará con una referencia constante y un modelo sencillo, manteniendo los predictores originales como punto de comparación. Los experimentos posteriores permitirán valorar segmentación, interacciones, indicadores de concentraciones y eliminación de variables. Aún no se ha entrenado un modelo ni medido AUC.

La primera iteración ya examinó las etiquetas del train original completo. La separación posterior limita nuevas consultas al conjunto reservado, pero no elimina aquella exposición.
