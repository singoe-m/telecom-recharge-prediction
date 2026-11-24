# Conclusiones del primer EDA

El primer análisis muestra datos consistentes en estructura y sin faltantes explícitos, con señales de asociación entre la recarga futura, la actividad del cliente y su antigüedad. El diagnóstico permite avanzar hacia una validación y un modelo de referencia, manteniendo abiertas las hipótesis sobre clientes nuevos y algunos valores concentrados. Todavía no hay un modelo evaluado ni evidencia de haber alcanzado AUC > 0.80.

Fuente: resultados y observaciones guardados en [01_exploracion_datos.ipynb](01_exploracion_datos.ipynb). Definiciones: [diccionario de columnas](../00_data/raw/diccionario_columnas.md).

## 1. Alcance y supuestos de trabajo

El objetivo es predecir `RECARGA`: si el cliente realizará una recarga de cualquier monto durante los próximos 30 días.

Se adoptan los siguientes supuestos para continuar con la información disponible:

- Cada fila representa un cliente diferente.
- Train y test pertenecen a la misma cohorte. La similitud descriptiva es compatible con este supuesto, pero no lo demuestra.
- `EDAD` se interpreta en años y `RECARGA_ANTERIOR` en soles peruanos (PEN).
- No se dispone de fechas para construir una separación temporal. La fecha de corte y la ausencia de superposición entre predictores y objetivo siguen siendo limitaciones del análisis.

## 2. Estructura e identificadores

| Archivo | Filas | Columnas | Uso |
|---|---:|---:|---|
| Train | 146 304 | 16 | Aprendizaje y validación con objetivo conocido |
| Test | 62 702 | 15 | Clientes para los que se generarán probabilidades |
| Submission | 62 702 | 2 | Referencia del formato de envío |

Hay 14 predictores candidatos, además de `ID` y el objetivo. Todas las columnas son numéricas; varias representan indicadores binarios y no cantidades continuas. Los tipos coinciden entre train y test, y la única columna adicional de train es `RECARGA`.

Los ID son únicos y no nulos dentro de cada archivo. No hay ID compartidos entre train y test. Los ID de submission coinciden con los de test tanto en contenido como en orden. Sus valores de `RECARGA` son ejemplos de envío, no respuestas reales.

## 3. Objetivo y calidad de datos

| RECARGA | Clientes en train | Proporción |
|---|---:|---:|
| 0 | 31 912 | 21.81 % |
| 1 | 114 392 | 78.19 % |

La clase positiva es mayoritaria. Predecir siempre 1 produciría aproximadamente 78.19 % de accuracy en train, pero no un AUC de 0.7819: una probabilidad constante tiene AUC de 0.50 cuando están presentes ambas clases.

Las comprobaciones guardadas muestran, en train y test:

- Cero nulos e infinitos, sin columnas constantes ni filas completas duplicadas.
- Cero negativos en las cantidades revisadas e indicadores restringidos a 0 y 1.
- Ningún registro simultáneamente masculino y de sexo desconocido.
- Ningún registro con ambos indicadores 3G y 4G activos. Esto describe la muestra; el diccionario no establece que sean necesariamente excluyentes.

En train aparecen **23 grupos de predictores idénticos con objetivos distintos**. No son duplicados completos y pueden corresponder a clientes diferentes con perfiles observables iguales; no se propone eliminarlos.

No se detectaron problemas en los controles básicos realizados. Aún requiere interpretar concentraciones y extremos; tampoco descarta un preprocesamiento previo.

## 4. Relaciones con la recarga

### Asociación individual

La medida calculada es **correlación de Spearman**: resume asociación monótona, no necesariamente lineal. Estos valores no son importancias de un modelo ni criterios automáticos de selección.

| Predictor | Spearman con RECARGA |
|---|---:|
| `MB_TRAFICO_ACTUAL` | 0.374930 |
| `SEGUNDOS_TRAFICO_ANTERIOR` | 0.314471 |
| `SEGUNDOS_TRAFICO_ACTUAL` | 0.296272 |
| `ANTIG` | -0.221746 |
| `RECARGA_ANTERIOR` | -0.198684 |
| `CANAL_VENTA_AG_LOW` | 0.157276 |
| `MB_TRAFICO_ANTERIOR` | -0.091466 |

Las asociaciones restantes son pequeñas en magnitud: `SEXO_ND`, tecnología 4G/3G, `EDAD`, `SEXO_M`, `LINEAS_PRE` y `LINEAS_POST` tienen valores absolutos inferiores a 0.04. Esto no descarta relaciones no monótonas o interacciones útiles.

El canal Agentes presenta una tasa de recarga de **85.37 %**, frente a **72.31 %** en Otros. Es una asociación observada, no evidencia de un efecto causal del canal.

### Distribuciones y patrones por intervalos

- **Antigüedad:** distribución asimétrica a la derecha. El intervalo de 2 a 3 meses reúne 65 856 clientes y tiene 94.25 % de recarga. El siguiente intervalo, mayor de 3 y hasta 5 meses, baja a 44.31 %; después la tasa aumenta progresivamente hasta 85.44 % en el intervalo mayor de 41 y hasta 129 meses. La relación agrupada es no monótona; el aumento posterior no demuestra linealidad. El mínimo observado es 2 meses, no 0.
- **Tráfico actual de llamadas:** los clientes entre 0 y 27 segundos tienen 23.84 % de recarga. En los demás intervalos las tasas oscilan aproximadamente entre 80 % y 91 %, con una tendencia ascendente en los rangos superiores.
- **Tráfico actual de datos:** el intervalo de hasta 1 035.483 megas tiene 42.16 % de recarga; los posteriores suben aproximadamente desde 82.64 % hasta 92.75 %.
- **Recarga anterior:** 62.50 % de train tiene monto cero. Las tasas por intervalos sugieren una relación no monótona; no hay evidencia suficiente para afirmar una forma parabólica.
- **Datos del mes anterior:** 50.72 % de train tiene consumo cero y la mediana es cero. Esto es compatible con baja actividad previa, pero no demuestra que se trate de clientes nuevos.
- **Edad:** se observó una concentración en 80 años, que también es el máximo. Conviene investigar si es una edad real, un límite o una codificación previa, sin asumir todavía una explicación.
- **Llamadas del período anterior:** presentan una distribución inusual. La mediana es aproximadamente 28 938.672875 segundos tanto en train como en test. El intervalo que termina en ese valor concentra 74 377 clientes y alcanza 92.83 % de recarga; merece una revisión específica antes de interpretar su origen.

### H-1: presencia relevante de clientes nuevos

La hipótesis H-1 plantea que la muestra contiene una proporción importante de clientes nuevos. El grupo de 2–3 meses reúne aproximadamente el 45 % de train, lo que respalda la existencia de un segmento relevante de baja antigüedad.

La relación con ceros de tráfico anterior y baja actividad actual queda pendiente de comprobar. Las distribuciones individuales no establecen que sean los mismos clientes ni explican causalmente sus recargas. Además, la baja antigüedad se asocia con alta recarga, mientras que la actividad actual mínima se asocia con baja recarga. Se prioriza el cruce **antigüedad × actividad × tasa de recarga** para evaluar cómo se relacionan estos patrones.

## 5. Comparación entre train y test

Los estadísticos descriptivos y las proporciones de indicadores son muy similares. No hay categorías nuevas en test para los indicadores revisados ni diferencias de faltantes. Esta evidencia favorece trabajar bajo el supuesto de poblaciones comparables, sin afirmar igualdad de distribuciones.

Los máximos de las tres variables de actividad siguientes son mayores en **train** que en test:

| Variable | Máximo train | Máximo test |
|---|---:|---:|
| `SEGUNDOS_TRAFICO_ACTUAL` | 1 937 478 | 1 105 509 |
| `SEGUNDOS_TRAFICO_ANTERIOR` | 2 040 208 | 1 203 569 |
| `MB_TRAFICO_ACTUAL` | ≈ 1 116 853 | ≈ 596 956 |

En cambio, `ANTIG` alcanza 148 meses en test y 129 en train. El porcentaje fuera de rango se imprimió redondeado como 0.00 %, por lo que no debe interpretarse como ausencia absoluta de casos fuera de rango.

Los extremos no se eliminarán automáticamente. Las medias, medianas y desviaciones similares permiten distinguir estas diferencias de cola de un cambio generalizado en la población.

## 6. Alcance de las visualizaciones

Los intervalos se construyeron con `qcut(..., duplicates='drop')`. Los valores repetidos reducen el número de grupos, por lo que no siempre son deciles ni tienen igual cantidad de clientes. Las tasas agregadas no incluyen intervalos de incertidumbre y no demuestran relaciones lineales.

`LINEAS_PRE` y `LINEAS_POST` tienen tres valores observados. Para una exploración posterior se propone mostrar frecuencias y tasas de recarga por valor, evitando agruparlos por cuantiles.

Los histogramas por clase muestran densidades dentro de los percentiles 1–99, no cantidades de clientes ni las colas completas. El código actual calcula bordes por separado para cada clase; se propone compartirlos para facilitar la comparación. Ninguno de estos recortes visuales elimina registros de los datos.

## 7. Implicaciones y siguiente paso

Como propuesta para el primer modelo, coherente con los supuestos adoptados:

1. Reservar una validación estratificada con semilla fija, conservando la proporción de `RECARGA`. Su validez dependerá del supuesto de clientes independientes de la misma cohorte.
2. Excluir `ID` de los predictores iniciales y conservar los 14 predictores candidatos. No eliminar variables solo por su baja correlación individual.
3. No imputar ni borrar filas por defecto: los controles no detectaron faltantes explícitos ni errores que lo justifiquen.
4. Priorizar el cruce de antigüedad con actividad y tasa de recarga para evaluar H-1. Revisar los valores más frecuentes de llamadas anteriores y sus tasas individuales, sin asumir imputación previa.
5. Explorar la concentración de edad en 80, las tasas por cada cantidad de líneas y la diferencia del canal dentro de segmentos de antigüedad. Estas son tareas propuestas, no resultados ya obtenidos. Cualquier transformación o nueva variable deberá evaluarse dentro de la validación.
6. Construir un baseline reproducible y evaluar probabilidades con ROC AUC. La prioridad sigue siendo superar 0.80 con evidencia de generalización; el EDA por sí solo no permite anticipar ese resultado.
