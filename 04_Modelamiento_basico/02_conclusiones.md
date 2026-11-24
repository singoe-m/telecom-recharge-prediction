# Conclusiones del modelamiento básico

**Se alcanzó el objetivo inicial de ROC AUC > 0.80 en validación cruzada.** La regresión logística obtuvo un AUC medio de **0.836905** y el árbol pequeño de **0.880587**. Ambos superaron 0.80 en las cinco particiones, con resultados estables y tiempos de ajuste bajos.

El modelamiento básico queda cerrado. Se estableció una referencia reproducible, se comprobó capacidad predictiva con modelos sencillos y se avanzó en la comprensión del entrenamiento, la validación y la interpretación. La próxima sesión se dedicará a comparar modelos y estrategias para mejorar ROC AUC, priorizando el retorno de cada experimento.

Fuente: resultados guardados en [01_modelamiento_basico.ipynb](01_modelamiento_basico.ipynb). Antecedente: [conclusiones del segundo EDA](../03_EDA_segunda_iteracion/02_conclusiones.md).

## 1. Protocolo utilizado

Se trabajó con las **117 043 filas del nuevo entrenamiento** y sus **14 predictores originales**, excluyendo `ID` y `RECARGA` de las entradas del modelo. Se conservaron ceros, extremos y valores concentrados, sin crear nuevas variables ni separar modelos por segmentos.

Los tres modelos compartieron una validación cruzada estratificada de **cinco particiones**, con mezcla y semilla **42**. Cada ajuste utilizó aproximadamente 93 634 clientes para entrenar y 23 409 para validar. La métrica se calculó sobre probabilidades de recarga.

La regresión logística utilizó escalado dentro de un pipeline y regularización L2 con `C=1`. El escalado se aprendió exclusivamente con las filas de ajuste de cada partición. El árbol limitó su profundidad a 5 y exigió al menos 100 clientes por hoja. No se realizó búsqueda de hiperparámetros.

El entorno registrado fue Python 3.13.3, pandas 3.1.1 y scikit-learn 1.9.1.

## 2. Resultados

| Modelo | AUC medio de validación | Desviación entre particiones | Mínimo | Máximo | AUC medio de ajuste | Tiempo acumulado de ajuste |
|---|---:|---:|---:|---:|---:|---:|
| Referencia constante | 0.500000 | 0.000000 | 0.500000 | 0.500000 | 0.500000 | 0.034 s |
| Regresión logística | 0.836905 | 0.002442 | 0.834138 | 0.839292 | 0.837078 | 0.376 s |
| Árbol pequeño | **0.880587** | 0.003189 | 0.876243 | 0.885124 | 0.882792 | 0.942 s |

Los tiempos corresponden a la suma de los cinco ajustes de cada modelo en esta ejecución, no al tiempo completo del notebook. La desviación entre particiones describe dispersión y no es un intervalo de confianza del 95 %.

### Cumplimiento de la meta

La logística superó la meta de 0.80 en aproximadamente **0.0369 unidades de AUC** y el árbol en **0.0806**. El árbol mejoró a la logística en **0.043682 unidades de AUC** y obtuvo mayor AUC en cada una de las cinco particiones.

El objetivo 1 queda cumplido en la evaluación interna de esta fase. El test local reservado y el puntaje de Kaggle permanecen como evaluaciones posteriores, sin resultados todavía.

### Estabilidad y ajuste

La referencia constante obtuvo AUC 0.50 en todas las particiones, conforme a lo esperado para probabilidades sin capacidad de ordenar clientes.

No se registraron advertencias durante los ajustes; la regresión logística no presentó advertencias de convergencia. Las brechas medias entre entrenamiento y validación fueron **0.000173** para la logística y **0.002205** para el árbol. Estas brechas pequeñas no muestran una señal marcada de sobreajuste en la comparación realizada.

## 3. Interpretación y aprendizaje

La regresión logística mostró que una combinación sencilla de las variables originales ya contiene señal suficiente para superar la meta. El árbol pequeño aportó una mejora consistente, lo que respalda el valor predictivo de cortes e interacciones no lineales como los sugeridos por el EDA.

En la logística, los coeficientes estandarizados de mayor magnitud correspondieron a megas actuales (**+2.4104**) y megas anteriores (**-1.3948**). También se observaron asociaciones positivas para llamadas actuales y canal Agentes, y negativa para monto recargado anteriormente. Los coeficientes describen asociaciones condicionadas al resto del modelo, no efectos causales ni una clasificación universal de importancia.

La antigüedad presentó coeficiente positivo (**+0.1994**) pese a su correlación marginal negativa en el primer EDA. Esta diferencia ilustra que una asociación individual y una asociación ajustada por otras variables responden a preguntas distintas. La cantidad de líneas mantuvo coeficientes pequeños, coherentes con su escasa separación marginal observada.

El aprendizaje de esta fase incluyó:

- La diferencia entre una referencia constante y un modelo que aprende de predictores.
- El uso de probabilidades y ROC AUC frente a una clasificación mediante umbral fijo.
- El funcionamiento de folds y la comparación sobre las mismas particiones.
- El ajuste de transformaciones dentro del entrenamiento para evitar compartir información con validación.
- La lectura de estabilidad, brecha de ajuste, convergencia y costo computacional.
- La diferencia entre relaciones marginales, coeficientes condicionados y reglas no lineales.

## 4. Hipótesis que pasan a experimentación

El baseline permite trasladar las intuiciones del EDA a comparaciones medibles. Se mantienen registradas las siguientes alternativas:

- Modelos con mayor capacidad para captar relaciones no lineales.
- Modelos segmentados por antigüedad frente a un modelo global y uno global con interacciones.
- Representación particular de edad 80 y del valor concentrado de llamadas anteriores.
- Indicadores de actividad cero, cambios de actividad entre períodos e interacciones.
- Variantes con y sin determinadas columnas `ANTERIOR`, para medir su aporte y sensibilidad.
- Transformaciones o tratamientos de extremos cuando el comportamiento del modelo lo justifique.

Cada experimento se priorizará por mejora esperada, tiempo de implementación, costo computacional y aprendizaje. Los cruces adicionales de EDA se retomarán cuando ayuden a diseñar o interpretar una comparación concreta. No se requiere otra exploración amplia antes de continuar.

## 5. Cierre de la sesión y continuidad

**La sesión concluye con el baseline establecido y la meta inicial de AUC superada.** El árbol pequeño queda como la mejor referencia de esta comparación; aún no se ha seleccionado ni entrenado una solución final para el concurso.

La siguiente sesión comparará modelos y estrategias utilizando validación cruzada dentro del entrenamiento. Se mantendrán las particiones para que las mejoras sean comparables, documentando las variantes y evitando buscar una semilla favorable.

El `test.csv` local seguirá reservado para evaluar la solución elegida. `val.csv` seguirá siendo el test de Kaggle sin etiquetas y se utilizará posteriormente para generar el envío. Esta fase no creó artefactos de modelos ni archivos de submission.

La evaluación supone clientes independientes de una población comparable. Se conserva documentada la exposición del primer EDA a las etiquetas del train original completo. Las hipótesis sobre codificaciones y procesamiento previo continúan abiertas y podrán contrastarse según su utilidad para el modelado.
