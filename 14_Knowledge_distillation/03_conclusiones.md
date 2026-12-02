# Fase 14 — Knowledge Distillation: conclusiones

## Estado del notebook 01

Se completó la generación de soft targets en `14_Knowledge_distillation/00_resultados/KD_TEACHERS_01`. Se entrenaron **10 teachers internos y 70 componentes** sobre combinaciones de tres folds históricos. Se generaron **5 datasets de destilación**, con **468 172 registros en total**: cada observación de desarrollo aparece en cuatro contextos, una vez por contexto en el que corresponde al entrenamiento externo.

Cada target procede de un teacher que excluyó tanto el fold del cliente como el fold externo reservado. Se verificaron conjuntos explícitos de IDs e índices, orden, etiquetas, preprocesadores locales a tres folds, probabilidades, hashes y recarga de modelos. No se utilizaron los modelos definitivos de SUB_004 para producir targets; solo se recuperó su configuración. No se abrieron holdout local ni test de Kaggle.

## Costos observados de generación

- Ajustes de componentes: **415.026 s** acumulados.
- Inferencia para targets, incluyendo recarga y preprocesamiento: **3.728 s**.
- Verificación independiente mediante segunda recarga: **3.520 s**.
- Construcción de contextos de la última invocación: **2.919 s**.
- Tiempo de la última invocación del ejecutor: **451.229 s**, incluyendo carga, controles, ajustes pendientes y auditoría.

Las sumas históricas de componentes cubren los diez teachers, incluso si se reanudó la ejecución. El tiempo de la última invocación no se confunde con el costo total de múltiples sesiones. Los tiempos de inferencia aquí no son latencias residentes comparables con el benchmark exhaustivo de fase 13. La generación y auditoría de tablas/gráficos se registran aparte. Estos costos iniciales no deberán repetirse para probar los tres α del student.

## Alcance de estas observaciones

La distribución de probabilidades frente a etiquetas es descriptiva. No se seleccionaron teachers, épocas, pesos o configuraciones por esas salidas. Los cuatro targets potenciales de un cliente no se consolidan en una columna OOF: pertenecen a entrenamientos externos diferentes.

Los teachers internos entrenan con aproximadamente 60 % de desarrollo; los students se entrenaron con 80 % y el teacher OOF histórico de referencia utilizó 80 %. Las épocas 56/55 y semilla neuronal 20001 se trasladan sin optimización. Estas diferencias de tamaño y las decisiones históricas sobre desarrollo reutilizado limitan interpretaciones causales posteriores.

## Observaciones: prueba de concepto del student

Ejecución: `14_Knowledge_distillation/00_resultados/KD_STUDENTS_01`. Se completaron 45 ajustes de MLP N1, 56 épocas cada uno, α=0/0.5/1 y tres semillas, sin nuevos teachers ni selección de checkpoints. Se conservaron nueve vectores OOF de modelos individuales; no se promediaron predicciones entre semillas.

| Configuración | AUC CV media semillas | DE semillas | Δ control | Δ teacher | Semillas favorables/control | Semillas con pérdida ≤0.0005 |
|---|---:|---:|---:|---:|---:|---:|
| KD_00_SUPERVISED | 0.917872355 | 0.000245204 | +0.000000000 | -0.002478292 | 0/3 | 0/3 |
| KD_01_HYBRID | 0.918893379 | 0.000150289 | +0.001021024 | -0.001457269 | 3/3 | 0/3 |
| KD_02_PURE | 0.919172768 | 0.000078382 | +0.001300413 | -0.001177879 | 3/3 | 0/3 |

El control principal es KD_00, pareado por fold y semilla. N1 histórico y W00300 son referencias históricas con selección previa y políticas de épocas diferentes. Los teachers internos generadores de targets utilizan tres folds, frente a cuatro de students y teacher OOF histórico. No se atribuyen automáticamente las brechas respecto a esas referencias a la destilación.

### Calidad probabilística y fidelidad

| Configuración | Log Loss OOF medio | Brier medio | AP medio | MSE vs teacher | MAE | Pearson | Spearman | KL teacher→student |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KD_00_SUPERVISED | 0.261853684 | 0.075212217 | 0.967302509 | 0.001484448 | 0.019781348 | 0.992325 | 0.980646 | 0.004889568 |
| KD_01_HYBRID | 0.260129266 | 0.074672439 | 0.967895914 | 0.000911157 | 0.015530223 | 0.995291 | 0.987355 | 0.002977219 |
| KD_02_PURE | 0.259986265 | 0.074493459 | 0.967806436 | 0.000622386 | 0.014492073 | 0.996872 | 0.987417 | 0.002329571 |

Las cifras son medias de métricas de tres modelos individuales, no métricas de una mezcla. MSE/MAE/KL miden aproximación de probabilidades, Spearman aproxima ordenación y AUC/Log Loss/Brier/AP comparan contra etiquetas reales. Mayor fidelidad no garantiza mejor AUC. KL es Bernoulli(teacher OOF) || Bernoulli(student OOF), con clipping 1e-15 solo para logaritmos; MSE, MAE y correlaciones utilizan probabilidades sin recortar.

### Consistencia descriptiva

- KD_01_HYBRID: Δ medio +0.001021024, mediana +0.000970632, DE descriptiva entre 15 pares 0.000332722; 15/15 pares favorables. Mejor/peor Δ: +0.001697827/+0.000298384.
- KD_02_PURE: Δ medio +0.001300413, mediana +0.001334972, DE descriptiva entre 15 pares 0.000460354; 15/15 pares favorables. Mejor/peor Δ: +0.001961509/+0.000371906.

Los quince pares no son muestras independientes: los folds comparten entrenamiento y las semillas comparten observaciones de evaluación. La DE anterior no es error estándar; no se calculan pruebas ingenuas ni intervalos de no inferioridad. Las métricas por semilla conservan las cinco variaciones de fold, y el resumen separa variación entre semillas de variación entre folds.

### Poblaciones y convergencia

- KD_01_HYBRID: mayor Δ poblacional frente al control en Pico llamadas anteriores (+0.004802); menor en EDAD=80 (+0.000893). Segmentos solapados, descriptivos, sin α específicos.
- KD_02_PURE: mayor Δ poblacional frente al control en Otras edades | Antiguos (+0.002898); menor en EDAD=80 | Medios (+0.001045). Segmentos solapados, descriptivos, sin α específicos.
- KD_00_SUPERVISED: BCE real de entrenamiento en modo eval, media época 1→56: 0.293615→0.253432; BCE teacher: 0.292944→0.264671.
- KD_01_HYBRID: BCE real de entrenamiento en modo eval, media época 1→56: 0.290673→0.253985; BCE teacher: 0.289972→0.262618.
- KD_02_PURE: BCE real de entrenamiento en modo eval, media época 1→56: 0.289286→0.257598; BCE teacher: 0.288470→0.261768.

La pérdida online efectiva incluye Dropout y pesos que cambian dentro de una época; los otros diagnósticos evalúan el entrenamiento al final de la época, sin Dropout. No se comparan directamente los niveles de objetivos con targets distintos como si fueran el mismo problema. El fold externo no se consulta durante las épocas. Las curvas no autorizan cambiar LR, épocas ni seleccionar otro checkpoint. Las tablas de poblaciones incluyen tamaños, clases y prevalencia, más N1 histórico y teacher como referencias; las diferencias entre segmentos no demuestran causas.

## Observaciones: costo y compresión

La generación inicial de teachers acumuló 415.026 s de ajuste. Los 45 students acumularon 673.285 s, incluyendo diagnósticos de entrenamiento idénticos en alcance para todos los α. Los tiempos por época separan ajuste y diagnóstico. No se vuelven a entrenar teachers para cada α o student futuro.

- KD_00_SUPERVISED: 3969 parámetros, payload modelo+preprocesador de 21418–21418 bytes por modelo individual; reducción de tamaño frente al payload teacher aproximadamente 439.0×. No es aceleración ni ahorro de RAM medido.
- KD_01_HYBRID: 3969 parámetros, payload modelo+preprocesador de 21418–21418 bytes por modelo individual; reducción de tamaño frente al payload teacher aproximadamente 439.0×. No es aceleración ni ahorro de RAM medido.
- KD_02_PURE: 3969 parámetros, payload modelo+preprocesador de 21418–21418 bytes por modelo individual; reducción de tamaño frente al payload teacher aproximadamente 439.0×. No es aceleración ni ahorro de RAM medido.

El benchmark de fase 13 se conserva como referencia computacional histórica, con sus límites de transferencias XGBoost y memoria global NVML. Aquí no se miden latencias/RAM comparables de students ni se construye una frontera de Pareto. Los tamaños no incluyen bibliotecas, CUDA ni entorno.

## Revisión científica de cierre

### Observaciones: mejora frente al control y retención del teacher

La prueba de concepto respalda que, **bajo esta arquitectura, presupuesto y protocolo**, cambiar la señal de aprendizaje mediante destilación mejora al nuevo control supervisado. α=0.5 y α=1 superan a KD_00 en las tres semillas y en los quince pares fold-semilla. No se usa la comparación histórica con N1 para atribuir esa mejora a la destilación: el contraste principal es el control nuevo con inicialización, optimizador, batches y RNG de Dropout pareados.

α=1 alcanza AUC CV medio **0.919172768**, frente a **0.917872355** del control y **0.920350647** de W00300. Su ganancia de **0.001300413** elimina aproximadamente **52.5 % de la brecha** control→teacher; α=0.5 elimina aproximadamente 41.2 %. La brecha restante de α=1 es **0.001177879**, por encima del objetivo preliminar de 0.0005. Ninguna de las tres semillas alcanza ese objetivo; incluso la mejor conserva una brecha aproximada de 0.001090.

Es una prueba positiva de mejora relativa y compresión en disco, con un objetivo estricto de retención predictiva todavía pendiente. No se declara no inferioridad ni equivalencia con W00300. No se elige la mejor semilla como resultado principal.

α=1 supera a α=0.5 en AUC CV medio en las tres semillas y en **12 de 15 pares**, con ventaja media de **0.000279389**. No domina todas las métricas: α=0.5 tiene mayor Average Precision media (0.967895914 frente a 0.967806436), y en una semilla también tiene mayor AUC OOF agrupado. Con ROC AUC como criterio principal, α=1 es la referencia neuronal más prometedora de esta prueba fija; α=0.5 conserva interés como comparación por sus diferencias poblacionales.

Las DE entre semillas del AUC CV son 0.000245204, 0.000150289 y 0.000078382 para α=0, 0.5 y 1 respectivamente. Se observa menor dispersión en los tres seeds ensayados, pero no se demuestra una propiedad general de estabilidad. Los quince pares comparten datos y no son quince réplicas independientes; no se les asigna un p-valor ingenuo.

### Observaciones: probabilidades y fidelidad

Ambas variantes reducen Log Loss y Brier respecto al control en cada semilla. En medias, α=1 obtiene Log Loss **0.259986265** y Brier **0.074493459**, frente a **0.261853684** y **0.075212217** del control. Son mejoras en calidad probabilística global; estas pérdidas no aíslan por sí solas calibración frente a discriminación.

La MSE frente a W00300 OOF cae de **0.001484448** a **0.000622386** con α=1: reducción aproximada de **58.1 %**. También disminuyen MAE y KL, y aumentan Pearson y Spearman. La MAE final es aproximadamente 0.01449 en probabilidad, es decir, 1.45 puntos porcentuales en promedio.

Estos resultados muestran transferencia de probabilidades y ordenación, además de una mejora frente a etiquetas reales en esta prueba. No demuestran que aumentar fidelidad siempre mejore AUC: las dos métricas comparan objetos diferentes y las pequeñas variaciones entre semillas no son monotónicas en todos los casos. El teacher OOF de referencia usa cuatro folds; el target de aprendizaje procede de teachers internos de tres folds.

### Observaciones: poblaciones

La tabla muestra **media entre semillas del AUC OOF dentro de cada población**, no AUC CV por fold ni métricas de predicciones promediadas. Los deltas se comparan contra el control de igual semilla. Las intersecciones completas y sus tamaños/clases están en las tablas persistidas.

| Población | n | Prevalencia | Control | α=0.5 | α=1 | W00300 histórico |
|---|---:|---:|---:|---:|---:|---:|
| Nuevos | 52602 | 94.1523% | 0.813336 | 0.816123 | 0.814605 | 0.816794 |
| Medios | 28470 | 51.5982% | 0.912078 | 0.913475 | 0.913574 | 0.915336 |
| Antiguos | 35971 | 75.8861% | 0.884941 | 0.886666 | 0.887381 | 0.890205 |
| EDAD=80 | 35296 | 75.7706% | 0.922849 | 0.923742 | 0.924048 | 0.925062 |
| Otras edades | 81747 | 79.2310% | 0.914886 | 0.916149 | 0.916298 | 0.917751 |
| Pico llamadas anteriores | 49225 | 96.5607% | 0.697144 | 0.701945 | 0.698750 | 0.702681 |
| Fuera del pico | 67818 | 64.8515% | 0.903765 | 0.905270 | 0.905714 | 0.907678 |

α=0.5 aporta más en clientes nuevos (**+0.002787** frente al control) y en el pico (**+0.004802**). α=1 aporta más en antiguos (**+0.002441**), otras edades-antiguos (**+0.002898**) y fuera del pico (**+0.001948**). Ambos α tienen deltas medios positivos en todas las poblaciones examinadas, pero eso no significa que cada semilla mejore cada segmento.

Por ejemplo, α=1 presenta un delta negativo en una semilla de otras edades-nuevos y en una del pico; α=0.5 tiene uno negativo en EDAD=80-antiguos. Las poblaciones se solapan y tienen prevalencias distintas; sus mejoras no se suman para explicar el AUC global. No se optimiza α por población ni se construyen especialistas.

La mezcla recupera parte de las limitaciones de la MLP en nuevos y en el pico, sin resolverlas completamente. Un AUC menor dentro de un segmento de fuerte desbalance no se interpreta como un error de calibración ni se diagnostica solo con el AUC global.

### Observaciones e inferencias sobre convergencia

Las curvas descienden sin pérdidas no finitas y los 45 ajustes terminan las 56 épocas. La BCE real de entrenamiento final es **0.253432** para el control y **0.257598** para α=1; sin embargo, el Log Loss OOF es menor en α=1. **Inferencia:** el ajuste más estrecho a las etiquetas de entrenamiento no produjo la mejor evaluación externa entre estas configuraciones.

La BCE contra targets del teacher se aplana en la parte final, especialmente con α=1 (aproximadamente 0.26189 en época 32 y 0.26177 en época 56). Esto no demuestra que 56 épocas sean óptimas ni que aumentar solo las épocas cierre la brecha. No se tienen curvas externas por época porque el fold externo se reservó hasta finalizar; no se ubica retrospectivamente una época óptima ni se afirma dónde empezó el sobreajuste externo.

**Hipótesis para futuras investigaciones:** los targets probabilísticos podrían aportar una señal menos ruidosa y relaciones aprendidas por el ensemble que faciliten la optimización o reduzcan el ajuste al ruido binario. Las diferencias de nuevos/pico podrían reflejar un compromiso entre esas probabilidades y la señal directa de etiquetas, además de variación de muestreo. La prueba aísla el cambio de señal bajo condiciones controladas, pero no separa esos mecanismos ni demuestra un techo de capacidad de la MLP. El menor tamaño de entrenamiento de los teachers internos también es una explicación posible de parte de la brecha respecto a la referencia, sin atribución causal demostrada.

### Costo observado y significado de la compresión

El costo inicial de targets es reutilizable: **415.026 s** de ajuste de teachers, más los tiempos de inferencia, recarga y construcción de contextos detallados arriba. Los **45 students acumulan 673.285 s** de entrenamiento con diagnósticos, unos 14.96 s por ajuste en promedio. No se infiere que un α sea computacionalmente más rápido a partir de diferencias de tiempo entre estas ejecuciones; no fue un benchmark temporal comparativo controlado de los α.

Cada student individual ocupa **19 529 bytes de modelo + 1 889 bytes de preprocesador = 21 418 bytes**, aproximadamente **20.92 KiB**, con **3 969 parámetros**. Frente a los 9 402 434 bytes del payload teacher de fase 13, la reducción de tamaño es **439×**. No se suman las cinco réplicas de CV ni las tres semillas para definir el tamaño de un único student.

Esta es compresión de artefactos. Falta medir latencia, throughput y RAM/VRAM del student bajo condiciones comparables a fase 13; las bibliotecas, CUDA y el pipeline completo no se comprimen necesariamente en esa proporción. No se declara una reducción de 439× en cómputo o memoria residente.

### Conclusión y decisión de alcance

Hay **evidencia descriptiva suficiente para proponer una continuación acotada de la investigación de destilación**: la mejora pareada aparece en todas las semillas/folds, la fidelidad aumenta y el payload es mucho menor. La prueba no alcanza todavía la pérdida máxima de AUC CV de 0.0005. α=1 sería la referencia para esa continuación bajo la prioridad ROC AUC; α=0.5 debe conservarse como comparación secundaria, sin afirmar que se encontró el α óptimo.

La optimización adicional, el benchmark exhaustivo de students y cualquier reemplazo operativo requieren una decisión posterior. No se inicia ninguno de ellos. W00300 y sus submissions permanecen intactos.

La selección histórica del teacher sobre desarrollo reutilizado, los teachers internos con menos datos, las dependencias entre folds/semillas y el único dataset limitan la generalización de las conclusiones. No se presenta esta evaluación como independiente de todo el proceso histórico, y el criterio 0.0005 sigue siendo un objetivo exploratorio.

## Auditoría de cierre

Se revisaron los hashes de los artefactos y fuentes congeladas; los 45 checkpoints de última época, en float32 y con arquitectura N1; las 56 filas de historial por ajuste; las quince comparaciones de inicialización/optimizador/RNG/batches; nueve OOF canónicas de 117 043 filas; la reproducción independiente de métricas y fidelidad; y la integridad del run de teachers y SUB_004. La diferencia de predicción registrada tras recarga es **0.0** en los 45 students. Se inspeccionaron los seis gráficos.

El presupuesto final permanece en **70 + 45 = 115 ajustes**, sin teachers adicionales, nuevas semillas, hiperparámetros o ensembles de students. Esta revisión no ejecutó entrenamientos, no accedió a etiquetas reservadas, no realizó submissions ni commit/push.
