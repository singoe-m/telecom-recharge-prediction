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

Los teachers internos entrenan con aproximadamente 60 % de desarrollo; los students entrenarán con 80 % y el teacher OOF histórico de referencia utilizó 80 %. Las épocas 56/55 y semilla neuronal 20001 se trasladan sin optimización. Estas diferencias de tamaño y las decisiones históricas sobre desarrollo reutilizado limitan interpretaciones causales posteriores.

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

## Inferencias e hipótesis pendientes

La mayor media AUC observada corresponde a KD_02_PURE. El mejor Δ medio de destilación frente al control es +0.001300413 (KD_02_PURE), favorable en 3/3 semillas. Es evidencia descriptiva de esta prueba fija, no una configuración definitivamente óptima ni un resultado independiente de la investigación histórica.

Si la ganancia pareada es estable y la pérdida respecto al teacher se acerca al objetivo de 0.0005, hay motivos para proponer una investigación posterior autorizada. Si no ocurre, una prueba negativa con esta arquitectura y presupuesto no demuestra que la destilación sea inútil. No se inicia búsqueda de hiperparámetros a partir de estas salidas.

El teacher fue seleccionado sobre desarrollo reutilizado; los teachers internos disponen de menos entrenamiento; las observaciones provienen de un único dataset. La evaluación no es independiente de toda la selección histórica. El umbral 0.0005 es preliminar y no un margen de no inferioridad demostrado. No se abrieron holdout/test de Kaggle, no se modificó SUB_004 ni se realizaron submissions.
