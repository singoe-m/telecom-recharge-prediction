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

## Prueba de concepto del student pendiente

Todavía no hay resultados de α=0, 0.5 o 1, ni evidencia de mejora predictiva, fidelidad, estabilidad, compresión de un student entrenado o cambios de convergencia. Esas preguntas se resolverán en el notebook 02, que se preparará y avisará antes de su ejecución manual. No se presenta una latencia o ahorro de RAM de students sin mediciones comparables.

Se conserva como criterio exploratorio una pérdida de AUC CV ≤0.0005 respecto al teacher, no como margen de no inferioridad estadísticamente demostrado. La optimización posterior de destilación queda fuera de esta prueba de concepto.
