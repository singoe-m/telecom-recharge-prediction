# Datos separados para modelado

Separación estratificada por RECARGA; fracción de evaluación local: 0.2; semilla: 42.

| Archivo | Función | Objetivo real disponible |
|---|---|---|
| train.csv | Entrenamiento y segundo EDA; 117043 filas | Sí |
| test.csv | Evaluación local reservada; 29261 filas | Sí |
| val.csv | Test original de Kaggle; 62702 filas | No |
| submission.csv | Ejemplo original del formato de envío | No; valores de ejemplo |

val.csv es una convención de nombre del proyecto y no permite medir AUC local.
El diccionario es una copia del original: RECARGA describe el objetivo y solo existe en los conjuntos etiquetados.
ID es un identificador; se conserva para trazabilidad y se excluye de los predictores iniciales.
Los originales permanecen en ../raw. No se ha realizado limpieza ni ingeniería de variables.
La separación asume clientes independientes de la misma cohorte; no es una separación temporal.
El primer EDA ya examinó las etiquetas del train original completo.
Los parámetros y huellas se registran en split_metadata.json.
