# Datos y partición reservada

Los CSV permanecen locales y se excluyen de Git. No se trasladaron ni regeneraron durante la refactorización.

| Ubicación | Función |
|---|---|
| `raw/train.csv` | Original etiquetado: 146 304 filas |
| `raw/test.csv` | Original de Kaggle sin etiquetas: 62 702 filas |
| `split_80_20/train.csv` | Desarrollo y cinco folds: 117 043 filas |
| `split_80_20/test.csv` | 29 261 filas; evaluación de SUB_001 y selección entre tres finalistas para SUB_002; no es una reserva intacta |
| `split_80_20/val.csv` | Copia del test de Kaggle, sin etiquetas; no es validación local |

Referencias: [diccionario](raw/diccionario_columnas.md), [roles del split](split_80_20/README.md), [parámetros y hashes](split_80_20/split_metadata.json), [notebook de separación](../02_Train_test_split/01_train_test_split.ipynb).

Los CSV `submission.csv` son ejemplos de formato. Sus valores no son etiquetas reales. Para recuperar datos ausentes en otra máquina se necesita una copia autorizada; los hashes permiten contrastarla con los archivos originales.

Los datos y `split_metadata.json` conservan sus bytes originales. El README dentro de la carpeta del split registra el protocolo de su creación; el uso posterior del test queda documentado en [SUB_002](../99_Submissions/SUB_002/README.md).
