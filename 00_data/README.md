# Datos y partición reservada

Los CSV permanecen locales y se excluyen de Git. No se trasladaron ni regeneraron durante la refactorización.

| Ubicación | Función |
|---|---|
| `raw/train.csv` | Original etiquetado: 146 304 filas |
| `raw/test.csv` | Original de Kaggle sin etiquetas: 62 702 filas |
| `split_80_20/train.csv` | Desarrollo y cinco folds: 117 043 filas |
| `split_80_20/test.csv` | Holdout: 29 261 filas; evaluado para SUB_001, excluido de nuevos experimentos |
| `split_80_20/val.csv` | Copia del test de Kaggle, sin etiquetas; no es validación local |

Referencias: [diccionario](raw/diccionario_columnas.md), [roles del split](split_80_20/README.md), [parámetros y hashes](split_80_20/split_metadata.json), [notebook de separación](../02_Train_test_split/01_train_test_split.ipynb).

Los CSV `submission.csv` son ejemplos de formato. Sus valores no son etiquetas reales. Para recuperar datos ausentes en otra máquina se necesita una copia autorizada; los hashes permiten contrastarla con los archivos originales.
