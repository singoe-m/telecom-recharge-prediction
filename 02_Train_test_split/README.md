# 02 — Separación de entrenamiento y holdout

Objetivo: reservar una partición local y fijar los roles de los datos derivados.

- [Notebook](01_train_test_split.ipynb): separación estratificada 80/20 por `RECARGA`, semilla 42.
- [Metadatos y hashes](../00_data/split_80_20/split_metadata.json).
- [Descripción de los archivos](../00_data/split_80_20/README.md).

Resultado: 117 043 filas de desarrollo y 29 261 de holdout. `val.csv` contiene las 62 702 filas sin etiqueta de Kaggle. La partición ya existe; no se debe regenerar para continuar. El holdout se consultó una vez para SUB_001 y sigue excluido de la optimización. Continúa el [segundo EDA](../03_EDA_segunda_iteracion/README.md).
