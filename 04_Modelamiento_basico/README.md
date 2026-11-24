# 04 — Modelamiento básico

Objetivo: establecer referencias con los mismos 14 predictores y cinco folds estratificados, mezcla y semilla 42.

1. [Comparación inicial](01_modelamiento_basico.ipynb).
2. [Conclusiones](02_conclusiones.md).

| Modelo | AUC CV medio guardado |
|---|---:|
| Constante | 0.500000 |
| Regresión logística | 0.836905 |
| Árbol de profundidad 5 | 0.880587 |

El árbol originó [SUB_001](../99_Submissions/README.md). Su AUC de holdout fue 0.885735 y el puntaje público registrado fue 0.884. Estos resultados operativos no reemplazan la validación de desarrollo. Continúa el [diagnóstico OOF](../05_Evaluacion_errores_SUB_001/README.md).
