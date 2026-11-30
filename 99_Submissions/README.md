# 99 — Submissions y evidencia operativa

Existen tres envíos verificados: [SUB_001](SUB_001/) con puntaje público **0.884** (identificador **58791609**), [SUB_002](SUB_002/README.md) con **0.919** (identificador **58858044**) y [SUB_003](SUB_003/README.md) con **0.919** (identificador **59169638**). Los tres tienen estado **COMPLETE**.

[SUB_003](SUB_003/README.md) utiliza el ensemble horizontal **85 % XGBP_06 + 15 % MLP_S** para la tercera entrega. En test local obtuvo AUC **0.924152712**, frente a **0.923900695** de SUB_002, con menores log loss y Brier. Su CSV de 62 702 filas se envió una sola vez el 30/11/2026 a las 13:04, hora de Lima, y obtuvo **0.919** público: igual al valor mostrado para SUB_002, sin establecer igualdad antes del redondeo. La evaluación local reutiliza el test y no constituye validación independiente.

[SUB_002](SUB_002/README.md) se envió una sola vez y obtuvo una mejora de **0.035** frente al puntaje público de SUB_001. Se evaluaron una vez los tres finalistas sobre el test local: XGBP_06 obtuvo AUC **0.923901**, LGB_06 **0.923564** y CAT_07 **0.923276**. Se seleccionó XGBP_06 por mayor AUC, se reentrenó con las 146 304 filas etiquetadas y se preparó un [CSV de 62 702 probabilidades](SUB_002/SUB_002.csv), reproducido desde el modelo persistido con diferencia máxima 0.0.

El test se utilizó para seleccionar entre las tres configuraciones y ya tenía exposición previa en SUB_001; no constituye una evaluación final independiente. El envío se verificó mediante la CLI oficial de Kaggle y los artefactos de SUB_001 permanecen intactos.

El [checkpoint post-SUB_002](../00_trazabilidad/20261124_post_SUB_002/README.md) recoge el estado actual del proyecto y la verificación de integridad. Puede comprobarse desde la raíz con `python scripts/verificar_checkpoint.py`, sin entrenar, predecir ni realizar otro envío.

- [Configuración](SUB_001/training_config.json), [esquema](SUB_001/feature_schema.json) y [entorno](SUB_001/environment.json).
- [Métricas guardadas](SUB_001/metrics.json), [manifiesto](SUB_001/submission_manifest.json) y [reproducibilidad registrada](SUB_001/reproducibility.json).
- [Verificación del envío](SUB_001/kaggle_verification.json) y [eventos operativos](SUB_001/operational_events.json).
- [Migración histórica de nomenclatura](SUB_001/00_historial/20261124_nomenclatura/migracion.json).

Los dos modelos `.joblib`, el CSV exacto enviado y las predicciones del holdout permanecen locales en `SUB_001`, excluidos de Git. Se conservan sus hashes y no se reconstruyen durante una refactorización.

`run_sub001.py`, `finalize_sub001.py` y `submit_once.py` son registros de una operación completada y protegida contra repeticiones. No ejecutarlos para retomar experimentos ni para verificar esta reorganización. El procedimiento de SUB_002 es independiente y se documenta en su propia carpeta.
