# 99 — Submissions y evidencia operativa

[SUB_001](SUB_001/) es el único envío existente. Puntaje público registrado: **0.884**; identificador Kaggle **58791609**, estado **COMPLETE**.

[SUB_002](SUB_002/README.md) está preparada y pendiente de envío. Se evaluaron una vez los tres finalistas sobre el test local: XGBP_06 obtuvo AUC **0.923901**, LGB_06 **0.923564** y CAT_07 **0.923276**. Se seleccionó XGBP_06 por mayor AUC, se reentrenó con las 146 304 filas etiquetadas y se preparó un [CSV de 62 702 probabilidades](SUB_002/SUB_002.csv), reproducido desde el modelo persistido con diferencia máxima 0.0.

El test se utilizó para seleccionar entre las tres configuraciones y ya tenía exposición previa en SUB_001; no constituye una evaluación final independiente. La preparación no realizó envíos a Kaggle y preservó los artefactos de SUB_001.

- [Configuración](SUB_001/training_config.json), [esquema](SUB_001/feature_schema.json) y [entorno](SUB_001/environment.json).
- [Métricas guardadas](SUB_001/metrics.json), [manifiesto](SUB_001/submission_manifest.json) y [reproducibilidad registrada](SUB_001/reproducibility.json).
- [Verificación del envío](SUB_001/kaggle_verification.json) y [eventos operativos](SUB_001/operational_events.json).
- [Migración histórica de nomenclatura](SUB_001/00_historial/20261124_nomenclatura/migracion.json).

Los dos modelos `.joblib`, el CSV exacto enviado y las predicciones del holdout permanecen locales en `SUB_001`, excluidos de Git. Se conservan sus hashes y no se reconstruyen durante una refactorización.

`run_sub001.py`, `finalize_sub001.py` y `submit_once.py` son registros de una operación completada y protegida contra repeticiones. No ejecutarlos para retomar experimentos ni para verificar esta reorganización. El procedimiento de SUB_002 es independiente y se documenta en su propia carpeta.
