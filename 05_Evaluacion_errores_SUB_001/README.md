# 05 — Diagnóstico de errores de SUB_001

Objetivo: entender discriminación y probabilidades del árbol base por edad y antigüedad, mediante predicciones OOF congeladas del entrenamiento de desarrollo.

- [Diagnóstico vigente](01_diagnostico_roc_SUB_001.ipynb).
- [Funciones de métricas](metricas_oof.py): importables, sin entrenamiento.
- [Métricas por segmento](00_resultados/metricas_segmentos.csv) y [por fold](00_resultados/metricas_por_fold.csv).
- [Discriminación dentro y entre segmentos](00_resultados/descomposicion_auc.csv).
- [Procedencia OOF](00_resultados/oof_procedencia.json) y [manifiesto](00_resultados/diagnostico_manifest.json).
- [Diagnóstico histórico del holdout](00_archivo/01_diagnostico_holdout_SUB_001.ipynb) y [OOF antes de la ampliación](00_archivo/02_diagnostico_oof_antes_ampliacion.ipynb): registros históricos, no pasos que deban repetirse.

Las probabilidades individuales permanecen locales en `00_resultados/oof_predicciones_diagnostico.csv`: una fila por ID y fold. El diagnóstico incluye AUC, sensibilidad, especificidad, balanced accuracy, log loss, Brier y average precision de la clase minoritaria cuando corresponde. Las matrices usan el umbral descriptivo 0.5; no representan una decisión operativa optimizada.

Las comparaciones señalan diferencias por antigüedad; un AUC global incluye pares de grupos distintos y no describe por sí solo cada grupo. La interpretación detallada permanece en el notebook. Continúa la [fase 06](../06_Modelos_avanzados/README.md).
