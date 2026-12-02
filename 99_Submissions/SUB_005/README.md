# SUB_005 — Student destilado definitivo

**Estado: COMPLETE.** Puntaje público **0.920**, referencia **59256227**. Un único envío autorizado, sin ajuste posterior por leaderboard. SUB_004 se conserva como referencia competitiva y no se cambió su selección final automáticamente.

MLP_L: **28→256→128→1**, 40449 parámetros, ReLU, dropout 0.20 entre capas ocultas; F03+F07 adición. α=0.75, T de entrenamiento=4, T de inferencia=1; AdamW LR=0.001, weight decay=0.0001, batch512, 56 épocas y semilla20001. Modelo y preprocesador nuevos sobre las 146304 filas etiquetadas.

La [selección de desarrollo](../../16_Capacidad_neuronal/02_conclusiones.md) obtuvo AUC CV medio **0.919843457517**, AUC OOF medio **0.919782503695**, Log Loss **0.258475452** y Brier **0.074157803**. Son referencias de CV de tres instancias por fold, no métricas de una nueva evaluación independiente del modelo definitivo. La brecha al teacher es 0.000507189922; el límite de 0.0005 no se alcanza.

El [notebook académico ejecutado](../SUB_004/Solucion_final.ipynb), sección16, es el punto de entrada para generar esta solución desde cero. Conserva la explicación y el procedimiento original de SUB_004, desactivado por defecto para evitar catorce ajustes innecesarios. Utiliza cuatro teachers de siete componentes con exclusión de fold (28 ajustes) para obtener targets OOS float64, y un solo ajuste del student. Los teachers de entrenamiento se conservan localmente en `../../16_Capacidad_neuronal/00_resultados/TARGETS_SUB005_01/`; no son necesarios para inferencia.

| Archivo | Función |
|---|---|
| `student/modelo.pt` | Pesos de la única red definitiva, arquitectura y esquema |
| `student/preprocesador.joblib` | Imputador y escalador ajustados sobre el train completo |
| `configuracion_congelada.json` | Hiperparámetros, teacher, datos, versiones y selección |
| `SUB_005.csv` | 62702 probabilidades en columnas ID,RECARGA y orden oficial |
| `reproducibilidad.json`, `control_integridad.json` | Recarga, hashes, aislamiento, presupuesto e integridad de SUB_004 |
| `metricas_desarrollo.csv` | Referencias históricas de desarrollo |
| `benchmark_cpu/` | Benchmark CPU del student definitivo, con procesos separados |
| `metricas_benchmark_representantes_CV.csv` | Benchmark de S/M/L representativos fijados previamente |
| `kaggle_*.json` | Reglas, preflight, intento único y confirmación oficial |
| `manifiesto.json`, `hashes.json` | Procedencia y huellas |

Payload de modelo y preprocesador: **167210 bytes**, **56.23×** menor que el payload de W00300. Los modelos teacher no se cargan para servir predicciones. La memoria del runtime no se reduce en ese mismo factor.

SHA-256 del CSV: `4c9fe5f2f6d186f6a986ea12f7b740d7edc00f30df9bbd2d808a52fcc3c874af`. Diferencia máxima tras recarga: **0.0**. El notebook no activa envíos automáticamente. Los artefactos pesados y CSV por observación permanecen excluidos de Git.

El desarrollo se reutilizó durante la selección; el antiguo holdout tenía exposición y se incorporó al reajuste final. No hay validación temporal ni evidencia multidataset. Las diferencias pequeñas no prueban superioridad estadística. La investigación queda cerrada sin búsquedas adicionales.

## Benchmark de la instancia definitiva

CPU, cuatro hilos y pipeline E2E: batch1 **2.343ms**, batch8192 **8.755ms**,117043filas **0.103723s**, throughput **≈1.128millones/s** (medianas). Incluye características y preprocesamiento; excluye carga y lectura. Los CSV de `benchmark_cpu/` conservan todas las repeticiones y RSS de un proceso independiente. Pico RSS≈728.69MiB; resolución real del muestreo limitada. La comparación con W00300 es histórica.

## Reanudación comprobada

Se reejecutó completo el notebook académico con sus artefactos verificados: **cero ajustes nuevos y cero envíos**. El registro de ajustes y el CSV conservaron exactamente sus hashes; los modelos y el CSV de SUB_004 permanecen intactos. `control_reanudacion.json` conserva la evidencia. El procedimiento original se preservó en sus58celdas, con controles opcionales de ejecución.
