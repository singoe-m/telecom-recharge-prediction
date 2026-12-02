# Fase 16 — Capacidad neuronal y cierre

Última fase oficial de investigación del diplomado. Se recupera MLP_S de fase 15 (α=0.75, T=4) y se entrenan solo MLP_M (128→64) y MLP_L (256→128), con dos capas ocultas, Dropout=0.20, AdamW LR=0.001, weight decay=0.0001, batch 512 y 56 épocas. Semillas 20001/20002/20003 y cinco folds históricos: **30 ajustes nuevos**.

El [notebook](notebooks/01_capacidad_neuronal.ipynb) es el punto de entrada de exploración, evaluación, benchmark CPU acotado y selección congelada. Los módulos de soporte son dependencias directas del notebook. Se reutilizan datos, targets, preprocesadores y métricas; no se abre holdout o test de Kaggle para selección ni se reentrenan las referencias.

## Control de batches entre anchos

En fases 14/15, `randperm` y Dropout comparten el RNG CUDA. Cambiar el ancho cambiaría el consumo de Dropout y los siguientes barajados. Se reconstruyen exactamente los 56 órdenes archivados de MLP_S reproduciendo únicamente las llamadas aleatorias y comprobando sus hashes, **sin backward, optimizador o entrenamiento de S**. Esos órdenes se comparten con M/L. Las inicializaciones usan las mismas semillas y política, pero sus tensores y los estados/máscaras de Dropout no se exigen iguales entre dimensiones distintas.

Los índices son canónicos y se verifican contra cada contexto; los preprocesadores se cargan de los cuatro folds de entrenamiento correspondientes. Las funciones de temperatura/pérdida se recuperan del notebook de fase 15 sin ejecutar sus celdas. Inferencia a T=1 y última época exclusivamente.

## Selección previa a los datos completos

Se prioriza AUC CV medio entre semillas. Se define antes del ajuste una diferencia diminuta de **0.00005** (diez veces menor que el objetivo de retención): si el máximo numérico mejora como mucho esa cantidad a una arquitectura menor y gana menos de 12/15 pares, se favorece la menor. Se conservan el máximo y la justificación de cualquier selección diferente. Los pares no son independientes y no se interpretan como prueba de significación.

## Benchmark acotado

CPU, cuatro hilos, mismos prefijos de la permutación de desarrollo con semilla 130042 que fase 13; batch 1/8192/117043; cinco calentamientos y 30/10/10 mediciones. Incluye F03+F07, pipeline y predicción. Representante de cada arquitectura fijado previamente: semilla 20001/fold1. Los procesos temporales y de memoria son distintos. RSS se muestrea nominalmente a 5 ms; se documentan bibliotecas, arranque, cachés, actividad de fondo y diferencias respecto al benchmark histórico. No se suman picos.

## Entrega final

Con MLP_L congelada se amplió y ejecutó el notebook académico de SUB_004 para generar SUB_005 desde el propio notebook: cuatro teachers cross-fitted de siete componentes (28 ajustes) sobre cuatro folds nuevos del train original, y un student final (1 ajuste) con semilla 20001. Los parámetros de teachers permanecen congelados; no se usan targets in-sample del teacher definitivo. El notebook permitirá conservar y verificar artefactos completos y no activará envíos automáticamente.

Presupuesto de esta solicitud: **30 + 28 + 1 = 59 ajustes**. El envío único a Kaggle se controla por separado, solo si continúa abierta. SUB_004 conserva su función competitiva. No hay nuevas fases ni commit/push sin autorización.

Modelos, órdenes, datos y predicciones por observación permanecen locales y excluidos de Git. Los resultados, selección, recibos y conclusiones se guardan incrementalmente en `00_resultados/CAPACIDAD_01/` y [02_conclusiones.md](02_conclusiones.md).

## Resultado final

| arquitectura | parametros | auc_cv_media | auc_oof_media | log_loss_oof_media | brier_oof_media | DE_semillas |
| --- | --- | --- | --- | --- | --- | --- |
| MLP_S | 3969 | 0.919265786 | 0.919112706 | 0.259858556 | 0.074522598 | 0.000122795 |
| MLP_M | 12033 | 0.919719637 | 0.919650965 | 0.258760643 | 0.074213782 | 0.000092092 |
| MLP_L | 40449 | 0.919843458 | 0.919782504 | 0.258475452 | 0.074157803 | 0.000052282 |

Se seleccionó MLP_L. Brecha frente a W00300: **0.000507189922**; objetivo no alcanzado por 0.000007189922. SUB_005: **COMPLETE**, score público **0.920**, referencia **59256227**. Se completaron **59 ajustes**; [conclusiones](02_conclusiones.md) y [SUB_005](../99_Submissions/SUB_005/README.md). Investigación oficialmente cerrada.
