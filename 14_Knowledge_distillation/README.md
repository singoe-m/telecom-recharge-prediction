# Fase 14 — Knowledge Distillation: prueba de concepto

Se estudia si una única MLP fija conserva mejor el rendimiento de W00300 mediante destilación que mediante aprendizaje supervisado convencional. El objetivo es compresión computacional del ensemble. La única variable experimental será **α ∈ {0, 0.5, 1}**, con temperatura 1, sin optimizar teacher, arquitectura, características, épocas, LR ni regularización.

**Estado:** fase completada y revisada. El [notebook 01](notebooks/01_generacion_soft_targets.ipynb) completó 70 componentes y cinco datasets; el [notebook 02](notebooks/02_prueba_de_concepto.ipynb), 45 students y nueve OOF individuales. Ambas auditorías pasaron, con 56 épocas y quince comparaciones de inicialización/RNG pareadas. No se reentrenaron teachers durante la prueba de students.

| Configuración | AUC CV medio entre semillas | Log Loss OOF medio | Brier OOF medio |
|---|---:|---:|---:|
| Supervisado, α=0 | 0.917872355 | 0.261853684 | 0.075212217 |
| Híbrido, α=0.5 | 0.918893379 | 0.260129266 | 0.074672439 |
| Puro, α=1 | **0.919172768** | **0.259986265** | **0.074493459** |

Ambos α destilados mejoran al control en 15/15 pares. α=1 elimina aproximadamente el 52.5 % de la brecha del control respecto al teacher, pero conserva una pérdida de AUC CV de 0.001177879; ninguna semilla alcanza el objetivo de 0.0005. El payload individual modelo+preprocesador es 21 418 bytes (439× menor que el teacher); no se han medido latencia o RAM comparables. La [interpretación completa](03_conclusiones.md) distingue observaciones, inferencias y limitaciones.

## Fuentes y aislamiento

Se utilizan las 117 043 filas de `00_data/split_80_20/train.csv`, en orden canónico, con ID, RECARGA y los predictores aprobados. Se verifica su huella contra el split y la procedencia histórica. La asignación a folds se **recupera** de fase 05 y se contrasta con los índices archivados de fase 11. No se llama a un splitter, no se crean subdivisiones ni se usan las particiones internas antiguas.

La configuración completa y las políticas de W00300 se recuperan de SUB_004 y se vinculan por hashes a su configuración seleccionada. Los **modelos finales de SUB_004 no se deserializan ni se usan para targets**; sus archivos se leen únicamente para comprobar integridad. Esos modelos aprendieron con todas las etiquetas y no son teachers válidos para esta validación cruzada.

No se abren holdout local ni test de Kaggle. El conjunto canónico de desarrollo, verificado por hash, es la lista permitida de IDs. Todos los índices, targets y conjuntos de ajuste deben pertenecer a esa lista y conservar etiquetas y orden.

## Notebook 01 — Teachers internos y soft targets

Se entrenan exactamente T123, T124, T125, T134, T135, T145, T234, T235, T245 y T345. Cada teacher contiene siete componentes nuevos de W00300 y utiliza solo los tres folds de su nombre: aproximadamente 60 % de desarrollo. Se conservan los parámetros completos, pesos exactos y agrupación numérica float64 de SUB_004, incluidas N1=56 épocas, N2=55 y semilla neuronal 20001. Se reinicia la política de semillas de SUB_004 en cada combinación; los boosters conservan sus semillas de configuración.

Los índices de ajuste están ordenados canónicamente. Las transformaciones deterministas se calculan una vez por representación y se reutilizan; los imputadores/escaladores neuronales se ajustan solo con los tres folds permitidos. No hay early stopping ni selección por probabilidades de los folds excluidos. CUDA se exige para XGBoost/PyTorch y CPU para CatBoost/LightGBM, con RTX 3070 y cuatro hilos.

Cada teacher predice sus **dos folds excluidos** y persiste siete probabilidades individuales y el blending. Por ejemplo T123 produce targets F4 para el contexto externo F5, y targets F5 para el contexto externo F4. El mismo teacher se reutiliza en ambos contextos, sin volver a entrenar ni mezclar los contextos.

| Fold externo | Correspondencia de targets de entrenamiento |
|---|---|
| F5 | F1 ← T234; F2 ← T134; F3 ← T124; F4 ← T123 |
| F4 | F1 ← T235; F2 ← T135; F3 ← T125; F5 ← T123 |
| F3 | F1 ← T245; F2 ← T145; F4 ← T125; F5 ← T124 |
| F2 | F1 ← T345; F3 ← T145; F4 ← T135; F5 ← T134 |
| F1 | F2 ← T345; F3 ← T245; F4 ← T235; F5 ← T234 |

Los datasets contienen `row_index, ID, fold, outer_fold, teacher_id, RECARGA, p_teacher`. Cada ID aparece una vez por contexto de entrenamiento y cuatro veces en total entre contextos; no se crea una columna OOF global de targets ni se promedian esos cuatro targets. Los controles comparan conjuntos explícitos de IDs e índices para excluir tanto el fold del target como el externo. El notebook se detiene si falla cualquier control.

### Ejecución y reanudación

Abrir el notebook con el kernel `.venv` del proyecto y ejecutar todas sus celdas. No instala dependencias. La carpeta estable predeterminada es `00_resultados/KD_TEACHERS_01/`. No cambiar su nombre para reanudar: una carpeta nueva implicaría un experimento nuevo y no forma parte del presupuesto autorizado.

Se congelan datos, folds, código, versiones y configuración en un token. Se usa un bloqueo de ejecución para impedir dos kernels concurrentes. Los componentes con recibo completo y hashes válidos se recuperan sin entrenar; las inferencias y los datasets derivados pueden regenerarse a partir de esos modelos. Un artefacto completo corrupto o una configuración cambiada provoca error, nunca un reajuste silencioso.

La recuperación se realiza en límites de componente, **no mediante checkpoints por época o por árbol**. Si se interrumpe un ajuste antes de publicar su recibo completo, el registro conserva el intento y se detiene para revisarlo, sin repetirlo automáticamente. Así no se convierten fallos/interrupciones en entrenamientos duplicados ni se exceden 70 intentos sin una decisión explícita. Una interrupción posterior al recibo permite recuperar ese ajuste y continuar.

No borrar `registro_ajustes.json`, `plan_congelado.json`, índices ni recibos para forzar una reanudación. No ejecutar simultáneamente el notebook desde dos kernels.

### Artefactos

- `teachers/Txyz/modelos/<componente>/`: modelo, parámetros completos, recibo y preprocesador/historial cuando corresponde.
- `teachers/Txyz/indices.npz`: índices e IDs de ajuste; complementos excluidos.
- `teachers/Txyz/predicciones_excluidas.csv` e `inferencia.json`: probabilidades y tiempos, con verificación mediante dos cargas independientes.
- `datasets_destilacion/externo_F1.csv` … `externo_F5.csv`: inputs reutilizables para entrenar students sin cargar teachers.
- Plan, entorno, presupuesto, auditoría por IDs, hashes, métricas de tiempo, diagramas y distribuciones de targets.

Los tiempos de inferencia de generación incluyen recarga/preprocesamiento y se diferencian de la comprobación de segunda recarga. No son latencias residentes del benchmark de fase 13. El costo inicial de teachers se informa por separado del costo marginal futuro de students. Modelos, datasets y predicciones por observación siguen excluidos de Git.

## Notebook 02 — Prueba de concepto completada

Se ejecutó tras verificar los targets del notebook 01. Utiliza MLP_S/N1 exacta: F03+F07 adición, 28→64→32→1, ReLU, Dropout 0.20 solo entre capas ocultas, AdamW, LR 0.001, weight decay 0.0001, batch 512 y 56 épocas. Se compararon KD_00_SUPERVISED (α=0), KD_01_HYBRID (α=0.5) y KD_02_PURE (α=1), con semillas 20001, 20002 y 20003 en los cinco folds externos: **45 ajustes**.

Con T=1, `y_soft=(1−α)y+αp_teacher` y BCEWithLogitsLoss sobre logits, con una prueba unitaria de equivalencia. La inicialización, aleatoriedad, batches, preprocesamiento y presupuesto serán pareados por fold/semilla; no se reutilizarán pesos aprendidos. Solo se conservará la última época; no se consultará el fold externo durante el entrenamiento. Las predicciones de tres semillas no se promediarán como resultado principal.

Las OOF históricas de W00300 y N1 se recuperarán únicamente para comparación, no como targets. El control principal será KD_00 bajo las mismas condiciones. Se separarán discriminación, calidad probabilística y fidelidad (MSE, MAE, Pearson, Spearman, KL binaria), con métricas globales, pareadas y poblacionales. Los segmentos siguen nuevos ≤3 meses, medios >3 y ≤12, antiguos >12, EDAD=80/otras, sus seis cruces y el pico de llamadas anteriores 28938.672875 (atol=1e-6, rtol=0).

La meta preliminar es una pérdida de AUC CV ≤0.0005 respecto al teacher; no es un margen de no inferioridad demostrado. No se consideran independientes las quince combinaciones fold-semilla, no se usan tests ingenuos y no se confunde fidelidad con mejor predicción. El benchmark exhaustivo de students y la optimización posterior quedan fuera de esta fase.

## Módulos de soporte

- `contexto.py`: fuentes verificadas, folds históricos, contratos de aislamiento, tipos, hashes y bloqueo.
- `teachers_internos.py`: ajustes e inferencia reanudables, construcción de contextos y auditoría independiente de los archivos persistidos.
- `reporte_teachers.py`: diagrama, correspondencias, distribuciones y documentación basada en resultados reales del notebook 01.

Presupuesto total de la fase: **70 componentes de teachers + 45 students = 115 ajustes**. No se realizan submissions ni commit/push automáticos. No se modifica SUB_004 ni se inicia optimización adicional.

## Reproducción del notebook 02

Abrir [02_prueba_de_concepto.ipynb](notebooks/02_prueba_de_concepto.ipynb) con el kernel `.venv`, preferentemente limpio, y ejecutar todas las celdas. No volver a ejecutar el notebook 01 para este paso. Se recuperan sus targets sin deserializar teachers y se usa la carpeta estable `00_resultados/KD_STUDENTS_01/`. Son 45 ajustes nuevos como máximo, con recibos y reanudación por componente terminado; no se repiten ajustes incompletos automáticamente.

Los preprocesadores de cuatro folds se ajustan una sola vez por fold externo y se comparten entre sus nueve comparaciones. El módulo de ajuste recibe únicamente las etiquetas reales de entrenamiento y los targets de ese contexto; las OOF históricas se mantienen en un archivo separado destinado exclusivamente a evaluación.

Se registran huellas de pesos iniciales, optimizador inicial, orden de batches y RNG de las 56 épocas. El entrenamiento se detiene ante una ruptura del pareo. Las pérdidas real/teacher se calculan sobre entrenamiento en modo eval y no consumen Dropout; el fold externo se utiliza por primera vez tras completar la época 56. Los tiempos de diagnóstico están separados de los de actualización.

La prueba unitaria puede ejecutarse sin entrenar con:

```powershell
.venv\Scripts\python.exe -m unittest discover -s 14_Knowledge_distillation/tests -p 'test_*.py' -v
```

Módulos adicionales usados por el notebook 02:

- `fuentes_students.py`: lectura verificada de contextos y referencias OOF, sin cargar teachers.
- `perdida_kd.py`: combinación de targets y prueba de equivalencia de valores/gradientes.
- `students.py`: 45 ajustes pareados, históricos por época, última época, recarga y reconstrucción de nueve OOF individuales.
- `evaluacion_students.py`: métricas independientes, comparaciones descriptivas, fidelidad, poblaciones, gráficos y actualización de conclusiones.
- `tests/test_perdida.py`: prueba unitaria requerida, sin ajustes de modelos.

Las métricas de cada semilla se agregan después; no se forma un ensemble de semillas. La KL usa dirección teacher OOF→student OOF y clipping 1e-15 solo en logaritmos. El reporte de poblaciones reutiliza las máscaras históricas. El notebook actualiza `03_conclusiones.md` a partir del cierre inmutable del notebook 01, sin borrar su reporte en `KD_TEACHERS_01/conclusiones_soft_targets.md`. Reanalizar un run completo no vuelve a entrenar los modelos.

## Cierre científico

Los 115 ajustes previstos están completos. Los registros de fase 14 separan 415.026 s iniciales de ajuste de teachers de 673.285 s de ajuste de los 45 students con diagnósticos. Se conservan todos los modelos de última época, preprocesadores, targets, OOF, historiales de 56 épocas, métricas por fold/semilla/población y controles de pareo.

α=1 es la referencia neuronal más prometedora bajo ROC AUC en esta prueba fija; α=0.5 tiene mayor AP media y mayores ganancias en nuevos/pico. No se selecciona α por población ni se promedian predicciones de semillas. Se considera justificada una propuesta de investigación posterior acotada, pendiente de autorización: no se optimizan parámetros, no se benchmarkean students ni se modifica el teacher.

La revisión posterior está registrada en `00_resultados/KD_STUDENTS_01/revision_cientifica.md` y `control_revision_final.json`. El informe inicial del run, sus modelos y sus mediciones se conservan. El notebook 02 contiene una sección final con la interpretación revisada. Una reejecución del reporte programático puede regenerar el documento de fase; la revisión persistida permite conservar el cierre científico sin alterar los datos del experimento.
