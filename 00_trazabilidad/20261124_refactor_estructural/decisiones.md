# Decisiones de la refactorización estructural

Se preservan las fases 01 a 06 y el contenedor operativo 99. No se renumeran ni mezclan etapas. Se traslada únicamente el grupo de tres notebooks de fase 06 a `notebooks/`; las fases de uno o dos documentos mantienen su estructura. Cada fase incorpora un README breve de navegación.

`00_resultados`, los identificadores RUN/BOOST, los datos y las submissions mantienen su ubicación. Renombrarlos tendría poco valor frente al costo de modificar su procedencia. Las rutas de los notebooks trasladados se actualizan en sus exportaciones futuras y manifiestos actuales; el hash de RUN se actualiza también en el manifiesto BOOST que lo referencia. Los originales de esos manifiestos y del README se conservan junto al mapa de migración.

La repetición entre notebooks se revisó: detección de raíz, validación de hashes, folds, bucles de estimadores y persistencia. Aunque existe repetición, esos bloques registran decisiones específicas del experimento. No se extraen nuevos componentes durante esta operación porque se añadirían dependencias sin poder afirmar equivalencia completa del entrenamiento. El módulo `metricas_oof.py` ya reúne las métricas del diagnóstico y mantiene su ruta e interfaz.

Git se inicia localmente después de guardar un inventario completo y una copia ZIP de los 91 archivos originales. Se establecen referencias antes y después de los cambios. No se configura un remoto ni se publica contenido. El filtro `notebook-source` elimina outputs del contenido incorporado a Git, conservándolos en disco. Las métricas agregadas y configuraciones se versionan; las predicciones por ID, datasets, modelos y copias completas quedan fuera del historial. No se añadieron paquetes ni frameworks.

## Alcance de la comprobación

Se verifican hashes, conservación de outputs, cambios limitados de código a rutas, asignación original de folds, correspondencia por ID, métricas sobre probabilidades congeladas, importación del módulo de diagnóstico y de los boosters, carga de modelos existentes y reproducción del CSV de SUB_001 con datos sin etiqueta. No se ajustan modelos ni se consultan etiquetas del holdout para evaluar. La lectura de los bytes del holdout se limita a verificar su integridad.

No se afirma reproducibilidad completa de los entrenamientos: no se reentrenan ni árboles ni ensambles. Las versiones históricas, semillas y parámetros se conservan; las diferencias futuras de hardware o biblioteca pueden cambiar resultados.

El log loss de los cinco folds de XGBoost se calculó originalmente sobre `predict_proba` de tipo `float32`; las probabilidades se incorporaron luego al array OOF `float64`. Recalcular directamente desde el CSV como `float64` produce diferencias de aproximadamente 1e-8. Se reprodujeron los valores históricos usando `float32`, con tolerancia absoluta 1e-12. No se reescribieron métricas. También se respetaron los índices numéricos exportados en los CSV del diagnóstico.

## Límites y recuperación

- Los notebooks guardados en Git no incluyen outputs; sus hashes difieren de los archivos completos locales a los que se refieren los manifiestos. Para restaurar la evidencia completa se necesitan también esas copias locales autorizadas.
- El ZIP de `.local_backups` protege frente a errores de esta reorganización, pero no frente a la pérdida del equipo. Git tampoco sustituye un respaldo de modelos, datos y OOF excluidos.
- Algunos metadatos históricos conservan rutas absolutas de este equipo. Los notebooks activos derivan la raíz desde su carpeta de trabajo; las rutas absolutas históricas no se reescriben como si correspondieran a nuevas ejecuciones.
- Los snapshots de `00_historial` y `originales` se mantienen como evidencia de su estructura de origen. Sus enlaces relativos no se evalúan como navegación vigente.
- La compilación GPU de LightGBM fue descartada antes de esta refactorización; no se reintroduce. El notebook 03 sigue sin ejecutar, con XGBoost CUDA opcional y DART/Extra Trees en CPU.
- No fue necesario detener kernels: los tres traslados pudieron realizarse sin bloqueos.

Para continuar el benchmarking, abrir `06_Modelos_avanzados/notebooks/03_bosques_paralelos_extra_trees_y_dart.ipynb` con la venv existente. No regenerar el split ni ejecutar scripts operativos de SUB_001.
