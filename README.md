# Desafío de Programación 2026-2

Diplomatura de Data Analytics — Fundamentos de Machine Learning.

El objetivo es predecir la probabilidad de que un cliente prepago realice una recarga de cualquier monto durante los próximos 30 días. La evaluación utiliza **ROC AUC**.

- [Competencia en Kaggle](https://www.kaggle.com/competitions/desafio-de-programacion-2026-2).
- [Enlace de invitación](https://www.kaggle.com/t/35c6e520120d48ca944ea3d70bfe59d7).
- Organizador: Luis Muroya.
- Cierre observado en Kaggle: **2 de diciembre de 2026 a las 19:00, hora de Lima**.
- Entrega: CSV con columnas `ID,RECARGA`, donde `RECARGA` es la probabilidad de la clase 1.

## Prioridades y estado

1. **ROC AUC > 0.80:** alcanzado en validación cruzada y en el holdout local (0.885735); SUB_001 obtuvo 0.884 en Kaggle.
2. **Aprender machine learning:** en progreso; se completaron dos iteraciones de EDA, diagnóstico OOF y comparaciones de árboles, Random Forest y boosting.
3. **Competir por el mejor resultado:** primera submission verificada; continúa el benchmarking en la fase 06.

El modelamiento básico y su cierre operativo están completados. El holdout se evaluó una sola vez y SUB_001 fue aceptada y puntuada por Kaggle. La actividad académica sigue pendiente de la entrega del notebook mediante el buzón de la PUCP.

## Resultados del baseline

Los modelos se compararon mediante cinco particiones estratificadas comunes, con mezcla y semilla 42, utilizando únicamente el nuevo entrenamiento y sus 14 predictores originales.

| Modelo | AUC medio de validación cruzada | Desviación entre particiones | AUC mínimo |
|---|---:|---:|---:|
| Referencia constante | 0.500000 | 0.000000 | 0.500000 |
| Regresión logística | 0.836905 | 0.002442 | 0.834138 |
| Árbol pequeño | **0.880587** | 0.003189 | 0.876243 |

Ambos modelos predictivos superaron 0.80 en todas las particiones. El árbol de profundidad máxima 5 es la mejor referencia de esta fase básica. La mejor configuración global evaluada posteriormente es LightGBM GBDT, con AUC CV medio **0.918190**; véase la [fase 06](06_Modelos_avanzados/README.md). Estos AUC de desarrollo no son puntajes de Kaggle.

Los resultados, sus interpretaciones y las hipótesis para continuar se recopilan en [02_conclusiones.md](04_Modelamiento_basico/02_conclusiones.md).

## Primera submission verificada — SUB_001

- Fecha de ejecución: **23/11/2026 13:56, hora de Lima**.
- Modelo: `DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, random_state=42)`, con los 14 predictores originales.
- Evaluación única: entrenamiento con **117 043** filas y holdout de **29 261** filas.
- ROC AUC del holdout: **0.885734892772**; CV previamente registrado: **0.880587**; diferencia holdout menos CV: **+0.005147892772**.
- La condición estricta de AUC > 0.80 se cumplió. Un modelo nuevo se reentrenó con las **146 304** filas etiquetadas originales y produjo **62 702** probabilidades.
- Kaggle: identificador **58791609**, estado **COMPLETE**, puntuación pública **0.884**. Se efectuó **una sola submission**.
- El modelo final persistido se recargó y reprodujo las probabilidades del CSV con diferencia máxima **0.0**, bajo tolerancia absoluta **1e-12** y relativa **0**.

Artefactos de [SUB_001](99_Submissions/SUB_001/):

| Archivo | Contenido |
|---|---|
| [holdout_model.joblib](99_Submissions/SUB_001/holdout_model.joblib) | Árbol entrenado en el 80 %, usado para evaluar el holdout |
| [final_model.joblib](99_Submissions/SUB_001/final_model.joblib) | Modelo exacto reentrenado con el 100 % y utilizado para el envío |
| [SUB_001.csv](99_Submissions/SUB_001/SUB_001.csv) | CSV exacto enviado a Kaggle |
| [submission_manifest.json](99_Submissions/SUB_001/submission_manifest.json) | Métricas, procedencia, rutas, estado y hashes SHA-256 |
| [run_sub001.py](99_Submissions/SUB_001/run_sub001.py) | Código de verificación, evaluación única, reentrenamiento y persistencia |
| [kaggle_verification.json](99_Submissions/SUB_001/kaggle_verification.json) | Evidencia de las consultas oficiales del resultado |

La carpeta incluye configuración efectiva, versiones, esquema y orden de características, predicciones del holdout, comprobación de reproducibilidad y respuesta del envío. Un fallo de codificación de consola posterior al envío se resolvió consultando su estado, sin volver a enviar; queda registrado en `operational_events.json`.

Los scripts operativos tienen protecciones para evitar repetir la evaluación y el envío. No se deben volver a ejecutar como un experimento. Los notebooks y las conclusiones de fases anteriores permanecen intactos.

## Estructura del proyecto

```text
desafio-kaggle/
├── .venv/
├── 00_data/
│   ├── raw/                           # Originales y diccionario
│   └── split_80_20/                   # Datos separados y trazabilidad
├── 00_trazabilidad/                   # Inventarios, migración y verificaciones
├── 01_EDA_primera_iteracion/
│   ├── 01_exploracion_datos.ipynb
│   └── 02_conclusiones.md
├── 02_Train_test_split/
│   └── 01_train_test_split.ipynb
├── 03_EDA_segunda_iteracion/
│   ├── 01_eda_segunda_iteracion.ipynb
│   └── 02_conclusiones.md
├── 04_Modelamiento_basico/
│   ├── 01_modelamiento_basico.ipynb
│   └── 02_conclusiones.md
├── 05_Evaluacion_errores_SUB_001/
│   ├── 00_archivo/                    # Diagnósticos anteriores
│   ├── 00_resultados/                 # Predicciones OOF, métricas y procedencia
│   ├── 01_diagnostico_roc_SUB_001.ipynb
│   └── metricas_oof.py                # Funciones auxiliares importables
├── 06_Modelos_avanzados/
│   ├── README.md                      # Índice de experimentos y estado
│   ├── notebooks/                     # 01 árboles/RF, 02 boosting, 03 alternativas
│   └── 00_resultados/                 # Ejecuciones históricas y predicciones OOF
├── 99_Submissions/
│   └── SUB_001/                       # Modelos, CSV enviado, código y manifiesto
├── scripts/                          # Preparación de Git y verificación sin entrenar
├── .gitignore
├── .gitattributes
├── requirements.txt
└── README.md
```

## Convención de nombres y referencias

Las carpetas de fases conservan su secuencia (`01_` a `06_`) y cada una cuenta con un README de navegación. Las fases pequeñas mantienen sus notebooks y conclusiones en su ubicación original. La fase 06 agrupa tres notebooks bajo `notebooks/`, con prefijos `01_`, `02_` y `03_` según su orden. Las carpetas auxiliares existentes conservan `00_`, como `00_archivo` y `00_resultados`. Los módulos Python mantienen nombres importables y descriptivos, como `metricas_oof.py`.

Las submissions se organizan en `99_Submissions/SUB_XXX`; modelos, CSV y metadatos conservan sus nombres de función para mantener estables los identificadores de artefactos. Los registros originales de SUB_001 y las versiones anteriores a la reparación de referencias se conservan en `99_Submissions/SUB_001/00_historial/20261124_nomenclatura`. Los manifiestos actuales registran la migración y las huellas vigentes sin cambiar modelos, datos ni resultados.

El [diagnóstico OOF ampliado](05_Evaluacion_errores_SUB_001/01_diagnostico_roc_SUB_001.ipynb) utiliza probabilidades congeladas de `00_resultados` y requiere `metricas_oof.py` en su carpeta. Su ejecución actual calcula diagnósticos, sin volver a entrenar modelos.

## Datos y convención de nombres

Los originales permanecen en `00_data/raw`: `train.csv` contiene 146 304 filas con objetivo conocido, `test.csv` contiene 62 702 filas sin etiquetas y `submission.csv` es el ejemplo de entrega. El [diccionario](00_data/raw/diccionario_columnas.md) recoge las definiciones proporcionadas.

La separación 80/20 es estratificada por `RECARGA`, con semilla 42:

| Archivo en `00_data/split_80_20` | Origen | Filas | Función |
|---|---|---:|---|
| `train.csv` | 80 % del train original | 117 043 | Segundo EDA, entrenamiento y validación cruzada |
| `test.csv` | 20 % del train original | 29 261 | Holdout evaluado una sola vez para SUB_001; no usar para optimizar |
| `val.csv` | Test original de Kaggle | 62 702 | Predicciones para el concurso; no tiene etiquetas |
| `submission.csv` | Ejemplo original | 62 702 | Referencia del formato; sus probabilidades no son respuestas reales |

**`val.csv` es una convención del proyecto: no es un conjunto de validación local y no permite calcular AUC.** La carpeta de separación también incluye el diccionario, un README y metadatos con parámetros, versiones y huellas de archivos.

## Entorno y uso

Se utiliza una `.venv` con **Python 3.13.3**. Desde la raíz del desafío, en PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

La instalación solo es necesaria al preparar o sincronizar el entorno. En VS Code, se debe seleccionar como kernel el Python de `.venv`.

Los notebooks están organizados para ejecutarse manualmente de arriba hacia abajo. La ejecución de las celdas de entrenamiento ajusta modelos en memoria. El notebook de separación escribe los datos derivados y se detiene si la carpeta de destino ya existe; no es necesario repetir esa fase para continuar el proyecto.

## Git, archivos locales y comprobaciones

El primer commit de este repositorio representa un proyecto que ya estaba en marcha: SUB_001 estaba completada y las primeras comparaciones de modelos ya tenían resultados. Los dos commits técnicos previos de la refactorización se conservan en un respaldo local, documentado en el [registro de la base Git](00_trazabilidad/20261124_base_git.json). Para preparar el filtro en otra copia, desde la raíz:

```powershell
python scripts/preparar_git.py
python scripts/verificar_estructura.py
```

El filtro de Git conserva el código y el texto de los notebooks, omitiendo outputs y metadatos locales únicamente en la versión que se guarda en Git. Los notebooks de trabajo mantienen sus resultados. Se versionan configuraciones, documentación, manifiestos y métricas agregadas; se excluyen credenciales, CSV por observación, datos originales y derivados, modelos, entornos y cachés.

Una copia local de los 91 archivos previos está en `.local_backups/20261124_pre_refactor.zip`. El [registro estructural](00_trazabilidad/README.md) contiene inventarios, mapa de movimientos, manifiestos anteriores y verificaciones. No se deben repetir los scripts operativos de SUB_001 para comprobar rutas.

Los hashes científicos se refieren a los archivos locales completos. Una copia obtenida solo de Git no incluye datasets, modelos, OOF individuales ni outputs históricos; para restaurar ese estado se necesitan sus copias autorizadas. La comprobación estructural no equivale a reproducir entrenamientos completos.

## Recorrido completado

- **Primer EDA:** estructura, calidad básica, balance de clases, distribuciones y comparación de originales. [Conclusiones](01_EDA_primera_iteracion/02_conclusiones.md).
- **Separación:** reserva del test local y definición de funciones de cada archivo. [Notebook](02_Train_test_split/01_train_test_split.ipynb).
- **Segundo EDA:** antigüedad y actividad, concentración de llamadas anteriores, edad 80, canal, ceros y extremos. Las intuiciones de negocio se registraron como hipótesis. [Conclusiones](03_EDA_segunda_iteracion/02_conclusiones.md).
- **Modelamiento básico:** referencia constante, regresión logística y árbol pequeño, con evaluación comparable y revisión de estabilidad. [Notebook y resultados](04_Modelamiento_basico/01_modelamiento_basico.ipynb).
- **Diagnóstico OOF:** discriminación por segmento, pérdidas probabilísticas y comparación dentro y entre grupos. [Índice](05_Evaluacion_errores_SUB_001/README.md).
- **Modelos avanzados:** árboles de distintas profundidades, RF y tres bibliotecas de boosting. LightGBM GBDT obtuvo AUC CV 0.918190, CatBoost 0.917689 y XGBoost 0.917621. [Índice y resultados](06_Modelos_avanzados/README.md).

## Continuidad de la próxima sesión

El siguiente experimento preparado es [bosques paralelos de XGBoost, Extra Trees y LightGBM DART](06_Modelos_avanzados/notebooks/03_bosques_paralelos_extra_trees_y_dart.ipynb), todavía sin ejecutar. Mantiene los cinco folds originales y compara con las referencias guardadas, sin consultar el holdout. XGBoost puede usar CUDA; DART y Extra Trees utilizan CPU. No hace falta compilar bibliotecas para continuar.

Se priorizan mejora esperada, costo de implementación, tiempo de entrenamiento y aprendizaje. Las hipótesis pendientes incluyen:

- Modelos con mayor capacidad para relaciones no lineales.
- Segmentación por antigüedad frente a modelos globales e interacciones.
- Representaciones de edad 80 y del valor concentrado de llamadas anteriores.
- Patrones de ceros y cambios de actividad entre períodos.
- Variantes con y sin columnas anteriores y tratamientos de extremos.

Los análisis exploratorios adicionales se retomarán cuando ayuden a diseñar o interpretar estos experimentos. Las mejoras se compararán mediante validación cruzada dentro del entrenamiento de desarrollo. El holdout ya fue evaluado para SUB_001 y no se utilizará para optimizar; tampoco debe presentarse una nueva consulta sobre él como una evaluación final intacta. El modelo operativo de SUB_001 ya incorpora esas filas en el reentrenamiento completo. Futuras submissions serán decisiones separadas.

**Pendiente académico:** entregar el notebook mediante el buzón de la PUCP. El envío a Kaggle no sustituye esa entrega.

## Supuestos y documentación

Se interpreta cada fila como un cliente independiente y se asumen poblaciones comparables. No hay fechas disponibles para una validación temporal. El primer EDA examinó las etiquetas del train original completo; la separación posterior limita nuevas consultas al test reservado, pero no elimina esa exposición inicial.

Las conclusiones distinguen hallazgos, intuiciones e hipótesis de experimentación, con redacción neutra. Las concentraciones de edad 80 y llamadas anteriores continúan documentadas como patrones de origen abierto.
