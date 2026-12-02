# Fase 13 — Conclusiones del benchmark computacional

Esta fase inaugura la línea de investigación posterior al concurso. Se caracteriza el teacher W00300 congelado; no se entrena ni destila ningún modelo.

Ejecución: `13_Benchmark_computacional/00_resultados/TEACHER_20261201_170529_036133`. Se usan los 117 043 registros de desarrollo, permutados con semilla 130042 y sin leer RECARGA. Los batches son prefijos de esa permutación.

## Observaciones: tamaño y estructura

Los siete modelos y los dos archivos de preprocesamiento ocupan **9,402,434 bytes (8.967 MiB)**. El pipeline persistido, incluida configuración y código propio necesario, ocupa **9,507,336 bytes (9.067 MiB)**. Se excluyen Python, bibliotecas nativas, CUDA, datos, predicciones, recibos y registros de investigación; no es el tamaño de un contenedor desplegable.

XGBoost contiene 1500 árboles; los tres CatBoost tienen 600 cada uno y LightGBM 300. Cada red tiene 3969 parámetros entrenables. Los nodos de CatBoost son el árbol binario expandido equivalente: su almacenamiento real aprovecha árboles simétricos. Parámetros neuronales y nodos no son unidades equivalentes.

## Observaciones: latencia y throughput

| Escenario | Batch | Mediana (ms) | p95 (ms) | Observaciones/s | µs/observación |
|---|---:|---:|---:|---:|---:|
| CPU | 1 | 11.7532 | 13.2434 | 85.1 | 11753.2000 |
| CPU | 32 | 14.0232 | 17.0602 | 2281.9 | 438.2250 |
| CPU | 128 | 14.6821 | 16.0664 | 8718.1 | 114.7039 |
| CPU | 512 | 19.9024 | 23.6431 | 25725.5 | 38.8719 |
| CPU | 1024 | 25.2351 | 26.6605 | 40578.5 | 24.6436 |
| CPU | 8192 | 94.5589 | 103.6910 | 86633.9 | 11.5428 |
| CPU | 117043 | 977.1315 | 996.0421 | 119782.2 | 8.3485 |
| Hibrido | 1 | 19.0358 | 20.8960 | 52.5 | 19035.8000 |
| Hibrido | 32 | 18.3155 | 20.1569 | 1747.1 | 572.3609 |
| Hibrido | 128 | 16.5092 | 19.2530 | 7753.3 | 128.9777 |
| Hibrido | 512 | 21.6044 | 24.4461 | 23698.8 | 42.1962 |
| Hibrido | 1024 | 25.5029 | 27.8726 | 40152.2 | 24.9052 |
| Hibrido | 8192 | 72.6916 | 74.4308 | 112695.2 | 8.8735 |
| Hibrido | 117043 | 653.3300 | 700.8018 | 179148.4 | 5.5820 |

Las cifras son tiempos de pared síncronos con modelos residentes, un proceso, llamadas secuenciales y cuatro hilos por biblioteca. No representan un servicio bajo concurrencia o una prueba de carga. Hay cinco calentamientos por operación y 30 repeticiones hasta 1024, diez desde 8192. p95 y p99, especialmente con diez datos, son estimaciones poco precisas. El throughput es batch/mediana; no es la media de throughputs individuales.

## Observaciones e inferencias: etapas y componentes

- CPU, batch 1: características 6.7287 ms; razón respecto al E2E 57.25 %. Mayor llamada individual: X1, 0.9850 ms (37.4 % de la suma de APIs individuales).
- CPU, batch 117043: características 88.3786 ms; razón respecto al E2E 9.04 %. Mayor llamada individual: X1, 480.5894 ms (59.0 % de la suma de APIs individuales).
- Hibrido, batch 1: características 6.9218 ms; razón respecto al E2E 36.36 %. Mayor llamada individual: X1, 7.0450 ms (76.1 % de la suma de APIs individuales).
- Hibrido, batch 117043: características 100.5289 ms; razón respecto al E2E 15.39 %. Mayor llamada individual: L1, 284.5836 ms (74.4 % de la suma de APIs individuales).

Las etapas se miden por separado sobre entradas preparadas: sus medianas no tienen por qué sumar el E2E. La razón FE/E2E es descriptiva, no una descomposición causal. El E2E construye cuatro representaciones una vez; F06 sirve a C3 y L1, F04+F06 a C1 y C2. Las redes comparten el preprocesamiento y tensor de entrada porque los preprocesadores persistidos tienen idéntico SHA-256. Las predicciones de cada red siguen siendo distintas.

En XGBoost la API recibe Pandas en CPU y usa el predictor del dispositivo seleccionado. En híbrido hay fallback documentado a DMatrix: conversiones, transferencias internas y devolución CPU quedan dentro de `inferencia_API_inclusiva`. No se publica un tiempo puro de cómputo CUDA ni un H2D separado para X1. Los H2D/D2H explícitos corresponden a PyTorch; en salida_host también se incluyen conversiones float64 de los otros modelos. No hay CuPy en el entorno y no se instala. La comparación caracteriza este pipeline existente; no establece el máximo rendimiento posible de XGBoost CUDA.

## Observaciones: memoria y carga

| Escenario | Batch | RSS modelos (MiB) | Incremento al cargar (MiB) | Pico RSS (MiB) | Δ pico inferencia (MiB) | Pico PyTorch asignada/reservada (MiB) | GPU total pico NVML (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 1 | 850.93 | 184.41 | 854.90 | 3.95 | 0.00/0.00 | 541.96 |
| CPU | 117043 | 850.93 | 184.41 | 1016.76 | 151.77 | 0.00/0.00 | 541.96 |
| Hibrido | 1 | 867.14 | 96.15 | 1022.43 | 155.27 | 33.04/34.00 | 641.96 |
| Hibrido | 117043 | 867.14 | 96.15 | 1201.64 | 146.92 | 50.83/72.00 | 699.96 |

Se utilizaron 16 procesos independientes: uno por componente/ensemble y escenario. Cada proceso contiene solo el objetivo correspondiente, sus dependencias y la tabla de desarrollo. Los siete batches se recorren en orden creciente, con tres inferencias por batch; se libera la caché PyTorch entre batches, pero no se reinicia el allocator nativo de las otras bibliotecas. Por ello los baselines de batches sucesivos pueden incorporar cachés anteriores.

RAM = RSS/working set del proceso, con base después de importar bibliotecas y leer desarrollo; el incremento al cargar no equivale al tamaño en disco ni al total del proceso. Se muestrea RSS y NVML nominalmente cada 5 ms, conservando los intervalos realmente observados y las muestras. Los picos muy breves pueden no capturarse. PyTorch ofrece picos del allocator con mayor resolución, pero no contabiliza las asignaciones de XGBoost o del driver. Memoria reservada y asignada no se suman. NVML informa uso de toda la placa, incluido escritorio y otros procesos: no se atribuye al teacher. La VRAM privada total del proceso bajo WDDM no está disponible con esta instrumentación. No se suman picos individuales para estimar el ensemble: W00300 se mide directamente.

Los tiempos de carga constan aparte, incluyendo lectura, deserialización, preprocesadores y traslado del modelo cuando corresponde. Son cargas en procesos nuevos con posible caché del sistema operativo; no son latencias de disco frío. La carga de CUDA/bibliotecas y el arranque del intérprete no forman parte de la inferencia residente.

## Observaciones: entrenamiento histórico

| Etapa | Suma registrada de ajuste (s) |
|---|---:|
| CV_configuracion_elegida | 455.629 |
| definitivo | 72.085 |
| local | 59.403 |

CV contiene cinco folds de las siete configuraciones seleccionadas; en MLP `ajuste` ya incluye selección interna + reajuste, por lo que no se vuelven a sumar esas columnas. Local y definitivo corresponden a siete ajustes congelados cada uno, con épocas ya fijadas. Son sumas de tiempos de componentes, no tiempos CPU agregados ni un nuevo cronometraje controlado de entrenamiento. Dispositivos y fuentes originales se conservan por fila.

El costo de investigación se recupera parcialmente para los tres runs únicos de procedencia (screening, combinación de familias y reoptimización). Incluye candidatos descartados. Las sumas de esos runs no se añaden a las de CV seleccionada porque se solapan. No existe aquí un total fiable del costo de todas las fases históricas, ejecución humana, intentos fallidos o compilación. Se identifican como no disponibles; no se reconstruyen mediante nuevos entrenamientos.

## Referencias predictivas y control numérico

AUC CV 0.920350647439; AUC OOF agrupado 0.920322733; AUC holdout 0.925073841319; Log Loss holdout 0.250861756509; Brier holdout 0.072034772249. Son referencias históricas de evaluaciones reutilizadas, no una nueva estimación independiente. No se vuelven a consultar etiquetas reservadas.

Se contrastan los adaptadores CPU/híbrido y distintos batches contra la ruta oficial de inferencia de los modelos persistidos aplicada a 8192 observaciones de desarrollo. Los deltas máximos por componente y ensemble constan en `metricas_equivalencia.csv`, con tolerancia absoluta 2e-6, sin ocultar diferencias menores. La referencia no usa OOF ni predicciones de Kaggle. Esta comprobación no mide calidad predictiva en datos nuevos.

## Inferencias e hipótesis para la siguiente fase

En esta ejecución el escenario híbrido reduce la mediana E2E en los batches [8192, 117043]. Esto depende del costo fijo, tamaño de batch, ruta de XGBoost y hardware; no se extrapola automáticamente a otros despliegues.

La destilación podría eliminar la ejecución de varios boosters, las cuatro representaciones y/o sus transformaciones, y parte del costo de carga. No elimina necesariamente las transferencias ni todo el preprocesamiento: dependerá de las entradas y dispositivo del student. No se ha medido todavía ningún ahorro real de destilación.

Los futuros students deben compararse con exactamente los mismos IDs, batches, warmup, repeticiones, cuatro hilos, API de salida CPU, escenarios, sincronización y proceso de memoria. Registrar AUC/Log Loss/Brier en un protocolo predictivo independiente que se autorice después, delta respecto al teacher, tamaño, p50/p95 E2E, throughput, carga, pico RSS y VRAM con igual cobertura. Evitar una única cifra de speedup que mezcle escenarios o batches.

Como hipótesis de trabajo se propone investigar una reducción ≥5× del payload persistido, ≥2× de latencia E2E para batch 1 y ≥2× de throughput en batch 8192, manteniendo una pérdida de AUC ≤0.001 en el protocolo predictivo futuro. Son objetivos cuantitativos, no resultados ni garantías. Para RAM debe fijarse una meta sobre incremento atribuible al modelo, no sobre toda la infraestructura de PyTorch; para VRAM se necesita mejorar la atribución al proceso antes de fijar una meta fiable.

## Interferencias y limitaciones

Se conservan CPU-segundos consumidos por otros procesos durante cada escenario en los archivos `interferencia_*.json`. Incluyen escritorio, servicios y el proceso padre; no se concluye ausencia de interferencia por no ver actividad. No se deshabilitan servicios ni se fija afinidad, frecuencia de CPU/GPU o modo energético. Los escenarios se ejecutan secuencialmente, CPU y luego híbrido; los casos dentro de cada escenario se aleatorizan de forma determinista. La variabilidad y posibles derivas térmicas/de caché son parte de las limitaciones de este benchmark de escritorio.

No se construye una frontera de Pareto sin students, no se implementa destilación y no se inicia la fase siguiente.

## Revisión de los resultados observados

**Observaciones.** La diferencia máxima de X1 al pasar de la ruta CUDA a CPU fue 1.6391e-6; en las redes fue como máximo 1.4901e-7 entre los dispositivos/batches examinados. Para W00300, los máximos fueron 3.2447e-7 en CPU y 2.6822e-8 en híbrido. Son diferencias numéricas pequeñas, dentro de la tolerancia preestablecida de 2e-6, no igualdad bit a bit entre backends. Los archivos del teacher permanecieron intactos.

El modo híbrido mejora el throughput E2E observado aproximadamente 1.30× en batch 8192 y 1.50× en el conjunto completo. Para batch 1, CPU tiene menor latencia. La diferencia en batch 1024 es pequeña y no justifica afirmar una ventaja estable de un dispositivo.

En el batch completo, X1 pasó de 480.59 ms de API en CPU a 33.54 ms en híbrido, con conversiones internas incluidas. Las pequeñas MLP no muestran aceleración en esa llamada: N1/N2 registran 6.22/6.43 ms en CPU y 7.54/7.62 ms en híbrido. **Inferencia:** la mejora global de GPU se asocia principalmente a XGBoost, no a una ventaja universal de CUDA para todas las redes. En híbrido, L1 registra 284.58 ms y concentra el 74.4 % de la suma de llamadas individuales de inferencia; esto lo identifica como un costo relevante para estudiar compresión del ensemble, sin excluir componentes ni cambiar pesos.

**Limitaciones observadas.** En los registros brutos, `System Idle Process` (PID 0) es tiempo ocioso y **no representa interferencia**. Excluyéndolo de la interpretación, durante CPU se registraron 21.98 CPU-segundos de `System`, 4.50 de `sqlservr.exe` y actividad de ChatGPT. Durante híbrido, `svchost.exe` acumuló 55.44 CPU-segundos y `System` 19.23. Son tiempos de CPU acumulados, no tiempos de pared ni porcentajes de utilización. Esta actividad de fondo impide atribuir todas las diferencias entre escenarios exclusivamente al hardware; los resultados son una referencia de escritorio, no una prueba en servidor dedicado.

El intervalo mediano real de los muestreadores varió entre 5.29 y 17.32 ms; el máximo observado fue 21.94 ms. Por ello los picos RSS/NVML son **picos observados**, sin garantía de capturar ráfagas más breves. El incremento de RAM del primer forward híbrido también incluye inicializaciones/cachés nativas; no es únicamente el tamaño de los pesos neuronales. La carga de modelos/preprocesadores sumó 0.2574 s en CPU y 0.2564 s en híbrido en los procesos temporales, sin incluir arranque del intérprete/bibliotecas y sin afirmar disco frío.

**Hipótesis cuantitativas para futuros students.** La meta exploratoria de 5× de compresión equivale a un payload ≤1.79 MiB; reducir a la mitad la latencia individual CPU equivale a ≤5.88 ms. Duplicar throughput en batch 8192 equivale a ≥173 mil observaciones/s en CPU o ≥225 mil en híbrido. Cada meta debe compararse con su propio escenario y acompañarse de una pérdida de AUC ≤0.001 en un protocolo predictivo posterior autorizado. No son requisitos ya demostrados ni se infiere todavía una frontera de Pareto.
