# Fase 13 — Benchmark computacional del teacher

Primera fase de la línea de investigación posterior al concurso. Se caracteriza **W00300**, el ensemble definitivo persistido de SUB_004, para establecer una referencia computacional reutilizable antes de estudiar knowledge distillation. No se entrena, optimiza ni destila ningún modelo.

## Ejecución y fuentes

Ejecutar [01_benchmark_teacher.ipynb](notebooks/01_benchmark_teacher.ipynb) con el entorno existente del proyecto. No contiene instalaciones. Requiere los siete modelos definitivos de `99_Submissions/SUB_004/modelos/`, configuración y recibos originales, módulos aprobados de características y MLP, y exclusivamente `00_data/split_80_20/train.csv` como datos de benchmark. Ese archivo es desarrollo; se leen ID y predictores, **sin RECARGA**. No se abren el holdout ni el test de Kaggle.

La fase verifica huellas antes de deserializar, recupera esquemas, parámetros, épocas y pesos, y protege todos los archivos originales de SUB_004 con una instantánea de integridad. La instantánea incluye los artefactos y la documentación de SUB_004. Los modelos se cargan en memoria: la selección de CPU/CUDA solo modifica las copias residentes. No se guardan modelos nuevos.

El notebook crea una carpeta `00_resultados/TEACHER_<fecha_UTC>/` por ejecución. El benchmark completo puede tardar varios minutos y consume CPU/GPU. El resultado de la ejecución revisada y sus cifras se encuentran en [02_conclusiones.md](02_conclusiones.md). Reejecutar genera mediciones nuevas y actualiza ese documento; los runs anteriores se conservan.

## Protocolo temporal congelado

- Desarrollo completo: 117 043 filas, permutación NumPy con semilla **130042**. Los batches son prefijos de la misma permutación: 1, 32, 128, 512, 1024, 8192 y 117043. Se guardan IDs y huella; los IDs por observación permanecen fuera de Git.
- Escenarios **CPU** y **Hibrido**. CPU ejecuta todo en CPU; híbrido usa RTX 3070 para XGBoost y MLP, CPU para CatBoost/LightGBM. Cuatro hilos por biblioteca, ejecución secuencial, sin precisión mixta ni TF32.
- Cinco calentamientos por operación. Treinta mediciones hasta batch 1024 y diez desde 8192. Reloj monotónico `perf_counter_ns`, con sincronización de todo el dispositivo CUDA antes y después de cada intervalo híbrido. No se resta un costo estimado del reloj ni se comparan lanzamientos asíncronos con cómputo CPU completado.
- Se miden siete componentes y el ensemble. Los casos se barajan determinísticamente dentro de cada escenario; los escenarios se ejecutan CPU y después híbrido. Los modelos permanecen residentes. La carga se registra por separado y no se considera disco frío.
- Etapas: características, preprocesamiento cuando corresponde, entrada de tensores, inferencia de API, salida host y combinación solo para el ensemble. El extremo a extremo se cronometra **separadamente**, desde DataFrame de entrada hasta probabilidades float64 en CPU. No incluye I/O CSV, red, carga o construcción de respuestas de un servicio.
- Se construyen cuatro representaciones únicas, compartiendo F04+F06 y F06 entre sus consumidores. N1 y N2 comparten un preprocesador/tensor solo al comprobar SHA idéntico. Las predicciones de los modelos nunca se comparten ni sustituyen.

Las etapas condicionadas a entradas preparadas y sus medianas no se suman para inventar una latencia E2E. Los porcentajes FE/E2E y participación de llamadas individuales son razones descriptivas con denominadores explícitos. El percentil 99 de diez observaciones no es una estimación precisa de latencia de cola.

### Límite de instrumentación de XGBoost

Se conserva la ruta `predict_proba(DataFrame)` del teacher. En CUDA la biblioteca realiza fallback a DMatrix ante entradas CPU; las conversiones y transferencias internas quedan dentro de **inferencia_API_inclusiva**. No hay CuPy instalado y no se agrega una dependencia. Por tanto el H2D y D2H explícitos corresponden a las MLP; no se declara aislado el tiempo puro de cómputo CUDA de XGBoost. Esta es una caracterización reproducible del pipeline disponible, no un benchmark del mejor predictor GPU imaginable.

## Memoria y aislamiento

Dieciséis procesos independientes (dos escenarios × ocho objetivos) evitan sumar picos de componentes o acumular todos los modelos al medir uno solo. Cada proceso recorre los siete batches en orden creciente y realiza tres inferencias por batch, sin entrenamiento. Las medidas temporales usan procesos distintos y no tienen el muestreador de memoria activo.

- **RAM:** RSS/working set mediante psutil. Se registran base de bibliotecas/datos, incremento al cargar, pico durante carga, baseline por batch, pico durante inferencia e incremento sobre ese baseline. No es memoria privada comprometida ni una medida directa del tamaño lógico de los objetos.
- **PyTorch CUDA:** memoria asignada/reservada y sus picos. Reservada contiene asignada; no se suman. No incluye asignaciones de XGBoost ni todo el contexto del driver.
- **NVML existente en el driver:** uso global de VRAM de la placa. Incluye escritorio, proceso padre y otros procesos. No se atribuye ese total al teacher; VRAM privada completa del proceso bajo WDDM se declara **no disponible**.
- RSS y NVML se muestrean nominalmente cada **5 ms** con un hilo; se guardan muestras e intervalos reales. Los picos breves pueden no capturarse. El hilo puede perturbar estas ejecuciones de memoria, que no se usan para latencia.
- Antes de cada batch de memoria se ejecutan GC y `torch.cuda.empty_cache()`. Los allocators nativos de otras bibliotecas pueden retener memoria de batches anteriores; se registran baselines por batch. El pico real del ensemble se mide directamente.

Se registran procesos externos con CPU consumida durante cada escenario, sin detener servicios ni asumir una máquina dedicada. No se fija afinidad, frecuencia, energía o temperatura. No se afirma causalidad a partir de una única ejecución de escritorio.

## Costos y referencias históricas

Los tiempos de CV de las siete configuraciones se recuperan de los tres runs de procedencia, verificando sus manifiestos. Para MLP, `segundos_ajuste` ya contiene selección interna más reajuste; esos campos no se suman dos veces. Se conservan tiempos por fold, componente, dispositivo y fuente. Los recibos de la fase 12 proporcionan ajuste local y definitivo sin volver a leer etiquetas reservadas.

Los tres runs completos incluyen investigación de candidatos descartados; ese costo parcial se informa por separado y se solapa con CV seleccionada. No se conoce un costo total fiable de todas las fases, intentos fallidos o trabajo humano.

AUC CV **0.920350647439**, AUC OOF **0.920322733**, AUC holdout **0.925073841319**, Log Loss holdout **0.250861756509** y Brier holdout **0.072034772249** son referencias históricas. El control de predicción nuevo aplica la ruta original del teacher a desarrollo y compara dispositivos/batches (atol 2e-6), sin medir rendimiento predictivo nuevo.

## Infraestructura y artefactos

- `soporte/motor.py`: configuración, reloj, calentamiento, repeticiones, agregación, procesos aislados y memoria.
- `soporte/teacher.py`: adaptador de solo lectura, representaciones, inferencia, integridad, estructura e historia.
- `soporte/analisis.py`: orquestación usada por el notebook, visualizaciones y documentación basada en resultados.
- `00_resultados/TEACHER_*/`: todas las mediciones individuales, resúmenes, muestras de memoria, configuraciones, versiones, controles, interferencia, gráficos, referencias históricas y manifiesto con huellas.

La interfaz del motor recibe operaciones sin argumentos que devuelven una salida; no exige clasificador ni probabilidades en [0,1]. Para un futuro student se configura `adaptador_modulo`/`adaptador_clase`, con `leer_desarrollo(config)` y `configurar(config)` en su módulo. El adaptador ofrece `aliases`, `operaciones(raw, objetivo)` y `pipeline(raw, objetivo)`; su constructor acepta escenario, objetivo, configuración y lista para registrar la carga. Regresores, redes, modelos individuales y ensembles pueden proporcionar esas operaciones sin reescribir el reloj o el muestreador. La comparación predictiva es una responsabilidad separada del adaptador de W00300.

Las mediciones tabulares agregadas y las individuales sin datos personales se guardan como `metricas_*.csv` para respetar las excepciones Git existentes. Los CSV por observación y modelos pesados siguen excluidos. No se construye una frontera de Pareto hasta disponer de students ni se inicia automáticamente otra fase.
