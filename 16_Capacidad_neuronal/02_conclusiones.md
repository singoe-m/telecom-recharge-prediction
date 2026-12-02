# Fase 16 — Capacidad neuronal y cierre de investigación

## Resultado observado y decisión congelada

Se completaron **30 ajustes nuevos**, sin volver a entrenar MLP_S, los controles ni los teachers históricos. Se seleccionó **MLP_L (28→256→128→1, 40 449 parámetros)**, α=0.75, T=4, Dropout=0.20, AdamW LR=0.001 y weight decay=0.0001, batch 512 y 56 épocas. Se conservan tres semillas en evaluación y **20001 prefijada** para el único reajuste definitivo.

| arquitectura | parametros | auc_cv_media | auc_oof_media | log_loss_oof_media | brier_oof_media | DE_semillas |
| --- | --- | --- | --- | --- | --- | --- |
| MLP_S | 3969 | 0.919265786 | 0.919112706 | 0.259858556 | 0.074522598 | 0.000122795 |
| MLP_M | 12033 | 0.919719637 | 0.919650965 | 0.258760643 | 0.074213782 | 0.000092092 |
| MLP_L | 40449 | 0.919843458 | 0.919782504 | 0.258475452 | 0.074157803 | 0.000052282 |

Los AUC CV son medias de cinco folds y después de tres semillas. Las pérdidas y AUC OOF se calculan sobre cada OOF completa y después se promedian sus métricas; **no se promedian predicciones entre semillas**. DE corresponde a las tres medias CV, no a quince observaciones independientes. Teacher: AUC CV 0.920350647439, OOF 0.920322733391, Log Loss 0.257417599, Brier 0.073874382.

MLP_L mejora a S en **0.000577671**, en 14/15 pares fold-semilla, y a M en **0.000123821**, en 12/15 pares. La diferencia media L−M es negativa en el fold 1 y positiva en los restantes cuatro, tras promediar semillas. Es el máximo numérico y la excepción predefinida a favor del menor ancho no se activa. También obtiene menores Log Loss, Brier y error de fidelidad globales.

La brecha con W00300 es **0.000507189922**. Se incumple el límite de 0.0005 por **0.000007189922**: el objetivo de retención **no se declara alcanzado**. Dos semillas lo alcanzan individualmente; no se selecciona ninguna por ello. Respecto al control supervisado histórico, se recupera 79.53% de la brecha al usar el cociente entre medias; la media de los cocientes pareados por semilla es 79.41%. Son resúmenes descriptivos diferentes.

## Poblaciones y fidelidad

| poblacion | MLP_S | MLP_M | MLP_L | W00300 |
| --- | --- | --- | --- | --- |
| Antiguos | 0.887442 | 0.888386 | 0.888440 | 0.890205 |
| EDAD=80 | 0.923943 | 0.924748 | 0.924777 | 0.925062 |
| EDAD=80 \| Nuevos | 0.835951 | 0.837561 | 0.837208 | 0.837241 |
| Medios | 0.913823 | 0.914604 | 0.914868 | 0.915336 |
| Nuevos | 0.815687 | 0.816660 | 0.817231 | 0.816794 |
| Otras edades | 0.916537 | 0.916917 | 0.917092 | 0.917751 |
| Pico llamadas anteriores | 0.700799 | 0.702454 | 0.703463 | 0.702681 |

Son AUC OOF dentro de cada población, promediados entre semillas para students. Los tamaños, positivos, negativos, prevalencia, pérdidas y todas las intersecciones están en `metricas_poblaciones_vs_teacher.csv` y `metricas_poblaciones.csv`. No se compara el AUC entre poblaciones como si midiera dificultad sobre una escala común: sus distribuciones y pares positivo-negativo difieren.

**Observación:** L mejora a S en las poblaciones principales y en las seis intersecciones de antigüedad y edad. Frente a M, L retrocede levemente en EDAD=80/clientes nuevos (≈−0.000353); el beneficio no es universal. Nuevos y el pico de llamadas conservan AUC menores y desbalance considerable. El AUC global incluye comparaciones entre poblaciones y puede ser alto sin resolver todos sus pares internos.

**Observación:** el MSE respecto al teacher pasa de 0.000702030 (S) a 0.000441582 (L), el MAE de 0.0146707 a 0.0110516 y KL teacher→student de 0.00244258 a 0.00145413. Mayor fidelidad acompaña a la mejora predictiva, sin demostrar igualdad de funciones.

**Inferencia:** bajo esta configuración y presupuesto, el ancho limita parcialmente el desempeño de S. **Hipótesis compatible:** más capacidad representa mejor las relaciones transferidas. Falta un control supervisado de igual ancho; no puede atribuirse toda la mejora frente al control S a knowledge distillation ni separar por completo capacidad y efecto de los targets.

## Convergencia y generalización

No se consultó la validación externa durante los 56 pasos de época ni se seleccionaron checkpoints. Las BCE diagnósticas se calcularon sobre entrenamiento con Dropout desactivado y T=1; no son pérdidas de validación. En L, BCE real media baja de 0.277736 a 0.250223; BCE frente al teacher baja de 0.277514 a 0.261097. Esta última casi se estabiliza entre épocas 28 y 56 (0.261168→0.261097), mientras la real sigue descendiendo. No hubo pérdidas no finitas.

La pérdida efectiva con T=4 no es comparable por magnitud a una BCE T=1 debido al factor T². Las curvas estables no descartan sobreajuste. La evaluación OOF muestra mejora general, pero no establece la curva de generalización por época, dado que el fold externo se mantuvo aislado hasta el final.

## Costo computacional observado

CPU Ryzen 5 7600, cuatro hilos, mismo desarrollo permutado con semilla 130042, cinco calentamientos y 30/10/10 repeticiones. E2E incluye características, imputación, escalado, conversión a tensor, MLP y sigmoid; excluye lectura, importaciones y carga inicial.

| Arquitectura | batch1_ms | batch8192_ms | completo_s | filas_s |
| --- | --- | --- | --- | --- |
| MLP_L | 2.355 | 10.283 | 0.096646 | 1,211,042 |
| MLP_M | 2.351 | 7.766 | 0.080186 | 1,459,646 |
| MLP_S | 2.372 | 6.475 | 0.069123 | 1,693,248 |

El representante de cada ancho es semilla 20001/fold1, fijado antes de observar métricas. Los payloads S/M/L con preprocesador ocupan 21 482 / 53 546 / 167 210 bytes. El student definitivo ocupa **167,210 bytes**, con factor **56.23×** frente a los **9 402 434 bytes** del payload histórico del teacher. Se distinguen payload binario, código/configuración y archivos de trazabilidad; estos últimos no son todos necesarios para inferir.

Referencia histórica CPU teacher: 11.753 ms por fila individual, 94.559 ms para 8192 y 0.977132 s para 117043. L registra alrededor de 5× menos latencia individual y 10× más throughput en esta comparación entre sesiones. No es un experimento simultáneo controlado ni un SLA. Las diferencias pequeñas entre S/M/L para batch 1 no justifican un ranking de velocidad; el costo fijo del pipeline domina ese tamaño.

Los procesos independientes de memoria registran para L un incremento de carga de **1.31 MiB**, pico RSS de **749.12 MiB** y aumento durante el lote completo de **97.75 MiB**. RSS incluye runtime, bibliotecas, datos y allocators: no equivale a tamaño del modelo. El muestreo solicitado es 5 ms, pero los intervalos reales medianos registrados varían aproximadamente entre 6.6 y 16.0 ms; los batches pequeños tienen solo 3–4 muestras y pueden omitirse picos breves. Los lotes crecientes pueden retener memoria. No se suman picos individuales ni se equipara la compresión en disco con ahorro proporcional de RAM.

M y L acumulan 262.72 y 266.46 s de entrenamiento con diagnósticos; S reutiliza 251.85 s históricos. No incluyen toda la lectura, reconstrucción de órdenes, persistencia y evaluación. Los 28 ajustes definitivos de teacher acumulan **198.031 s**; el único student final, **24.255 s** incluyendo diagnósticos. No se combinan estos valores como medición del costo total histórico de investigación.


### Benchmark adicional del student definitivo

Se midió la instancia final, sin entrenamientos adicionales: mediana E2E CPU **2.343 ms** en batch1, **8.755 ms** para8192 y **0.103723 s** para117043, equivalentes a **1.128 millones de filas/s**. El mismo protocolo se conserva en `99_Submissions/SUB_005/benchmark_cpu/`, con mediciones individuales. Son datos adicionales a los representantes CV; no se mezclan sus repeticiones. Incremento de carga RSS≈1.41MiB, pico de proceso≈728.69MiB, incremento en el lote completo≈77.11MiB. La variación frente al representante CV ilustra la sensibilidad de tiempos y allocators a la sesión.

CPU reproduce la inferencia CUDA dentro de1e-6 (diferencia máxima1.1920928955078125e-7). La recarga en el mismo dispositivo mantiene diferencia0.0. Las funciones de pérdida a T=1 y T=4 y las probabilidades temperadas coinciden exactamente con fase15 en el control matemático; no se ajustaron modelos en esa prueba. Los IDs coinciden con la plantilla oficial.

## SUB_005 y controles

La selección se congeló a las 2026-12-02T13:26:17.551099+00:00 y el contexto completo comenzó a las 2026-12-02T13:27:20.846733+00:00. Los cuatro teachers finales se entrenaron sobre el 75 % de 146304 filas y generaron un target por fila exclusivamente fuera de muestra. Se verificaron exclusión de índices/IDs, preprocesadores locales y parámetros exactos de W00300. No se usaron probabilidades in-sample del teacher definitivo de SUB_004.

Se ajustó un único student L sobre todas las filas etiquetadas, con 56 épocas y semilla 20001; el test oficial solo se transformó y predijo a T=1. El CSV contiene 62702 IDs únicos en el orden oficial y probabilidades finitas en [0,1]. Diferencia máxima tras recarga del modelo y preprocesador: **0.0**. SHA-256: `4c9fe5f2f6d186f6a986ea12f7b740d7edc00f30df9bbd2d808a52fcc3c874af`.

Estado de Kaggle: **COMPLETE**; puntaje público **0.920**; referencia **59256227**. El registro de envío documenta el único intento; no se modificaron decisiones según su score ni se solicitaron cambios de selección de SUB_004. Los modelos, parámetros y CSV de SUB_004 conservan sus hashes; la única modificación autorizada es ampliar `Solucion_final.ipynb`, conservando su procedimiento original bajo un control opcional. Sus snapshots históricos siguen siendo evidencia de su versión original.

Presupuesto consumido: **30 + 28 + 1 = 59 ajustes**. Ninguna referencia reentrenada durante la exploración; ningún ensemble de students; ningún checkpoint o semilla seleccionado con evaluación externa. La generación del CSV en el notebook no envía automáticamente a Kaggle.

## Limitaciones y cierre

El desarrollo fue reutilizado en decisiones históricas y los folds comparten observaciones de entrenamiento. Los quince pares no son independientes; no se afirma significación por su recuento. El antiguo holdout tuvo exposición previa y no constituye una evaluación independiente intacta; ahora se usa en el reajuste final. No hay validación temporal y la evidencia procede de un único dataset. Transferir 56 épocas a una muestra mayor es una regla congelada, no una nueva selección validada.

**Conclusión respaldada:** ampliar el ancho mejora el student bajo el protocolo estudiado y permite una solución mucho más compacta que W00300, con una pequeña brecha predictiva remanente. **Pendiente de validación:** generalización en otras poblaciones, fechas, datasets y entornos de servicio, así como atribución causal entre capacidad y destilación. No se abren nuevas rondas para cerrar los últimos 0.000007190 de AUC.

Queda **cerrada oficialmente la investigación del diplomado**. SUB_004 permanece como referencia competitiva y SUB_005 como demostración de compresión. No se inició otra fase ni se ejecutaron commit o push.
