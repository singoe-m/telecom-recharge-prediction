# Conclusiones — optimización de ponderaciones XGBP_06 + MLP_S

La ejecución `PESOS_MLPS_20261130_144052_952531` comenzó el **30/11/2026 a las 09:40, hora de Lima**. Se evaluaron **41 ponderaciones distintas**: 21 puntos gruesos entre 0 y 1, con paso 0.05, y 20 puntos nuevos en el refinamiento con paso 0.01. Se utilizaron exclusivamente las OOF congeladas de 117 043 observaciones y los cinco folds históricos. No se reentrenaron modelos ni se consultaron holdout o test de Kaggle. La búsqueda, los diagnósticos, el bootstrap y la persistencia duraron aproximadamente **31.7 segundos**, más las comprobaciones del notebook.

## Observaciones: curva completa y regiones refinadas

La búsqueda gruesa identificó una región competitiva alrededor del 20 % de MLP_S. Las reglas predefinidas condujeron a refinar el intervalo **[0.05, 0.30]**. No aparecieron otras regiones competitivas separadas bajo esos criterios. Esto describe la rejilla observada; no demuestra unimodalidad de la función de AUC entre puntos no evaluados.

El máximo observado es **w = 0.17**, con **AUC CV medio 0.918994218**. El 18 % alcanza **0.918994190**: la diferencia es solo **0.000000029**, sin una relevancia práctica establecida. El refinamiento mejora al punto grueso 20 % en aproximadamente **0.000004058** de AUC. Es una meseta estrecha en valor de AUC, no una evidencia de que 17 % sea un óptimo poblacional identificable con precisión.

![Curva completa de AUC](00_resultados/PESOS_MLPS_20261130_144052_952531/graficos/01_auc_intervalo_completo.png)

## Diez mejores configuraciones observadas

Se ordenan por AUC CV medio, con log loss como desempate exacto. El peso es la proporción de MLP_S; el resto corresponde a XGBP_06. La desviación entre folds usa ddof=1. El baseline 90/10 obtiene 0.918947014.

| Peso MLP_S | AUC CV medio | DE | Delta AUC vs 90/10 | Log loss OOF | Brier OOF | Folds mejora |
|---|---:|---:|---:|---:|---:|---:|
| 17 % | 0.918994218 | 0.002799 | +0.000047204 | 0.259982 | 0.074678 | 5/5 |
| 18 % | 0.918994190 | 0.002798 | +0.000047175 | 0.260007 | 0.074684 | 5/5 |
| 19 % | 0.918993305 | 0.002798 | +0.000046291 | 0.260035 | 0.074691 | 5/5 |
| 16 % | 0.918993129 | 0.002798 | +0.000046115 | 0.259959 | 0.074673 | 5/5 |
| 20 % | 0.918990161 | 0.002797 | +0.000043147 | 0.260066 | 0.074699 | 5/5 |
| **15 %** | **0.918987914** | **0.002796** | **+0.000040900** | **0.259940** | **0.074669** | **5/5** |
| 21 % | 0.918985851 | 0.002795 | +0.000038836 | 0.260100 | 0.074708 | 5/5 |
| 14 % | 0.918983469 | 0.002796 | +0.000036455 | 0.259924 | 0.074665 | 5/5 |
| 22 % | 0.918979475 | 0.002795 | +0.000032461 | 0.260137 | 0.074717 | 4/5 |
| 13 % | 0.918976967 | 0.002796 | +0.000029953 | 0.259911 | 0.074663 | 5/5 |

Las cifras con nueve decimales permiten auditar el ranking; no atribuyen a esa precisión una certeza estadística equivalente. Las tablas persistidas contienen todos los puntos, sus AUC por fold y AUC agrupados.

## Estabilidad del máximo y candidata recomendada

Los mejores pesos retrospectivos de los folds 1–5 son **22 %, 15 %, 16 %, 17 % y 19 %**, respectivamente. No hay un máximo idéntico en las cinco particiones. Esos óptimos se calculan sobre las mismas rejillas y no son pesos que se apliquen por fold.

La región que cumple simultáneamente las reglas predefinidas es **15–21 % de MLP_S**, a paso 0.01:

- AUC medio a no más de 0.00001 del máximo observado.
- Regret máximo por fold no superior a 0.00005. El regret es la diferencia respecto del mejor AUC observado en ese fold; no es un intervalo de confianza.

Dentro de esa región, la regla de menor log loss recomienda **85 % XGBP_06 + 15 % MLP_S**. No fue necesario utilizar la alternativa prevista para una intersección vacía. La candidata sacrifica **0.000006305** de AUC medio frente al máximo del 17 %, mantiene mejora frente a 90/10 en los cinco folds y reduce las pérdidas respecto del 17 %.

Su regret máximo por fold es aproximadamente **0.00003221**, frente a **0.00001351** del máximo puntual. Por tanto, la candidata no minimiza el peor regret dentro de la región: cumple el margen de estabilidad fijado y luego prioriza menor log loss. No se atribuye una estabilidad absoluta superior al 17 % en todos los criterios.

**Inferencia:** es más defendible hablar de una región competitiva que identificar 17 % como un peso exacto generalizable. El 15 % es una candidata de compromiso según reglas explícitas, no una estimación independiente de rendimiento ni el máximo puntual.

## Discriminación frente a calidad probabilística

| Configuración | AUC CV medio | AUC OOF agrupado | Log loss OOF | Brier OOF |
|---|---:|---:|---:|---:|
| XGBP_06 individual | 0.918722741 | 0.918704870 | 0.260044395 | 0.074718566 |
| Baseline 90/10 | 0.918947014 | 0.918929718 | **0.259890511** | **0.074661824** |
| **Candidata 85/15** | **0.918987914** | **0.918972028** | 0.259940244 | 0.074668579 |
| Máximo observado 83/17 | 0.918994218 | 0.918977824 | 0.259981702 | 0.074677837 |
| Referencia 80/20 | 0.918990161 | 0.918972453 | 0.260066160 | 0.074698750 |
| MLP_S individual | 0.913315117 | 0.913116868 | 0.273063521 | 0.078366149 |

La candidata mejora el AUC CV frente a XGBP_06 individual por **0.000265172** y frente a 90/10 por **0.000040900**. Sin embargo, frente a 90/10 empeora log loss en **0.000049733** y Brier en **0.000006754**. Frente al booster individual, sí mejora las tres métricas.

El mínimo log loss de la rejilla ocurre con **9 % de MLP_S** (0.259890141) y el mínimo Brier con **11 %** (0.074661302). Estas dos referencias son cercanas al baseline 90/10 y no coinciden con el máximo de AUC. El objetivo principal favorece más participación neuronal que las pérdidas probabilísticas. No existe un peso que domine todos los criterios examinados.

La desventaja probabilística no se interpreta exclusivamente como descalibración: log loss y Brier combinan aspectos de calibración y resolución. No se aplicó calibración adicional.

## Poblaciones y descomposición del AUC

Se conservan los segmentos originales, sin cambiar pesos por grupo. La candidata 85/15 obtiene:

| Población | AUC OOF | Delta AUC vs 90/10 | Delta log loss | Delta Brier |
|---|---:|---:|---:|---:|
| Nuevos | 0.816018 | +0.000026 | +0.000020 | +0.000007 |
| Medios | 0.912873 | +0.000025 | +0.000231 | +0.000039 |
| Antiguos | 0.887322 | +0.000141 | −0.000051 | −0.000019 |
| EDAD=80 | 0.923974 | +0.000024 | +0.000069 | +0.000006 |
| Otras edades | 0.916297 | +0.000053 | +0.000041 | +0.000007 |

Los tamaños, positivos, negativos y prevalencias se incluyen en el notebook y en `metricas_por_segmento.csv`, junto con las seis intersecciones. Todos los segmentos examinados contienen ambas clases.

El AUC mejora en los cinco grupos principales, con mayor incremento en antiguos. La mejora no es uniforme en las intersecciones: cae en **EDAD=80 × nuevos** (−0.000068), **EDAD=80 × antiguos** (−0.000012) y **otras edades × medios** (−0.000018). Otras edades × antiguos mejora en +0.000196. La mayor pérdida probabilística aparece en medios; no hay justificación para afirmar mejora por cliente o por población en todos los sentidos.

Por antigüedad, **74.68 % de los pares positivo–negativo** pertenecen a grupos distintos. Entre 90/10 y 85/15, el AUC condicionado a pares del mismo grupo aumenta aproximadamente de **0.877630 a 0.877702**, y entre grupos de **0.932932 a 0.932964**. Las contribuciones ponderadas aumentan alrededor de **0.000018** dentro y **0.000024** entre grupos; suman el cambio de AUC agrupado de **0.00004231**. No es una media simple de AUC de segmentos ni un efecto causal de antigüedad.

**Hipótesis pendiente:** parte del aporte adicional podría proceder de corregir ordenamientos entre antiguos o entre grupos de comportamiento. El diagnóstico no identifica el mecanismo y no demuestra que redes especializadas, pesos por segmento o gating aporten mejora.

## Bootstrap pareado: alcance y limitaciones

Se reutilizaron 1 000 réplicas, semilla 31042, con remuestreo pareado por fold y clase. Se calcularon intervalos percentiles para ambos candidatos frente a 90/10:

| Candidato | Delta | Estimación | Intervalo 95 % condicional |
|---|---|---:|---:|
| 85/15 | AUC CV medio | +0.00004090 | [+0.000005, +0.000081] |
| 85/15 | Log loss OOF | +0.00004973 | [−0.000002, +0.000099] |
| 85/15 | Brier OOF | +0.00000675 | [−0.000011, +0.000024] |
| 83/17 | AUC CV medio | +0.00004720 | [−0.000002, +0.000104] |
| 83/17 | Log loss OOF | +0.00009119 | [+0.000019, +0.000160] |
| 83/17 | Brier OOF | +0.00001601 | [−0.000008, +0.000040] |

La candidata del 15 % tiene menor delta puntual de AUC pero también menor variación del delta en este remuestreo que el 17 %. Que un intervalo incluya cero y otro no **no constituye una comparación estadística entre ambos candidatos**. La recomendación no se eligió a partir de esos intervalos: procede de la regla predefinida de región y pérdidas.

Los intervalos son **condicionales a estas OOF congeladas**. No corrigen el sesgo de seleccionar pesos y modelos con las mismas etiquetas, ni reflejan nuevas inicializaciones o entrenamiento de los modelos base. Los folds tienen entrenamientos solapados y las filas se tratan como independientes. No son intervalos de generalización de todo el procedimiento, ni pruebas ajustadas por todas las comparaciones realizadas. La evidencia sobre el pequeño incremento frente a 90/10 debe leerse con esas limitaciones, incluso donde el intervalo condicional no cruza cero.

## Recomendación y validación posterior

Se recomienda **85 % XGBP_06 + 15 % MLP_S como candidata para el siguiente baseline experimental**, priorizando AUC y evitando perseguir la diferencia prácticamente indistinguible entre 17 % y 18 %. La región 15–21 % es competitiva bajo los umbrales descriptivos usados. El baseline 90/10 se conserva como referencia probabilística fuerte: sus pérdidas son menores que las de la candidata.

Conviene **detener aquí el afinamiento de pesos**: pasos menores que 0.01 no tienen respaldo por la magnitud de las diferencias observadas. El mayor retorno siguiente consiste en comprobar la estabilidad del procedimiento, no en maximizar más decimales sobre estas OOF.

Una validación posterior puede congelar 85/15 y contrastarlo con 90/10 en observaciones genuinamente no utilizadas, si están disponibles. Si se evalúa una selección de pesos, un diseño anidado debe aislar tanto los ajustes base como la selección dentro de cada entrenamiento externo; seleccionar sobre cuatro columnas/particiones de las actuales OOF no garantiza ese aislamiento. El test local ya tuvo exposición histórica y no se debe presentar como una nueva reserva independiente. Ninguna de estas validaciones se ejecutó aquí.

El resultado demuestra una **meseta prometedora en desarrollo reutilizado**, no superioridad futura ni una expectativa garantizada de mejorar el puntaje de Kaggle. No se realizó una submission, commit o push.

Evidencia: [notebook 03](notebooks/03_optimizacion_ponderaciones_ensemble.ipynb), [resultados completos](00_resultados/PESOS_MLPS_20261130_144052_952531/), [configuración](00_resultados/PESOS_MLPS_20261130_144052_952531/configuracion.json), [manifiesto utilizado por el notebook](00_resultados/PESOS_MLPS_20261130_144052_952531/manifiesto.json), [deltas emparejados](00_resultados/PESOS_MLPS_20261130_144052_952531/diferencias_pareadas_vs_90_10.csv) y [descomposición del AUC](00_resultados/PESOS_MLPS_20261130_144052_952531/metricas_descomposicion_auc.csv).
