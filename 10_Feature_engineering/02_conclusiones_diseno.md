# Conclusiones — diseño y diagnóstico de características

## Alcance y decisión

Se implementaron y diagnosticaron **siete familias, con 38 características nuevas**, sobre las **117 043 filas de desarrollo** y los 14 predictores originales. La ejecución `FE_DISENO_20261130_182802_035968` corresponde al **30/11/2026, 13:28, hora de Lima**. No se entrenaron modelos ni se accedió al holdout local, al test de Kaggle o al train original completo.

**El diseño está listo para revisión y posterior autorización del screening.** No se seleccionaron familias ganadoras, no se eliminaron columnas y no se inició el notebook 02. Las asociaciones observadas motivan experimentos; no demuestran utilidad incremental ni causalidad.

## 1. Representaciones implementadas

| Familia | Características nuevas | Contenido | Predictores con esta familia sola |
|---|---:|---|---:|
| F01 | 1 | Indicador de edad 80 | 15 |
| F02 | 1 | Cercanía al pico histórico de llamadas anteriores | 15 |
| F03 | 8 | Cuatro estados anterior → actual, para llamadas y MB | 22 |
| F04 | 4 | Diferencias con signo, aritméticas y de log1p | 18 |
| F05 | 13 | Tres segmentos y diez interacciones explícitas | 27 |
| F06 | 5 | Totales por unidad, proporciones actuales y número de tráficos positivos | 19 |
| F07 | 6 | Log1p de cuatro tráficos, recarga anterior y antigüedad | 20 en adición; 14 en sustitución |

Activar todas las familias produce **52 predictores en adición** o **46 en sustitución F07**. La sustitución elimina únicamente las seis originales indicadas y conserva sus logaritmos. Las otras familias se calculan desde las originales, independientemente del modo y del orden de activación. No hay combinaciones adicionales de interacciones.

Las cinco referencias experimentales quedaron verificadas contra las tablas y huellas históricas:

| Referencia | ROC AUC CV medio |
|---|---:|
| XGBP_06 | 0.918722741 |
| CAT_07 | 0.918559486 |
| LGB_06 | 0.918361444 |
| MLP_S | 0.913315117 |
| Horizontal 85/15 | 0.918987914 |

Estos valores son referencias congeladas, no resultados de entrenamientos realizados durante el diseño.

## 2. Anomalías y relaciones entre representaciones

**Observaciones:** `ES_EDAD_80` recupera **35 296 filas, 30.16 %**, con 75.77 % de recarga. `ES_PICO_LLAMADAS_ANTERIORES` recupera **49 225 filas, 42.06 %**, con 96.56 % de recarga. Se reprodujeron exactamente los conteos del segundo EDA utilizando `np.isclose(..., atol=0.000001, rtol=0)`; todos los casos del pico pertenecen a clientes nuevos.

El pico y `NUEVO_X_MB_TRAFICO_ANTERIOR_CERO` tienen Spearman **0.994881**. El pico y la activación de MB tienen **0.971083**. Son representaciones muy próximas en esta muestra, aunque no idénticas; podrían compartir un patrón de composición o procesamiento previo.

**Hipótesis abierta:** la edad 80 y el decimal repetido podrían corresponder a topes, códigos, imputación u otros tratamientos previos. El diagnóstico no identifica ese mecanismo ni su disponibilidad temporal. No se sustituyó edad 80 por faltante ni se recodificó el pico.

## 3. Actividad e interacciones: heterogeneidad descriptiva

| Estado | Clientes | Tasa de recarga |
|---|---:|---:|
| Llamadas 0 → 0 | 5 938 | 4.55 % |
| Llamadas 0 → positivo | 560 | 44.11 % |
| Llamadas positivo → 0 | 3 165 | 17.44 % |
| Llamadas positivo → positivo | 107 380 | 84.23 % |
| MB 0 → 0 | 10 646 | 17.70 % |
| MB 0 → positivo | 48 599 | 96.37 % |
| MB positivo → 0 | 2 432 | 10.69 % |
| MB positivo → positivo | 55 366 | 76.82 % |

**Observación:** 48 190 de los 48 599 casos de activación de MB son nuevos. Su tasa de recarga es 96.71 %, frente a 49.77 % en medios —221 casos— y 63.83 % en antiguos —188 casos—. Para inactividad persistente de MB, la tasa es 80.72 % en nuevos, 4.49 % en medios y 15.49 % en antiguos. Un mismo estado registrado tiene asociaciones diferentes entre poblaciones.

**Inferencia descriptiva:** las tasas globales de actividad reflejan en parte la composición por antigüedad. Esto respalda mantener la hipótesis de heterogeneidad y evaluar interacciones explícitas, sin afirmar que un modelo global con las originales no pueda aprenderlas.

Algunas interacciones tienen poco soporte: nuevo × llamadas anteriores cero solo reúne **234 clientes**, con 47.01 % de recarga; nuevo × llamadas actuales cero reúne **574**. Las tablas conservan positivos, negativos, tamaños y seis intersecciones. Una asociación estimada en una población pequeña no tiene la misma precisión que en las grandes; no se eliminaron estos indicadores automáticamente.

## 4. Variación, intensidad y colas

`PROP_MB_ACTUALES` presenta Spearman marginal **0.562736** con RECARGA; `DELTA_LOG_MB`, **0.457778**; y `DELTA_MB`, **0.429756**. Son señales descriptivas de separación, no evidencia suficiente de aporte sobre los 14 predictores. `DELTA_LOG_SEGUNDOS` tiene asociación marginal pequeña (**0.013952**), lo que tampoco descarta interacciones o utilidad conjunta.

En el pico, la mediana de `DELTA_SEGUNDOS` es **−23 181.67 segundos**, frente a **−2** fuera de él. La mediana de proporción actual de llamadas es **0.165928**, frente a **0.461528** fuera del pico. No se interpretan estos contrastes automáticamente como abandono o reducción real de consumo: el origen de la variable anterior permanece abierto y los estratos también tienen distinta composición.

Las cuatro representaciones de llamadas analizadas dentro del pico tienen el mismo Spearman aproximado con RECARGA (**−0.003487**). Allí la cantidad anterior es prácticamente constante y estas fórmulas conservan casi el mismo orden del consumo actual. Esto explica una redundancia de ranking condicionada al estrato; no demuestra inutilidad global ni causalidad.

Hay **5 938 totales de llamadas nulos** y **10 646 totales de MB nulos**. Sus proporciones se asignan a cero explícitamente. Sin embargo, las proporciones cero abarcan 9 103 y 13 078 filas respectivamente, porque incluyen también actividad exclusivamente anterior. La proporción por sí sola no distingue ambos estados; se conservan las originales y los indicadores de F03.

No aparecen NaN ni infinitos en los predictores construidos. Persisten colas largas: `TOTAL_SEGUNDOS` alcanza **3 977 686**. F07 comprime los cuatro máximos de tráfico a aproximadamente **13.12–14.53** en escala log1p, pero no elimina colas de otras familias: los deltas crudos y totales siguen en sus unidades si se activan conjuntamente. Los gráficos usan una escala visual con signo, sin cambiar valores ni excluir extremos.

## 5. Redundancias y límites de representación

- Cada grupo de cuatro estados de tráfico suma uno; los tres segmentos de antigüedad también. Añadir un intercepto a todos esos indicadores introduce dependencia lineal exacta.
- `N_ACTIVIDADES_POSITIVAS` es una combinación algebraica de los ocho estados de F03.
- Los deltas logarítmicos son diferencias de columnas de F07, con error observado cero.
- Totales y deltas permiten reconstruir cada tráfico original; los errores de punto flotante observados no superan aproximadamente **1.2e-10** en las identidades revisadas.
- Cada log1p conserva el ranking de su original: Spearman **1** en las seis parejas. La transformación puede cambiar la facilidad de aprendizaje sin añadir información.
- Se identificaron **12 pares con |Spearman| ≥ 0.95**, incluyendo las seis parejas original/logaritmo. No se detectaron columnas completas idénticas entre las 52 representaciones; igualdad de rangos no equivale a igualdad de valores.

Las redundancias algebraicas son propiedades del diseño; las correlaciones altas adicionales son hechos de esta muestra. Ninguno se convirtió automáticamente en una regla de eliminación. Los indicadores constantes dentro de un segmento tienen correlación no definida; esos NaN estadísticos no son faltantes creados en los predictores.

## 6. Prioridad de hipótesis para una evaluación posterior

**Hipótesis, todavía sin contrastar predictivamente:**

1. **F05 y F03:** las interacciones y estados podrían facilitar la representación de asociaciones que cambian con antigüedad. Los conteos pequeños y la fuerte relación entre algunas columnas exigen valorar estabilidad por fold.
2. **F07 para MLP_S:** la compresión de escala podría mejorar su representación. La modalidad inicial de screening sería adición; sustitución sigue siendo una variante adicional explícita pendiente de autorización. No se ha elegido una modalidad ganadora.
3. **F02 y F01:** indicadores económicos de construir para evaluar anomalías ya documentadas. La asociación marginal pequeña de edad 80 no descarta aportes condicionales, y la alta asociación del pico no garantiza ganancia incremental.
4. **F04 y F06:** cambios y composición podrían facilitar relaciones temporales. Conviene interpretar especialmente las variables de llamadas junto con la sensibilidad al pico y medir si ayudan al blending aunque no mejoren el modelo individual.

Esta prioridad organiza la discusión y el costo esperado, no selecciona variables con base en RECARGA. Se conservan las siete familias para el screening autorizado posterior.

## 7. Calidad, trazabilidad y cierre

Los **19 controles agrupados pasaron**, incluyendo 128 subconjuntos × dos modalidades sobre casos sintéticos. Se verificaron exclusión de ID/RECARGA, conservación exacta de las originales, número y orden de filas, fórmulas, independencia de familias, nombres únicos, esquemas estables, dominios, transiciones, denominadores cero y ejecución por filas/lotes. Los casos no válidos —NaN, infinito, negativo, indicador fuera de dominio o desbordamiento— producen errores explícitos; no se ajustó una limpieza implícita.

La ejecución conserva catálogo, 11 configuraciones con esquemas, tablas de las 52 variables y 12 poblaciones, frecuencias, intervalos descriptivos, redundancias, **53 gráficos**, controles y manifiesto de integridad. Los folds se recuperaron de su archivo histórico y se verificó la correspondencia de ID y etiquetas. Las transformaciones no aprenden parámetros y no requieren RECARGA.

Todo el diseño proviene de información ya disponible. Las hipótesis nacen de EDA y diagnósticos realizados sobre desarrollo reutilizado; no se elimina ese antecedente ni se demuestra disponibilidad temporal real. Si luego se necesitan imputaciones, escalado u otras transformaciones aprendidas, deberán ajustarse exclusivamente dentro del entrenamiento elegible de cada fold.

**La sesión termina aquí.** El roadmap queda documentado: 02 screening —28 combinaciones familia-modelo—, 03 combinación de familias, 04 ablación, 05 finalistas/aporte al ensemble y fase 11 reoptimización selectiva. No se crearon ni ejecutaron esos experimentos.

Evidencia: [notebook ejecutado](notebooks/01_diseno_features.ipynb), [módulo de características](soporte/feature_engineering.py), [README](README.md) y [resultados](00_resultados/FE_DISENO_20261130_182802_035968/).
