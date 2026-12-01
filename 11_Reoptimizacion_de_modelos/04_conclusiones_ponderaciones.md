# Conclusiones — optimización definitiva de ponderaciones

**Estado: ejecución completada y revisada.** La ejecución `PESOS_FINAL_20261201_010941_479106` comenzó el **30/11/2026 a las 20:09, hora de Lima**; el identificador utiliza UTC. Se completaron A–D para Completa, Compacta y Mínima, con **1215 vectores efectivos únicos** y cero entrenamientos, cargas de modelos o inferencias. Las siete predicciones OOF y los cinco folds históricos de desarrollo fueron las únicas entradas predictivas.

## Integridad y presupuesto

Las nueve celdas del notebook terminaron sin errores y el manifiesto no registra fallos. La auditoría independiente devolvió **PASS** para las 1215 configuraciones registradas, diez papeles de finalistas y 20 selecciones LOFO. Verificó pesos racionales/efectivos, fuentes, fórmulas y métricas de finalistas, además de reconstruir la selección en cuatro folds y sus predicciones omitidas. La revisión no amplió la búsqueda ni creó otra ejecución. No se consultaron el holdout local ni el test de Kaggle.

A evaluó 286 puntos del simplex más la referencia adicional por arquitectura. B añadió 96/97/100 configuraciones por arquitectura (límite 150); C añadió 44/8/0; D añadió 31/24/31 (límite 50). La caché compartió vectores idénticos entre arquitecturas; 17 registros reutilizaron resultados históricos. Los límites se cumplieron sin una segunda búsqueda adicional.

## 1. Máximo numérico, región estable y recomendación

La métrica principal es la **media aritmética de AUC de los cinco folds**, distinta del AUC OOF agrupado. La referencia es `H_C4_X1_L1__N4`, AUC CV **0.920310858514**.

| Papel | ID | Arquitectura | AUC CV | DE | AUC OOF | Log Loss | Brier | Delta vs multibooster | Folds favorables |
|---|---|---|---|---|---|---|---|---|---|
| maximo_numerico | W00428 | Completa | 0.920352571200 | 0.002913 | 0.920323253 | 0.257421445 | 0.073874494 | +0.000041713 | 4/5 |
| recomendada | W00300 | Completa | 0.920350647439 | 0.002923 | 0.920322733 | 0.257417599 | 0.073874382 | +0.000039789 | 5/5 |
| maximo_Minima | W01210 | Minima | 0.920311258120 | 0.002862 | 0.920282512 | 0.257518118 | 0.073901585 | +0.000000400 | 3/5 |
| robusta_Minima | W01094 | Minima | 0.920308998062 | 0.002863 | 0.920280833 | 0.257522345 | 0.073903571 | -0.000001860 | 3/5 |
| alternativa_compacta | W00763 | Compacta | 0.920323348989 | 0.002923 | 0.920295607 | 0.257422717 | 0.073874692 | +0.000012490 | 3/5 |

**Observaciones:** el máximo numérico y la mejor región estable coinciden en **W00428**, con pesos familiares CAT/XGB/LGB/MLP **39/16/22.5/22.5 %**. La recomendación predeclarada selecciona **W00300**, **37.5/20/20/22.5 %**, que cede apenas **0.000001923761** de AUC respecto al máximo, gana los cinco folds frente al multibooster y presenta Log Loss/Brier ligeramente menores.

Deltas por fold de W00300 frente al multibooster: **+0.000088534, +0.000022781, +0.000010636, +0.000027769 y +0.000049224**. Su incremento medio es **+0.000039788924**. El máximo gana cuatro folds; pierde aproximadamente **0.000000107** en el restante. No se interpreta esa pérdida ínfima como un fallo sustantivo: el conjunto de criterios, incluida la simplicidad de pesos y las pérdidas, fundamenta W00300.

La mejor cuadrícula A ya obtiene **0.920347490651**, con **40/20/20/20 %**. El refinamiento eleva el máximo solo **0.000005080549** sobre ese punto. Esto respalda detener la búsqueda: el principal beneficio observado procede de redistribuir el peso entre familias, no de perseguir decimales adicionales.

## 2. Estabilidad local y banda competitiva

| ID | Vecinos evaluados/factibles | AUC medio vecino | AUC mínimo vecino | Cobertura |
|---|---|---|---|---|
| W00300 | 12/12 | 0.920350766575 | 0.920349755064 | 100.0% |
| W00428 | 12/12 | 0.920351999789 | 0.920350976868 | 100.0% |
| W00763 | 12/12 | 0.920322368812 | 0.920321532068 | 100.0% |
| W01094 | 12/12 | 0.920308385463 | 0.920305312781 | 100.0% |
| W01210 | 5/12 | 0.920310565991 | 0.920309278445 | 41.7% |

W00428 y W00300 tienen sus **12 vecinos factibles medidos**. La media vecina de W00428 es la mayor; W00300 permanece dentro de la tolerancia predeclarada de media vecina y mejora el peor delta de fold. Su máximo deterioro entre los vecinos observados es aproximadamente **0.000000892** de AUC. La evidencia favorece una meseta local, no un máximo aislado.

**Inferencia:** distintas distribuciones cercanas de pesos producen rendimiento casi idéntico en estas OOF. Esto permite preferir un vector simple sin sacrificar una ganancia material observada. No demuestra estabilidad ante nuevos datos, semillas o reajustes.

La Compacta W00763 queda **0.000029222211** bajo el máximo y **0.000027298450** bajo la recomendación. Está ligeramente **fuera** de la banda global de 0.000025; se conserva como alternativa compacta seleccionada dentro de su propia arquitectura, sin afirmar equivalencia estadística. W00300 la supera en cuatro folds, con pérdidas algo menores.

La Mínima W01210 tiene solo 5/12 vecinos medidos (41.7 %), por lo que no satisface la regla de cobertura. Su alternativa W01094 tiene 12/12 y pesos **35/20/25/20 %**, pero queda por debajo del multibooster histórico en la media. La menor complejidad no obliga a recomendarla frente a las otras arquitecturas; siete componentes son aceptables para el concurso.

## 3. Papel de las familias y pesos internos

En la recomendación, CatBoost recibe **37.5 %**, frente a **20 % XGBoost** y **20 % LightGBM**; MLP pasa del 15 % histórico a **22.5 %**. El máximo y el mejor punto A también favorecen más peso de CAT. Es una preferencia descriptiva dentro de la búsqueda y de estas representaciones, no una necesidad universal o un óptimo continuo demostrado.

La etapa C no ofrece una mejora material de las internas. En una región completa, CAT **25/50/25 %** aporta apenas **0.000000047** sobre el promedio uniforme; en la otra región no mejora. En las dos regiones compactas, **N1/N2=50/50** sigue como máximo. Tanto W00428 como W00300 conservan **C1/C2/C3=1/3 cada una y N1/N2=1/2**. No se justifica complicar las internas con ese incremento diminuto.

Las fronteras de la cuadrícula A permiten examinar exclusiones, sin nuevas pruebas:

| Familia excluida | Mejor AUC CV en A sin esa familia |
|---|---:|
| CAT | 0.920230462053 |
| XGB | 0.920319377262 |
| LGB | 0.920307064273 |
| MLP | 0.920187455332 |

Todas quedan bajo W00300. La mejor sin XGB se acerca, pero no supera la solución completa; no se elimina una familia por su rendimiento individual ni se afirma que estos pesos cero sean la mejor exclusión posible fuera de la rejilla. El resultado respalda conservar las cuatro familias para la evaluación local posterior.

## 4. Leave-one-fold-out: señal y límites

La selección LOFO usa exclusivamente **A predefinida y la referencia inicial**, con internas históricas. No utiliza B/C/D ni regiones escogidas con cinco folds. Los empates no consultan métricas del fold omitido.

| Selección en cuatro folds | AUC CV omitido | AUC OOF del procedimiento | Delta vs multibooster | Folds favorables |
|---|---|---|---|---|
| Completa | 0.920317580193 | 0.920287313 | +0.000006722 | 4/5 |
| Compacta | 0.920285736337 | 0.920256603 | -0.000025122 | 1/5 |
| Minima | 0.920266291698 | 0.920236112 | -0.000044567 | 2/5 |
| Conjunta | 0.920317580193 | 0.920287313 | +0.000006722 | 4/5 |

La selección conjunta elige **Completa en los cinco casos**; por ello coincide exactamente con el resultado de LOFO Completa. No son dos réplicas independientes.

| Fold omitido | CAT | XGB | LGB | MLP | Delta en fold omitido |
|---|---|---|---|---|---|
| 1 | 30% | 30% | 20% | 20% | +0.000024397 |
| 2 | 40% | 20% | 20% | 20% | +0.000028388 |
| 3 | 40% | 20% | 20% | 20% | +0.000005061 |
| 4 | 40% | 10% | 30% | 20% | -0.000067073 |
| 5 | 40% | 20% | 20% | 20% | +0.000042836 |

Los pesos seleccionados varían entre **CAT 30–40 %, XGB 10–30 %, LGB 20–30 %**, con **MLP 20 % en los cinco casos**. Tres omisiones eligen 40/20/20/20. Esto es compatible con una región amplia próxima a la recomendación y con utilidad de más peso neuronal que el 15 % histórico. La cuadrícula LOFO no contiene 22.5 %, de modo que **no valida específicamente ese porcentaje**.

LOFO conjunto mejora al histórico solo **0.000006721678**, en cuatro folds, frente a **0.000039788924** de W00300 seleccionada globalmente. La distancia entre ambas medias es **0.000033067246**. Es una señal de cautela sobre cuánto beneficio puede atribuirse a selección de pesos, pero **no es una estimación insesgada del optimismo**: LOFO usa una rejilla más gruesa y no reproduce las etapas refinadas, además de heredar la selección previa de componentes y entrenamientos solapados.

Las alternativas LOFO Compacta y Mínima quedan por debajo del histórico en media. Esta observación favorece mantener Completa como recomendación exploratoria, sin convertirla en prueba de superioridad externa. El AUC OOF del procedimiento combina cinco vectores potencialmente diferentes; no representa un solo vector fijo entrenado de otra manera.

## 5. Poblaciones y discriminación

Los siguientes son AUC OOF agrupados por segmento de **W00300**. Se comparan con el multibooster histórico; los grupos se solapan y los deltas locales no se suman al cambio global.

| Segmento | n | Positivos | Negativos | Prevalencia | AUC OOF recomendado | Delta vs multibooster |
|---|---|---|---|---|---|---|
| Global | 117043 | 91513 | 25530 | 78.1875% | 0.920322733 | +0.000040829 |
| Nuevos | 52602 | 49526 | 3076 | 94.1523% | 0.816794168 | +0.000271540 |
| Medios | 28470 | 14690 | 13780 | 51.5982% | 0.915335731 | +0.000081584 |
| Antiguos | 35971 | 27297 | 8674 | 75.8861% | 0.890205344 | +0.000071342 |
| EDAD=80 | 35296 | 26744 | 8552 | 75.7706% | 0.925061958 | +0.000042490 |
| Otras edades | 81747 | 64769 | 16978 | 79.2310% | 0.917750889 | +0.000037977 |
| EDAD=80 | Nuevos | 16292 | 15199 | 1093 | 93.2912% | 0.837240761 | +0.000021851 |
| EDAD=80 | Medios | 9605 | 4693 | 4912 | 48.8600% | 0.917375838 | +0.000097041 |
| EDAD=80 | Antiguos | 9399 | 6852 | 2547 | 72.9014% | 0.891248641 | +0.000207597 |
| Otras edades | Nuevos | 36310 | 34327 | 1983 | 94.5387% | 0.805057698 | +0.000406226 |
| Otras edades | Medios | 18865 | 9997 | 8868 | 52.9923% | 0.913975467 | +0.000070375 |
| Otras edades | Antiguos | 26572 | 20445 | 6127 | 76.9419% | 0.889339278 | +0.000014840 |
| Pico llamadas anteriores | 49225 | 47532 | 1693 | 96.5607% | 0.702681071 | +0.000491154 |
| Fuera del pico | 67818 | 43981 | 23837 | 64.8515% | 0.907677685 | +0.000080685 |

**Observaciones:** el AUC recomendado mejora en los tres grupos de antigüedad, ambos grupos de edad, seis intersecciones y dentro/fuera del pico. La ganancia de nuevos es **+0.000271540** y la del pico **+0.000491154**. Las pérdidas no mejoran uniformemente: en nuevos y pico suben ligeramente respecto al multibooster, pese a mejorar el ranking. AUC y calidad probabilística son criterios distintos.

La descomposición por antigüedad conserva **25.3194 % de pares dentro de un mismo grupo y 74.6806 % entre grupos**. Del multibooster a W00300, el AUC condicional dentro pasa de **0.879772857 a 0.879899262** y entre grupos de **0.934015936 a 0.934027752**. Las contribuciones aumentan aproximadamente **0.000032005** dentro y **0.000008824** entre grupos. En esta mejora pequeña, el mayor aporte procede de la ordenación interna de las poblaciones, sin implicar un mecanismo causal.

## 6. Configuración que se recomienda congelar

**Recomendación principal: W00300, arquitectura Completa.** Pesos externos **3/8 CAT, 1/5 XGB, 1/5 LGB y 9/40 MLP**. Internas uniformes en CAT y 50/50 en MLP. La expresión directa es:

`p = (C1+C2+C3)/8 + X1/5 + L1/5 + 9*(N1+N2)/80`

| Componente | Modelo/representación | Peso exacto | Peso final |
|---|---|---|---|
| C1 | CAT_F04_F06 | 1/8 | 12.50% |
| C2 | CAT_R05_F04_F06 | 1/8 | 12.50% |
| C3 | CAT_07_F06 | 1/8 | 12.50% |
| X1 | XGBP_06_F04 | 1/5 | 20.00% |
| L1 | LGB_R01_F06 | 1/5 | 20.00% |
| N1 | MLPS_R02_F03_F07 | 9/80 | 11.25% |
| N2 | MLPS_R01_F03_F07 | 9/80 | 11.25% |

Los siete pesos son positivos y suman exactamente uno en aritmética racional. El [JSON recomendado](00_resultados/PESOS_FINAL_20261201_010941_479106/configuracion_final_recomendada.json) conserva modelo, familias, esquema, modalidad F07, parámetros completos, rutas/huellas de artefactos y vector exacto. Permite reproducir la decisión sin reoptimizarla.

**Alternativa compacta: W00763**, arquitectura Compacta, con **30 % C3, 22.5 % X1, 22.5 % L1, 12.5 % N1 y 12.5 % N2**. Sus cinco componentes y métricas quedan en el registro y selección; se conserva para comparar costo y comportamiento posterior, no como equivalente estadístico declarado.

El JSON incluye una propuesta determinista para un reajuste posterior de las redes: **56 épocas para N1 y 55 para N2**, medianas de las cinco selecciones internas históricas, con semilla **20001**, correspondiente al reajuste histórico del fold 1. No se han entrenado esas redes sobre otra muestra. La política y su ejecución deberán revisarse antes de autorizar evaluación local o reajuste final; las épocas no se eligen usando el holdout.

## 7. Respuestas a las diez preguntas

1. **Mejor distribución:** máximo observado 39/16/22.5/22.5 %; recomendación robusta 37.5/20/20/22.5 %, casi empatada y con cinco folds favorables.
2. **Peso neuronal:** 22.5 % en recomendación y máximo; LOFO predefinido elige 20 % en los cinco casos de Completa/conjunta. Se respalda una región alrededor de 20–22.5 %, sin demostrar un porcentaje universal.
3. **Mayor peso de CAT:** lo favorecen máximo, recomendación y mejor A. Es evidencia descriptiva, no necesidad demostrada fuera de la búsqueda.
4. **Internas:** no aportan mejora material; conservar tercios CAT y mitades neuronales.
5. **Arquitectura máxima:** Completa, W00428, **0.920352571200**.
6. **Región más estable:** W00428 tiene la mayor media vecina; W00300 también tiene cobertura completa y se recomienda por el conjunto de criterios predeclarados.
7. **Ganancia:** W00300 mejora **0.000039788924**, cinco folds, con menores pérdidas globales; el máximo gana 0.000041712686 en cuatro folds.
8. **Variación LOFO:** Completa siempre; CAT 30–40 %, XGB 10–30 %, LGB 20–30 %, MLP 20 %. Ganancia omitida pequeña y no independiente.
9. **Congelar para evaluación local:** W00300, manteniendo W00763 como alternativa compacta y los históricos como controles. No se ejecuta esa evaluación ni se sustituye el baseline operativo.
10. **Pesos exactos:** C1=C2=C3=1/8; X1=L1=1/5; N1=N2=9/80.

## Hipótesis, limitaciones y cierre

**Hipótesis:** la redistribución hacia CAT y MLP puede mejorar ordenaciones donde los errores de familias difieren. Los diagnósticos son compatibles con esa explicación, pero no identifican causalidad ni prueban independencia de errores. La estabilidad vecina es local y condicional a las siete OOF congeladas; un reajuste podría alterar su comportamiento.

Se evaluaron 1215 vectores sobre desarrollo reutilizado y existe riesgo de selección optimista. La banda 0.000025 y las reglas de vecinos son criterios prácticos, no equivalencia ni significación estadística. Los folds comparten entrenamiento; su DE no es un intervalo de confianza del delta. LOFO no es validación anidada de todo el proceso y no aporta una estimación insesgada de rendimiento externo. No se exploró todo el espacio continuo, todas las internas conjuntas o semillas nuevas; los pesos son preferencias de una búsqueda acotada.

Se recomienda **cerrar la optimización de ponderaciones**: los refinamientos adicionales aportaron poco y la ganancia LOFO es reducida. La siguiente fase debe evaluar la configuración congelada, con las limitaciones ya conocidas de exposición histórica del holdout, y requiere autorización posterior. Esta revisión no ejecutó entrenamientos, inferencias, nuevas consultas reservadas, submissions o commit/push. SUB_003 y el baseline operativo siguen intactos.

## Evidencia

- [Notebook ejecutado y revisado](notebooks/03_optimizacion_ponderaciones.ipynb) y [protocolo](README.md).
- [1215 configuraciones](00_resultados/PESOS_FINAL_20261201_010941_479106/comparacion_general.csv), [contextos/etapas](00_resultados/PESOS_FINAL_20261201_010941_479106/metricas_contextos.csv), [presupuesto](00_resultados/PESOS_FINAL_20261201_010941_479106/metricas_presupuesto.csv) y [registro exacto](00_resultados/PESOS_FINAL_20261201_010941_479106/registro_configuraciones.json).
- [Finalistas](00_resultados/PESOS_FINAL_20261201_010941_479106/metricas_finalistas.csv), [estabilidad](00_resultados/PESOS_FINAL_20261201_010941_479106/metricas_estabilidad.csv), [deltas por fold](00_resultados/PESOS_FINAL_20261201_010941_479106/metricas_deltas_finalistas.csv), [LOFO por fold](00_resultados/PESOS_FINAL_20261201_010941_479106/metricas_lofo_por_fold.csv) y [LOFO resumen](00_resultados/PESOS_FINAL_20261201_010941_479106/metricas_lofo_resumen.csv).
- [Poblaciones](00_resultados/PESOS_FINAL_20261201_010941_479106/metricas_por_segmento.csv), [descomposición](00_resultados/PESOS_FINAL_20261201_010941_479106/metricas_descomposicion_auc.csv), [selección](00_resultados/PESOS_FINAL_20261201_010941_479106/seleccion.json), [manifiesto](00_resultados/PESOS_FINAL_20261201_010941_479106/manifiesto.json) y [gráficos](00_resultados/PESOS_FINAL_20261201_010941_479106/graficos/).

Las OOF individuales permanecen locales y excluidas de Git. La revisión editorial del notebook se registra en el manifiesto, preservando código experimental, resultados numéricos y JSON de recomendación.
