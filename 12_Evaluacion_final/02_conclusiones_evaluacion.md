# Conclusiones — evaluación local final de W00300

**Estado: evaluación completada y documentada antes del reajuste final.** Configuración W00300 congelada con SHA-256 `9e4e696843050631321a55da272a8096257a227a0e370e9b2274d183b6cb9074` antes del primer acceso al holdout. Se entrenaron siete componentes desde cero sobre 117 043 registros y se evaluaron 29 261 registros distintos. No se seleccionaron pesos, épocas, semillas, features o parámetros con estos resultados.

## Resultado y componentes

| id | roc_auc | gini | log_loss | brier_score | average_precision |
|---|---|---|---|---|---|
| C1 | 0.924643320 | 0.849286641 | 0.251946201 | 0.072417809 | 0.970512560 |
| C2 | 0.924804449 | 0.849608898 | 0.251304281 | 0.072167891 | 0.970263832 |
| C3 | 0.924701818 | 0.849403636 | 0.251339368 | 0.072171988 | 0.970246975 |
| X1 | 0.924464204 | 0.848928407 | 0.251434697 | 0.072239851 | 0.970458266 |
| L1 | 0.924459338 | 0.848918675 | 0.252218936 | 0.072511392 | 0.970677603 |
| N1 | 0.922577936 | 0.845155873 | 0.255120858 | 0.073163127 | 0.969506610 |
| N2 | 0.921008174 | 0.842016347 | 0.257056082 | 0.073733524 | 0.969000007 |
| W00300 | 0.925073841 | 0.850147683 | 0.250861757 | 0.072034772 | 0.970762755 |

El ensemble obtiene AUC **0.925073841319**, Gini **0.850147682639**, Log Loss **0.250861756509**, Brier **0.072034772249** y AP **0.970762754527**. La referencia de AP positiva es la prevalencia, **0.781894**. El AUC no depende de un umbral de clasificación.

## Referencias y alcance

| id | roc_auc | log_loss | brier_score |
|---|---|---|---|
| SUB_001 | 0.885734893 | No disponible | No disponible |
| SUB_002_XGBP_06 | 0.923900695 | 0.252915626 | 0.072743861 |
| SUB_002_LGB_06 | 0.923563799 | 0.253383373 | 0.072868068 |
| SUB_002_CAT_07 | 0.923275703 | 0.253854703 | 0.072949786 |
| SUB_003_85_15 | 0.924152712 | 0.252879840 | 0.072649072 |

La diferencia de AUC frente a SUB_003 es **+0.000921128827**. Es una comparación descriptiva sobre el mismo holdout con métodos, representaciones y ajustes distintos; no una prueba de superioridad independiente. No se reentrenaron modelos históricos para reconstruir resultados faltantes.

En desarrollo se registraron AUC CV **0.920350647439**, AUC OOF agrupado **0.920322733391**, Log Loss **0.257417598859** y Brier **0.073874382217**. El delta de AUC local respecto al agrupado es **+0.004751107928**. Las tablas de comparación OOF por población conservan métricas, tamaños y prevalencias de ambas muestras.

## Poblaciones e intervalos

| segmento | n | positivos | negativos | tasa_recarga | roc_auc | log_loss | brier_score | roc_auc_low | roc_auc_high |
|---|---|---|---|---|---|---|---|---|---|
| Global | 29261 | 22879 | 6382 | 0.781893989 | 0.925073841 | 0.250861757 | 0.072034772 | 0.921087078 | 0.929070179 |
| Nuevos | 13254 | 12542 | 712 | 0.946280368 | 0.824970235 | 0.157158490 | 0.039935919 | 0.807657056 | 0.843644803 |
| Medios | 7133 | 3583 | 3550 | 0.502313192 | 0.916745469 | 0.354282342 | 0.109714441 | 0.910155268 | 0.923613921 |
| Antiguos | 8874 | 6754 | 2120 | 0.761099842 | 0.892957982 | 0.307684391 | 0.089689620 | 0.883175747 | 0.902838386 |
| EDAD=80 | 8864 | 6688 | 2176 | 0.754512635 | 0.926330584 | 0.265378282 | 0.077480685 | 0.920215676 | 0.933538854 |
| Otras edades | 20397 | 16191 | 4206 | 0.793793205 | 0.924087876 | 0.244553256 | 0.069668122 | 0.918623830 | 0.929418906 |
| EDAD=80 | Nuevos | 4101 | 3848 | 253 | 0.938307730 | 0.845812824 | 0.167847289 | 0.044071366 | 0.817440789 | 0.874853140 |
| EDAD=80 | Medios | 2461 | 1182 | 1279 | 0.480292564 | 0.910574502 | 0.363959629 | 0.113767363 | 0.898768338 | 0.921146458 |
| EDAD=80 | Antiguos | 2302 | 1658 | 644 | 0.720243267 | 0.883770763 | 0.333738799 | 0.098206184 | 0.865588100 | 0.901822005 |
| Otras edades | Nuevos | 9153 | 8694 | 459 | 0.949852507 | 0.813193984 | 0.152369376 | 0.038083032 | 0.790748221 | 0.835293773 |
| Otras edades | Medios | 4672 | 2401 | 2271 | 0.513912671 | 0.919999758 | 0.349184782 | 0.107579544 | 0.911930162 | 0.928615421 |
| Otras edades | Antiguos | 6572 | 5096 | 1476 | 0.775410834 | 0.895376123 | 0.298558212 | 0.086706490 | 0.885392596 | 0.905261539 |
| Pico llamadas anteriores | 12404 | 12011 | 393 | 0.968316672 | 0.721749126 | 0.128857715 | 0.029519682 | 0.693690347 | 0.747448469 |
| Fuera del pico | 16857 | 10868 | 5989 | 0.644717328 | 0.910027427 | 0.340636813 | 0.103318938 | 0.905320783 | 0.915214293 |

Se conservan antigüedad (nuevos ≤3; medios >3 y ≤12; antiguos >12), EDAD=80, otras edades, seis cruces y pico/no pico (28938.672875 segundos, atol=1e-6 y rtol=0). Los IC percentiles usan 500 réplicas estratificadas, semilla registrada y al menos 30 positivos/negativos. Son condicionales a predicciones y prevalencia observadas: no incluyen variación de entrenamiento ni selección y no constituyen intervalos de rendimiento externo del proceso completo. Las poblaciones se solapan; sus diferencias no se suman al delta global.

## Diagnósticos e interpretación

Las curvas ROC, PR, calibración por deciles y distribución de probabilidades están persistidas. Los cuatro contrastes de familias excluyen una familia y renormalizan los pesos restantes únicamente para describir aportes; no son candidatas ni autorizan cambiar W00300. La descomposición de antigüedad distingue discriminación dentro y entre grupos.

**Observación:** las métricas locales y OOF difieren. **Inferencias posibles:** variación muestral y entrenamiento local con aproximadamente 25 % más filas que cada modelo OOF pueden contribuir. **Hipótesis:** diferencias de composición poblacional o distribución también podrían influir; las prevalencias y métricas no identifican una causa. La selección reiterada sobre OOF puede generar optimismo y tampoco se cuantifica causalmente aquí.

El holdout fue consultado en SUB_001–003 y el EDA inicial examinó el train original completo. Esta evaluación no es una prueba completamente independiente del proceso de investigación. Los bootstrap y la mejora o deterioro observados no eliminan esa exposición.

Las redes usan 56/55 épocas y semilla 20001, con imputadores/escaladores nuevos en desarrollo. Trasladar medianas de épocas históricas a muestras mayores es una heurística congelada, sin garantía de optimalidad. No hubo early stopping ni selección interna adicional.

## Cierre y reajuste autorizado

El resultado se documenta sin modificar la configuración. La preparación continúa con siete modelos nuevos sobre las 146 304 filas etiquetadas, independientemente del AUC local. Solo un error técnico, de integridad, formato o evidencia concreta de leakage detendría esa preparación. El acceso al train completo y test de Kaggle se realiza después de este cierre. Los modelos locales no se reutilizan como modelos definitivos.

Los tiempos y controles se encuentran en [la ejecución](00_resultados/EVAL_SUB004_20261201_013743_803511/), junto con métricas por componente, recargas, bootstrap, gráficos y comparación OOF. El cierre previo al reajuste se conserva además como copia inmutable en esa carpeta. La documentación de SUB_004 registra por separado el estado final; no se envía automáticamente ni se cambia el baseline operativo.

## Interpretación final y estado de SUB_004

La preparación definitiva se completó después del cierre local. Se entrenaron **otros siete modelos nuevos** sobre las 146 304 filas originales; las 62 702 filas oficiales se usaron solo para inferencia. Los controles verificaron unión exacta de desarrollo y holdout, igualdad de test oficial/val, IDs y orden del ejemplo. La recarga de los siete componentes locales y siete definitivos reprodujo sus probabilidades con diferencia máxima **0.0**.

Una reconstrucción independiente del CSV desde los siete modelos definitivos recargados obtuvo diferencia máxima **0.0**, sin nuevos ajustes. El archivo está **preparado, pendiente de envío**, con SHA-256 `5b631f8af29eeabf48d6bef3be5c76e85a3490f58a0b7085b3064ff7ad925deb`. Se conserva la copia del cierre previo al reajuste en la ejecución; esta sección posterior no altera ese cierre ni la configuración congelada.

**Observaciones:** el AUC local 0.925073841319 supera al agrupado OOF por 0.004751107928 y a SUB_003 por 0.000921128827. También supera los siete componentes individuales en AUC y obtiene menores Log Loss y Brier globales. C2 es el mejor componente en AUC (0.924804448934); su inferioridad respecto a la mezcla no autoriza una nueva selección.

El IC bootstrap global de AUC es **[0.921087078, 0.929070179]**, condicional a las predicciones y clases observadas. Clientes nuevos alcanzan AUC 0.824970235; medios 0.916745469; antiguos 0.892957982. El pico sigue siendo más difícil (0.721749126), con 393 negativos. En edad 80 × medios y edad 80 × antiguos el AUC cae frente a OOF aproximadamente 0.00680 y 0.00748, con intervalos amplios y pérdidas superiores; la mejora global no implica mejora uniforme. No se ajustaron especialistas ni calibración.

**Inferencias y límites:** el mayor entrenamiento local puede contribuir a las diferencias, junto con variación muestral y composición. No se identifica su contribución ni se demuestra superioridad externa mediante estos contrastes. Las consultas históricas al holdout y el EDA inicial mantienen su limitación metodológica. La configuración no cambió y no hubo umbral de aceptación posterior al resultado.

Tiempo acumulado de ajuste local: **59.403 s**; final: **72.085 s**. Es tiempo de ajuste, no tiempo total de bootstrap, inferencia y auditoría. Los avisos de XGBoost por predicción DMatrix y de conversión de arrays NumPy de solo lectura a CUDA no produjeron diferencias de recarga; no se cambiaron dependencias o parámetros.

La investigación queda cerrada. [SUB_004](../99_Submissions/SUB_004/README.md) y su [submission.csv](../99_Submissions/SUB_004/submission.csv) están listos para el envío manual autorizado posterior. No se envió a Kaggle ni se sustituyó el baseline operativo. Los pesos neuronales se reajustaron en todos los datos con la política fija, no reutilizando los pesos de validación.

## Confirmación posterior de Kaggle

Tras autorización explícita se envió el CSV congelado una sola vez. Kaggle confirmó **COMPLETE**, referencia **59184470** y puntaje público **0.920** el 30/11/2026 (envío a las 20:48, Lima). No hubo cambios de configuración basados en ese resultado ni reintentos. El score privado no está disponible. Los párrafos y controles de preparación anteriores describen el estado previo a esta autorización; el estado vigente consta en el manifiesto de SUB_004.
