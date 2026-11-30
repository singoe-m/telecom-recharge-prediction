# Conclusiones — combinación de familias de características

**Estado: ejecución completada y revisada.** Se evaluaron las seis configuraciones autorizadas y 33 ensembles con pesos 85/15. La ejecución `FE_COMBINACION_20261130_215335_671010` comenzó el 30/11/2026 a las 16:53, hora de Lima. La invocación de entrenamiento registró **546.6 segundos, aproximadamente 9.1 minutos**; no incluye toda la revisión posterior.

## Método e integridad

Se utilizaron exclusivamente las 117 043 filas de desarrollo y los cinco folds externos y subdivisiones internas históricos. Se conservaron fórmulas, hiperparámetros, arquitectura y semillas. Las seis configuraciones mantienen los 14 predictores originales; F07 es adición en las redes nuevas. El escalado se ajustó en las muestras elegibles, con selección interna de épocas y reajuste externo desde cero. No se consultaron el holdout local ni el test de Kaggle.

Se completaron **15 ajustes externos de boosters, 15 selecciones internas y 15 reajustes neuronales**. Las 33 mezclas reutilizaron OOF alineadas por fila, ID, etiqueta y fold. La recarga de los 30 modelos externos reprodujo sus probabilidades con diferencia máxima **0.0**. La revisión verificó huellas de fuentes, código y artefactos, y recalculó desde las OOF guardadas las medias y DE de AUC, AUC agrupado, Log Loss y Brier de las seis configuraciones y 33 mezclas: coincidencia dentro de 1e-12. No se repitieron entrenamientos.

## 1. Rendimiento individual

La DE es muestral entre cinco AUC externos. Los deltas comparan contra la mejor representación histórica del mismo algoritmo: XGBP F04, CAT F06, LGB F06 y MLP F07 adición.

| Configuración | Predictores | AUC CV | DE | AUC OOF | Log Loss | Brier | Delta vs mejor histórica | Folds mejora |
|---|---|---|---|---|---|---|---|---|
| XGBP_F04_F06 | 23 | 0.919566319 | 0.003113 | 0.919536880 | 0.258581079 | 0.074236222 | -0.000077844 | 2/5 |
| CAT_F04_F06 | 23 | 0.919797243 | 0.002853 | 0.919765165 | 0.258508683 | 0.074207400 | +0.000047632 | 3/5 |
| LGB_F04_F06 | 23 | 0.919159395 | 0.003207 | 0.919113317 | 0.259157773 | 0.074389084 | -0.000217695 | 2/5 |
| MLPS_F06_F07 | 25 | 0.917764721 | 0.003277 | 0.917498290 | 0.261537199 | 0.075060516 | +0.000906917 | 5/5 |
| MLPS_F03_F07 | 28 | 0.917510976 | 0.002938 | 0.917394400 | 0.262235758 | 0.075249953 | +0.000653172 | 5/5 |
| MLPS_F03_F06_F07 | 33 | 0.917766582 | 0.002676 | 0.917501158 | 0.261532848 | 0.075053847 | +0.000908778 | 5/5 |

**Observaciones:** F04+F06 supera al modelo original en los cinco folds de los tres boosters. Solo CatBoost mejora la media frente a su mejor familia simple (+0.000047632, 3/5), con mayores pérdidas: +0.000065018 de Log Loss y +0.000022381 de Brier frente a CAT F06. XGBoost conserva F04 y LightGBM F06 como mejores representaciones individuales observadas.

Las tres redes nuevas mejoran F07 en los cinco folds, con menores pérdidas. El triple neuronal es máximo por apenas **0.000001861** sobre F06+F07, ganando tres folds. Esa diferencia no justifica por sí sola pasar de 25 a 33 predictores. F03+F07 tiene menor AUC individual que las otras dos redes, pero produce el mejor ensemble.

## 2. Interacciones e incrementos

Se calculó `I(A,B) = AUC(A+B) − AUC(A) − AUC(B) + AUC(original)`. Todas las medias son subaditivas respecto de la tolerancia descriptiva ±0.00001:

| Combinación | Interacción AUC CV | Folds positivos |
|---|---|---|
| XGBP_F04_F06 | -0.000941041 | 0/5 |
| CAT_F04_F06 | -0.000957390 | 0/5 |
| LGB_F04_F06 | -0.000984449 | 0/5 |
| MLPS_F06_F07 | -0.001293684 | 1/5 |
| MLPS_F03_F07 | -0.000614298 | 1/5 |

**Inferencia:** las ganancias simples no se suman en la escala de AUC; esto es compatible con información compartida y rendimientos decrecientes. Una interacción negativa no implica que la combinación sea perjudicial: las dos parejas neuronales superan a ambas familias simples.

**Hipótesis:** deltas, totales y proporciones pueden facilitar relaciones relacionadas, mientras que logaritmos y estados de actividad pueden facilitar su aprendizaje de formas parcialmente distintas. Las métricas no identifican ese mecanismo: la geometría del AUC, capacidad y ajuste también pueden producir subaditividad. No se demuestra redundancia exacta ni causalidad.

El triple aporta **+0.000001861** sobre F06+F07 y **+0.000255606** sobre F03+F07, ambos con victoria en tres folds; frente a F07 aporta +0.000908778 en cinco folds. No se entrenó F03+F06: **no puede aislarse interacción de tercer orden**. Los términos no son pruebas estadísticas de interacción.

## 3. Ensembles y selección provisional

Las mezclas conservan 85 % del booster y 15 % de la red. Referencia provisional: **CAT F06 + MLP F07 adición**, AUC CV **0.919920716528**, AUC OOF 0.919867057, Log Loss 0.258171207 y Brier 0.074097457. El máximo previo con sustitución permanece congelado en 0.919920824148.

| Mezcla | AUC CV | AUC OOF | Log Loss | Brier | Delta vs provisional | Folds mejora |
|---|---|---|---|---|---|---|
| E_C_CAT_F04_F06__MLPS_F03_F07 | 0.919998464 | 0.919968668 | 0.258074779 | 0.074071390 | +0.000077747 | 3/5 |
| E_A_CAT_F04_F06__MLP_S_F07_replace | 0.919963571 | 0.919919812 | 0.258245720 | 0.074127771 | +0.000042854 | 3/5 |
| E_B_CAT_07_F06__MLPS_F03_F07 | 0.919962760 | 0.919930685 | 0.258019826 | 0.074048388 | +0.000042044 | 4/5 |

**Observaciones:** seis de 33 mezclas superan la media del provisional; ninguna gana los cinco folds. El máximo gana tres y pierde dos, con deltas aproximados **+0.000232, +0.000058, +0.000226, −0.000058 y −0.000069**. Su mejora media es **0.000077747**, equivalente a 0.007775 puntos porcentuales de AUC. Frente al global anterior al FE mejora +0.001010550 y gana los cinco folds; ese contraste incorpora ganancias de etapas anteriores.

Con CAT F04+F06 fijo, F03+F07 mejora a la mejor red histórica para esa mezcla por **+0.000034893**, en cuatro folds. Con CAT F06 fijo, mejora a la anterior mejor mezcla con sustitución por +0.000042044, también en cuatro folds. Con F03+F07 fijo, añadir F04 a CAT F06 aporta aproximadamente +0.000035704, en tres folds. Los contrastes con un componente fijo separan esos cambios mejor que el contraste global.

**Recomendación:** conservar **CAT F06 + MLP F07 adición, 85/15** como referencia experimental vigente. La ganancia del máximo es pequeña e inconsistente entre folds; no obliga a sustituirla. Retener dos candidatas: **CAT F04+F06 + MLP F03+F07** por AUC y **CAT F06 + MLP F03+F07** por simplicidad del booster, menores pérdidas y mejora en cuatro folds. Esta última queda a 0.000035704 del máximo y sigue siendo competitiva. El baseline operativo de SUB_003 permanece intacto.

CatBoost mantiene el liderazgo descriptivo individual y en ensemble. Los mejores ensembles nuevos de XGBoost y LightGBM usan F03+F07 y quedan por debajo del provisional. El mejor modelo individual no determina automáticamente qué red aporta más a la mezcla.

## 4. Poblaciones y pico de llamadas

Estos son AUC **OOF agrupados dentro de cada segmento**, distintos de la media CV global. Los grupos se solapan y sus deltas no se suman para obtener el cambio global.

| Segmento | n | Positivos | Negativos | Prevalencia | AUC OOF del máximo | Delta vs provisional |
|---|---|---|---|---|---|---|
| Global | 117043 | 91513 | 25530 | 78.1875% | 0.919968668 | +0.000101611 |
| Nuevos | 52602 | 49526 | 3076 | 94.1523% | 0.816635932 | +0.000495103 |
| Medios | 28470 | 14690 | 13780 | 51.5982% | 0.914662683 | +0.000018337 |
| Antiguos | 35971 | 27297 | 8674 | 75.8861% | 0.889708148 | +0.000175974 |
| EDAD=80 | 35296 | 26744 | 8552 | 75.7706% | 0.924649618 | -0.000082640 |
| Otras edades | 81747 | 64769 | 16978 | 79.2310% | 0.917424457 | +0.000192423 |
| EDAD=80 | Nuevos | 16292 | 15199 | 1093 | 93.2912% | 0.837020806 | +0.000257396 |
| EDAD=80 | Medios | 9605 | 4693 | 4912 | 48.8600% | 0.916464725 | -0.000004164 |
| EDAD=80 | Antiguos | 9399 | 6852 | 2547 | 72.9014% | 0.890723488 | -0.000183703 |
| Otras edades | Nuevos | 36310 | 34327 | 1983 | 94.5387% | 0.804885405 | +0.000624236 |
| Otras edades | Medios | 18865 | 9997 | 8868 | 52.9923% | 0.913437980 | +0.000024579 |
| Otras edades | Antiguos | 26572 | 20445 | 6127 | 76.9419% | 0.888870302 | +0.000317818 |
| Pico llamadas anteriores | 49225 | 47532 | 1693 | 96.5607% | 0.702516144 | +0.000855481 |
| Fuera del pico | 67818 | 43981 | 23837 | 64.8515% | 0.907126166 | +0.000123701 |

**Observaciones:** el máximo mejora el AUC de los tres grupos de antigüedad, de ambos cruces de nuevos y dentro/fuera del pico. Pierde ligeramente en edad 80 agregada y edad 80 × antiguos. La mejora en nuevos no elimina la dificultad del pico: tiene solo 1 693 negativos y AUC cercano a 0.70.

La alternativa CAT F06 + MLP F03+F07 mejora medios y antiguos, pero pierde −0.000050689 en nuevos, −0.000500286 en edad 80 × nuevos y −0.000171265 dentro del pico frente al provisional. El máximo presenta mejor perfil de AUC en esos grupos; la alternativa tiene menores pérdidas globales. No hay una mejora uniforme.

Las redes mejoran principalmente medios y antiguos respecto de F07 individual. El triple, por ejemplo, pasa de 0.910526695 a 0.912532384 en medios y de 0.882438384 a 0.885498642 en antiguos, pero baja de 0.811716050 a 0.810632288 en nuevos. Una ganancia neuronal global no implica mejora en todas las poblaciones.

En la descomposición por antigüedad, **25.3194 % de los pares positivo-negativo comparan registros del mismo grupo y 74.6806 % comparan grupos distintos**. Del provisional al máximo, el AUC condicional dentro pasa de **0.879225 a 0.879429** y entre grupos de **0.933646 a 0.933713**. Sus contribuciones ponderadas mejoran aproximadamente por igual. La ganancia no procede exclusivamente de separar poblaciones; el AUC global cercano a 0.92 tampoco equivale a esa discriminación dentro de nuevos.

## 5. Convergencia y generalización

| Red | Épocas folds 1–5 | Brecha media ajuste−validación | Ajuste acumulado |
|---|---|---|---|
| MLPS_F06_F07 | 64,45,49,54,47 | 0.005706 | 142.7 s |
| MLPS_F03_F07 | 64,55,61,54,54 | 0.005959 | 159.8 s |
| MLPS_F03_F06_F07 | 51,55,38,58,47 | 0.005626 | 142.2 s |

Las pérdidas son finitas. Los selectores nuevos ejecutaron entre 53 y 79 épocas, todos antes del máximo de 150. Las curvas muestran caída inicial y meseta posterior con fluctuaciones; las pérdidas finales superan los mínimos internos, conforme a la paciencia de 15 épocas. No se observa una necesidad numérica de ampliar el presupuesto.

El AUC de ajuste usa todo el entrenamiento externo de cada fold, con dropout inactivo. Las brechas neuronales rondan 0.0056–0.0060 y no aumentan marcadamente respecto de F07. Las de XGBoost, CatBoost y LightGBM combinados son aproximadamente 0.016730, 0.010458 y 0.015394. Son diferencias descriptivas: no prueban ausencia de sobreajuste ni superioridad de generalización.

Se registró un aviso de XGBoost por entradas CPU y booster CUDA: la predicción recurre a DMatrix, con posible costo de memoria/tiempo. No produjo errores, pérdida de alineación ni diferencias en la recarga. No se modificó la instalación. Los tiempos describen esta ejecución, no un benchmark comparativo controlado.

## 6. Respuestas y continuidad

1. **F04+F06 en boosters:** solo CatBoost mejora a su mejor familia simple en media (+0.000047632, 3/5); XGBoost y LightGBM conservan F04 y F06.
2. **Valor adicional neuronal:** F03 o F06 sobre F07 mejoran AUC y pérdidas en cinco folds. F06+F07 es compacta para rendimiento individual; F03+F07 aporta más al mejor ensemble.
3. **Aditividad:** las cinco parejas son subaditivas en media. Evidencia de ganancias no acumulativas en AUC, compatible con redundancia parcial, sin demostrarla causalmente.
4. **Mejor individual:** CAT F04+F06, 0.919797243. El triple neuronal es máximo dentro de las redes, prácticamente empatado con F06+F07.
5. **Mejor ensemble:** CAT F04+F06 + MLP F03+F07, 0.919998464.
6. **Consistencia frente al provisional:** el máximo mejora 0.000077747, pero solo 3/5 folds; no establece superioridad estadística ni ventaja consistente.
7. **CatBoost:** mantiene el liderazgo en las configuraciones evaluadas, sin inferir superioridad universal.
8. **Ablación selectiva:** no hay evidencia suficiente para justificar ahora una búsqueda por característica. Los contrastes permiten conservar representaciones simples. Se recomienda **omitir por ahora la ablación**, evitando perseguir diferencias diminutas sobre estas OOF.
9. **Reoptimización futura:** priorizar CAT F06/F04+F06 y MLP F03+F07 para ensemble; conservar MLP F06+F07 como alternativa individual compacta. XGBP F04 y LGB F06 siguen como referencias de sus algoritmos. Es una recomendación para discutir, no el inicio de nuevos ajustes.
10. **Bajo ROI:** no priorizar F04+F06 en XGBoost/LightGBM ni el triple neuronal: las primeras no superan su mejor familia simple; el triple agrega ocho predictores sobre F06+F07 para +0.000001861 individual y tampoco produce el mejor blending. Se conservan los artefactos históricos.

**Hipótesis pendiente:** las representaciones compactas podrían beneficiarse de reoptimización y los estados F03 podrían aportar ordenaciones útiles a la mezcla sin liderar individualmente. Queda por comprobar si las ganancias persisten al repetir entrenamiento/selección o bajo evaluación externa; el mejor AUC mezclado no demuestra por sí solo complementariedad estructural.

Se cierra el alcance del notebook 04. No se inicia ablación, reoptimización, nuevas ponderaciones ni submissions. La selección entre muchas candidatas sobre desarrollo reutilizado puede ser optimista. La DE entre folds no es un intervalo de confianza del delta y los folds no son cinco réplicas independientes del proceso completo. Los diagnósticos de población son exploratorios, sin garantías de estabilidad externa.

## Evidencia

- [Notebook ejecutado y revisado](notebooks/04_combinacion_features.ipynb).
- [Métricas individuales](00_resultados/FE_COMBINACION_20261130_215335_671010/metricas_ranking_individual.csv), [33 ensembles](00_resultados/FE_COMBINACION_20261130_215335_671010/comparacion_general.csv) y [deltas por fold](00_resultados/FE_COMBINACION_20261130_215335_671010/metricas_deltas_por_fold.csv).
- [Interacciones](00_resultados/FE_COMBINACION_20261130_215335_671010/metricas_interacciones.csv), [incrementos del triple](00_resultados/FE_COMBINACION_20261130_215335_671010/metricas_incrementos_triple.csv), [poblaciones](00_resultados/FE_COMBINACION_20261130_215335_671010/metricas_por_segmento.csv) y [descomposición](00_resultados/FE_COMBINACION_20261130_215335_671010/metricas_descomposicion_auc.csv).
- [Recarga](00_resultados/FE_COMBINACION_20261130_215335_671010/metricas_reproduccion.csv), [entrenamiento](00_resultados/FE_COMBINACION_20261130_215335_671010/metricas_entrenamiento.csv), [manifiesto de entrenamiento](00_resultados/FE_COMBINACION_20261130_215335_671010/manifiesto_entrenamiento.json) y [manifiesto de análisis](00_resultados/FE_COMBINACION_20261130_215335_671010/manifiesto_analisis.json).
- [Gráficos](00_resultados/FE_COMBINACION_20261130_215335_671010/graficos/), [ajuste reutilizable](soporte/combinacion_features.py) y [análisis](soporte/analisis_combinacion_features.py). Modelos, transformadores, OOF e historiales completos permanecen locales bajo la misma ejecución y excluidos de Git.

## Decisión posterior: cierre de feature engineering

Al iniciar la fase 11 se adopta la recomendación de omitir la ablación por bajo retorno esperado. La fase 10 queda cerrada para el concurso, preservando sus resultados. Se prepara la [reoptimización selectiva](../11_Reoptimizacion_de_modelos/README.md) sobre las representaciones elegidas, sin ejecutar todavía sus variantes ni modificar el baseline operativo. Esta decisión no convierte las mejoras exploratorias anteriores en validación independiente.
