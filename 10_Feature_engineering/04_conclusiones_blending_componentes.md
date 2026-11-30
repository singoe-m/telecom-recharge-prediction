# Conclusiones — blending de componentes con feature engineering

## Síntesis y referencia provisional

Se completaron las **18 mezclas candidatas**, con pesos fijos 85/15 y exclusivamente OOF congeladas. La ejecución `FE_BLEND_COMPONENTES_20261130_211947_671969` corresponde al **30/11/2026 a las 16:19, hora de Lima**. No se cargaron ni entrenaron modelos, construyeron características, optimizaron pesos o consultaron datasets reservados.

**Máximo numérico:** CAT_07 F06 + MLP_S F07 sustitución, AUC CV **0.919920824148**.

**Referencia provisional recomendada:** CAT_07 F06 + MLP_S F07 adición, AUC CV **0.919920716528**, conservando 85 % para el booster y 15 % para la red. La diferencia frente al máximo es apenas **0.000000107619**. Adición mejora al líder del screening en los cinco folds, tiene menores pérdidas y conserva mejor el comportamiento de nuevos. Es una recomendación posterior a la revisión; no modifica el ranking numérico ni su regla guardada.

El baseline operativo permanece intacto. Todas las comparaciones reutilizan desarrollo y la selección exploratoria no constituye evaluación independiente de generalización.

## 1. Mejor ensemble observado

| Configuración, pesos 85/15 | AUC CV | DE entre folds | AUC OOF agrupado | Log loss OOF | Brier OOF |
|---|---:|---:|---:|---:|---:|
| Global: XGBP_06 + MLP_S originales | 0.918987914 | 0.002796390 | 0.918972028 | 0.259940244 | 0.074668579 |
| Screening: CAT_07 F06 + MLP_S original | 0.919823116 | 0.002782327 | 0.919796047 | 0.258537368 | 0.074175162 |
| CAT_07 F06 + MLP_S F07 sustitución | **0.919920824** | 0.002868842 | **0.919877473** | 0.258199632 | 0.074108880 |
| **CAT_07 F06 + MLP_S F07 adición, recomendada** | **0.919920717** | **0.002850510** | 0.919867057 | **0.258171207** | **0.074097457** |

La regla de ranking utiliza pérdidas solo para empates exactos, por lo que sustitución ocupa el primer puesto. Una diferencia de aproximadamente **1.08e-7 de AUC** no sustenta una distinción práctica convincente. Con resultados prácticamente equivalentes, pérdidas y consistencia favorecen adición. No se presenta esa preferencia como prueba formal de superioridad.

## 2. Comparación con el mejor ensemble del screening

**Sí lo superan descriptivamente.** Sustitución mejora la media CV en **0.000097708160**, con tres folds favorables; adición mejora en **0.000097600541**, con cinco. Frente al global histórico, las mejoras son aproximadamente **0.000932910** y **0.000932803**, respectivamente.

Los deltas de adición frente al screening en folds 1–5 son:

`+0.000032315, +0.000059665, +0.000131560, +0.000239444, +0.000025019`.

Sustitución pierde aproximadamente 0.000007437 y 0.000036467 en los dos primeros folds y mejora en los otros tres. La media es próxima, pero su consistencia difiere. Los folds comparten entrenamiento y no son cinco pruebas independientes.

Adición reduce log loss en aproximadamente **0.000366161** y Brier en **0.000077705** frente al screening; mejora ambas pérdidas en los cinco folds. Frente a sustitución, reduce log loss OOF en **0.000028425** y Brier en **0.000011422**.

Cuatro candidatas superan la media del screening: ambas modalidades F07 con CAT_07 F06 y ambas con XGBP_06 F04. Solo CAT_07 F06 + F07 adición gana frente a esa referencia en cinco folds; las variantes de XGBoost F04 lo hacen en dos.

## 3. Variante neuronal con mayor aporte por booster FE

Máximos numéricos y comparación contra el **mismo booster FE con MLP_S original**:

| Booster FE | Variante neuronal | AUC CV | Delta local | Folds favorables locales |
|---|---|---:|---:|---:|
| XGBP_06 F04 | F07 sustitución | 0.919861799 | +0.000113251 | 5/5 |
| XGBP_06 F06 | F07 sustitución | 0.919821197 | +0.000104849 | 5/5 |
| CAT_07 F04 | F07 adición | 0.919749249 | +0.000099990 | 4/5 |
| CAT_07 F06 | F07 sustitución, prácticamente empatada con adición | 0.919920824 | +0.000097708 | 3/5 |
| LGB_06 F04 | F07 sustitución | 0.919489015 | +0.000094339 | 4/5 |
| LGB_06 F06 | F07 adición | 0.919704866 | +0.000086628 | 5/5 |

Ambas modalidades F07 mejoran las seis referencias locales. La preferencia depende del booster y su representación. En CAT_07 F04, la diferencia entre modalidades es también diminuta: aproximadamente 0.000000430.

MLP_S F06 empeora la mezcla local en cuatro de los seis boosters FE. En XGBP_06 F04 solo suma aproximadamente 0.000015884 y en CAT_07 F04, 0.000002837. Su mejora individual y aporte frente al XGBoost original del screening no garantizan valor adicional cuando el booster también incorpora FE.

XGBP_06 F06 + F07 sustitución mejora su mezcla local, pero queda aproximadamente **0.000001919 por debajo** del líder del screening. Ganancia incremental local y mayor rendimiento absoluto son criterios diferentes.

## 4. Interacción entre mejoras y complementariedad

Se contrastaron las cuatro esquinas con el **mismo algoritmo y pesos**, separando AUC CV de AUC agrupado. Con la tolerancia descriptiva previa ±0.00001:

- **MLP_S F06:** las seis interacciones son subaditivas, aproximadamente **−0.000102 a −0.000073**. Cuatro mezclas también empeoran frente a conservar la red original.
- **MLP_S F07 adición:** las seis son ligeramente subaditivas, aproximadamente **−0.000035 a −0.000021**, aunque todas mejoran su referencia local. La mejora conjunta existe, pero es algo menor que la suma de las mejoras aisladas en AUC.
- **MLP_S F07 sustitución:** cinco son superaditivas, aproximadamente **+0.000016 a +0.000050**; con LGB_06 F06 es aproximadamente aditiva —**−0.000004156**—.

En CAT_07 F06, la interacción es **−0.000026286** para adición y **+0.000048427** para sustitución. Una interacción positiva no garantiza el mayor AUC absoluto ni la mejor consistencia: también interviene el rendimiento de las esquinas originales.

**Hipótesis:** parte de la señal de intensidad/composición podría repetirse al incorporarla a ambos componentes; los logaritmos podrían modificar errores de forma distinta a la representación del booster. No se identificaron causalmente esos mecanismos. AUC es no lineal y depende de ranking, pares y empates: el término no es una prueba formal de independencia o causalidad.

Las interacciones son **entre componentes**. No prueban lo que ocurrirá al combinar F04 y F06 dentro de un mismo booster, o F06 y F07 dentro de una red. Esa pregunta sigue pendiente del notebook 04.

### Poblaciones y nuevos

Deltas del AUC OOF agrupado frente al líder del screening:

| Población | CAT_07 F06 + F07 adición | CAT_07 F06 + F07 sustitución |
|---|---:|---:|
| Nuevos | +0.000017 | −0.000607 |
| Medios | +0.000305 | +0.000342 |
| Antiguos | −0.000060 | +0.000153 |
| EDAD=80 | +0.000195 | +0.000126 |
| Otras edades | +0.000000228 | +0.000043 |
| EDAD=80 × nuevos | +0.000456 | −0.001104 |
| Otras edades × nuevos | −0.000275 | −0.000446 |

Nuevos reúne **52 602 clientes**, con 49 526 positivos y 3 076 negativos. Adición mantiene prácticamente el AUC agregado y mejora edad 80 × nuevos; sustitución deteriora ambos. Adición tampoco domina todas las poblaciones: pierde algo en antiguos y otras edades × nuevos.

Frente al global histórico, edad 80 × nuevos sigue por debajo con ambas variantes: aproximadamente **−0.000682** para adición y **−0.002242** para sustitución. Mejorar la referencia reciente no resuelve necesariamente los deterioros anteriores. Se conservan las seis intersecciones, tamaños, prevalencia y pérdidas; no se ajustaron pesos por grupo.

### Dentro y entre antigüedades

Los pares internos pesan **25.32 %** y los externos **74.68 %**. Del screening a la referencia recomendada, el AUC condicional interno pasa de **0.879140 a 0.879225**, y el externo de **0.933580 a 0.933646**. Mejoran ambas contribuciones.

Sustitución mejora menos el AUC interno —hasta 0.879162— y más el externo —hasta 0.933681—. Su mayor AUC agrupado recoge principalmente esa ganancia entre grupos. Las contribuciones reconstruyen el AUC agrupado; no equivalen a la media de AUC por fold usada para ordenar ni son efectos causales.

### Correlaciones y residuos

En la mezcla recomendada, Pearson entre probabilidades de los componentes es **0.985930** y entre residuos `y − p`, **0.982091**. Sus Spearman son aproximadamente 0.967998 y 0.972947. En nuevos, Pearson de probabilidades baja a **0.964201**, pero la de residuos sigue en **0.988995**.

Los componentes mantienen gran acuerdo y errores relacionados. Menor correlación de probabilidades no prueba mayor complementariedad útil: el aporte se contrasta con las métricas reales de las mezclas. La ganancia pequeña con F07 es compatible con complementariedad útil bajo estos pesos, sin demostrar independencia de errores.

## 5. Liderazgo de CatBoost

**Se mantiene en las medias observadas de estas 18 mezclas.** Las dos primeras usan CAT_07 F06. El mejor XGBoost —F04 + F07 sustitución— alcanza **0.919861799** y el mejor LightGBM —F06 + F07 adición—, **0.919704866**.

La ventaja de la referencia recomendada sobre el mejor XGBoost es aproximadamente **0.000058918**: pequeña y seleccionada sobre las mismas OOF, sin demostrar superioridad poblacional definitiva. Tampoco hay dominancia en todas las pérdidas: XGBP_06 F06 + F07 adición tiene log loss 0.258147975 y Brier 0.074088405, ligeramente menores que la recomendada, con menor AUC CV 0.919802621. Se mantiene AUC como criterio principal.

## 6. Orientación para combinar familias

1. **Referencia provisional:** CAT_07 F06 + MLP_S F07 adición, 85/15. El máximo numérico con sustitución queda disponible y documentado, sin cambiar automáticamente el baseline operativo.
2. **Separar objetivos:** evaluar mejora individual y aporte al ensemble manteniendo fijo el otro componente. Una familia útil para un modelo no necesariamente añade valor frente a otro ya mejorado.
3. **Priorizar las candidatas previas:** F04/F06 en boosters y F07 adición/F06 en la red, sin asumir efectos aditivos y definiendo primero un presupuesto acotado.
4. **Conservar sustitución como reserva:** ayuda relativamente más con ciertos boosters FE y puede cambiar de orden frente al uso de un booster original.
5. **Vigilar nuevos e intersecciones:** el resultado global no debe ocultar deterioros. Estos diagnósticos no autorizan especialistas o pesos por segmento.

No se definió ni ejecutó otra matriz experimental. La combinación de familias requiere una decisión posterior para el notebook 04.

## Integridad y cierre

Se verificaron hashes, procedencia, esquemas, alineación de ID/RECARGA/fold, las cinco particiones históricas, fórmulas float64, referencias y métricas de las 18 candidatas. Hay **36 configuraciones de evaluación**: 18 candidatas, seis referencias FE, tres originales y nueve esquinas auxiliares. Doce columnas de probabilidades se reutilizaron; solo seis esquinas auxiliares se calcularon adicionalmente, sin ampliar el ranking candidato.

Se guardaron configuraciones, OOF, métricas por fold, interacciones, poblaciones, correlaciones, descomposición, cinco gráficos y manifiesto. La auditoría pasó. **Cero modelos cargados y cero entrenamientos nuevos.** Sin cambios de fórmulas, datasets reservados, instalaciones, submissions, commit o push en esta intervención.

Las referencias, familias y variantes provienen de investigación previa sobre desarrollo reutilizado. La selección actual no incorpora incertidumbre de reentrenamiento, semillas adicionales o evaluación independiente. La recomendación es provisional, sin garantía para Kaggle o una población futura.

Evidencia: [notebook ejecutado](notebooks/03_blending_componentes_fe.ipynb), [resultados](00_resultados/FE_BLEND_COMPONENTES_20261130_211947_671969/), [ranking](00_resultados/FE_BLEND_COMPONENTES_20261130_211947_671969/metricas_rankings.csv), [interacciones](00_resultados/FE_BLEND_COMPONENTES_20261130_211947_671969/metricas_interacciones.csv) y [manifiesto](00_resultados/FE_BLEND_COMPONENTES_20261130_211947_671969/manifiesto.json).
