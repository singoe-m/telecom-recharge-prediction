# Trazabilidad estructural

La base formal de Git se estableció después de SUB_001, consolidando el estado de un proyecto ya iniciado. El [registro de esa base](20261124_base_git.json) conserva los identificadores de los dos commits técnicos anteriores y el hash de su respaldo local `.bundle`. Los inventarios e informes de la refactorización siguen siendo snapshots del momento en que se generaron; no se reescriben para aparentar un inicio anterior del proyecto.

La historia experimental sigue en cada fase y en sus manifiestos. Esta carpeta conserva registros estructurales y checkpoints verificables, sin regenerar resultados históricos.

## Checkpoint posterior a SUB_002

[Registro y alcance](20261124_post_SUB_002/README.md), [checkpoint](20261124_post_SUB_002/checkpoint.json) e [informe de verificación](20261124_post_SUB_002/verificacion.json). El estado actual se comprueba con `python scripts/verificar_checkpoint.py`, sin entrenar, predecir ni consultar nuevamente el test o Kaggle. El README anterior se conserva con su hash para resolver las referencias documentales históricas de SUB_001.

## Refactorización del 24 de noviembre de 2026

- [Inventario inicial](20261124_refactor_estructural/inventario_inicial.json): 91 archivos con tamaños, SHA-256 y huellas de outputs de notebooks.
- [Mapa de traslados](20261124_refactor_estructural/migracion.json), commit inicial y huella de la copia local completa.
- [Inventario final](20261124_refactor_estructural/inventario_final.json).
- [Verificación](20261124_refactor_estructural/verificacion.json) y [decisiones y límites](20261124_refactor_estructural/decisiones.md).
- [Documentos y manifiestos previos](20261124_refactor_estructural/originales/).

La copia completa anterior a los cambios se conserva localmente en `.local_backups/20261124_pre_refactor.zip`, excluida de Git. Incluye los 91 archivos originales, sus datasets, OOF, modelos y notebooks con salidas. Es una copia local, no un respaldo externo ante pérdida del equipo.

El script `migrar_estructura.py` documenta la operación realizada y se niega a repetirla. `scripts/verificar_estructura.py` conserva las comprobaciones del estado específico de aquella migración; su inventario no representa las fases desarrolladas después. Para verificar el estado actual se utiliza `scripts/verificar_checkpoint.py`.

Git conserva notebooks sin salidas mediante un filtro aplicado al índice; los archivos de trabajo mantienen sus outputs. Por eso sus representaciones en Git no tienen el mismo hash que los notebooks locales completos registrados en los manifiestos. Restaurar íntegramente el estado experimental en otra máquina requiere las copias autorizadas de archivos excluidos y los outputs, además del código versionado. No se afirma reproducibilidad completa del entrenamiento.
