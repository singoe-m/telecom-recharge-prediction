# Checkpoint posterior al envío de SUB_002

Estado operativo al 24/11/2026, hora de Lima: SUB_002 completada en Kaggle, referencia **58858044**, puntaje público **0.919**, un intento de envío. SUB_001 mantiene su puntaje público 0.884 y todos sus archivos originales.

- [Registro del checkpoint](checkpoint.json): huellas del estado documental y operativo actual.
- [Verificación](verificacion.json): comprobaciones de integridad, estado oficial persistido y exclusiones de publicación.
- [README anterior del proyecto](README_proyecto_anterior.md): snapshot exacto que corresponde al hash documental guardado en SUB_001.
- [SUB_002](../../99_Submissions/SUB_002/README.md): evaluación, selección, modelo final, reproducibilidad y evidencia del envío.

Las búsquedas de la fase 07 permanecen como validación de desarrollo con selección sobre los mismos folds. El test se utilizó después para elegir entre tres configuraciones fijadas y ya tenía exposición previa; no se considera una evaluación final independiente.

La comprobación actual se realiza desde la raíz con `python scripts/verificar_checkpoint.py`. Verifica archivos, fuentes, referencias históricas y la evidencia oficial ya guardada; no ajusta modelos, no recalcula métricas de test y no realiza llamadas a Kaggle. No demuestra reproducibilidad completa de los entrenamientos. La igualdad entre el CSV y el modelo persistido se documentó durante la preparación con diferencia máxima 0.0 y se conserva como evidencia.

Las huellas de los notebooks activos cubren código y texto metodológico, sin depender de los contadores de ejecución o outputs que Git omite. Las fuentes y artefactos científicos se contrastan por sus hashes de archivo completo; los registros históricos se conservan como snapshots.

Git contiene código, documentación, configuraciones, métricas agregadas y registros de procedencia. Datos, modelos, predicciones individuales y outputs completos de notebooks siguen locales. Restaurar toda la evidencia en otra máquina requiere sus copias autorizadas además del repositorio.
