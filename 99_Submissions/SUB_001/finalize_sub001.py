"""Record the verified Kaggle result and update the project README; never trains or submits."""
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib

from run_sub001 import OUT, ROOT, MANIFEST, checkpoint, digest, relative, write_new


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["status"] == "complete":
        raise RuntimeError("SUB_001 is already complete; do not replay finalization.")
    assert manifest["kaggle"]["attempt_count"] == 1
    assert manifest["holdout_evaluation_count"] == 1
    response = json.loads((OUT / "kaggle_submit_response.json").read_text(encoding="utf-8"))
    assert response["returncode"] == 0
    assert "Submission ref: 58791609" in response["stdout"]
    assert "Submission scored. Public score: 0.884" in response["stdout"]

    # Evidence copied verbatim from the successful read-only official CLI queries
    # executed after upload. No second submit command was executed.
    verification = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_method": "official Kaggle CLI; successful read-only exec_command queries",
        "queries": ["kaggle competitions submission 58791609",
                    "kaggle competitions submissions desafio-de-programacion-2026-2 --format json"],
        "returncode": 0,
        "single_submission_response": "Submission Ref:  58791609\nStatus:          COMPLETE\nPublic Score:    0.884\nPrivate Score:   \nDescription:     SUB_001 - Decision Tree Baseline - max_depth=5\nSubmission Date: 2026-11-23 18:56:53.980000\n",
        "submissions_response": [{"ref": 58791609, "fileName": "SUB_001.csv",
                                  "date": "2026-11-23T18:56:53.980000",
                                  "description": "SUB_001 - Decision Tree Baseline - max_depth=5",
                                  "status": "SubmissionStatus.COMPLETE", "publicScore": "0.884",
                                  "privateScore": ""}],
    }
    write_new(OUT / "kaggle_verification.json", verification)
    write_new(OUT / "operational_events.json", {
        "events": [{"stage": "post_upload_console_output",
                    "type": "UnicodeEncodeError",
                    "description": "Console cp1252 could not display a replacement character after response was saved. The upload had already succeeded.",
                    "recovery": "Read-only official CLI lookup verified ref 58791609, COMPLETE, public score 0.884. No resubmission."}]})
    manifest["kaggle"].update(ref="58791609", status="COMPLETE", public_score=0.884,
                              private_score=None, submit_returncode=response["returncode"],
                              submitted_at_raw="2026-11-23T18:56:53.980000",
                              verification=relative(OUT / "kaggle_verification.json"),
                              verified_at_utc=verification["recorded_at_utc"],
                              cli_version="2.2.5")
    manifest["status"] = "complete"
    manifest["pending"] = ["Academic notebook delivery through PUCP submission mailbox",
                            "Future model experimentation and optimization"]
    manifest["checks"]["uploaded_csv_hash_matches_prepared"] = (
        digest(OUT / "SUB_001.csv") == manifest["kaggle"]["submitted_file_sha256"])
    assert manifest["checks"]["uploaded_csv_hash_matches_prepared"]
    for info in manifest["sources"].values():
        assert digest(ROOT / info["path"]) == info["sha256"]
    holdout_model = joblib.load(OUT / "holdout_model.joblib")
    final_model = joblib.load(OUT / "final_model.joblib")
    assert holdout_model.tree_.n_node_samples[0] == 117043
    assert final_model.tree_.n_node_samples[0] == 146304
    config = json.loads((OUT / "training_config.json").read_text(encoding="utf-8"))
    assert holdout_model.get_params() == final_model.get_params() == config["effective_parameters"]
    manifest["checks"]["persisted_model_training_sizes_verified"] = True
    manifest["checks"]["notebook_and_sources_unchanged_at_close"] = True

    auc = manifest["metrics"]["holdout_auc"]
    delta = manifest["metrics"]["holdout_minus_cv_auc"]
    date_local = datetime.fromisoformat(manifest["kaggle"]["started_at_utc"]).astimezone(ZoneInfo("America/Lima"))
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    readme = readme.replace(
        "1. **ROC AUC > 0.80:** alcanzado en validación cruzada con los modelos básicos.",
        f"1. **ROC AUC > 0.80:** alcanzado en validación cruzada y en el holdout local ({auc:.6f}); SUB_001 obtuvo 0.884 en Kaggle.")
    readme = readme.replace(
        "3. **Competir por el mejor resultado:** pendiente de comparar modelos, estrategias y preparar el envío.",
        "3. **Competir por el mejor resultado:** primera submission verificada; la comparación y optimización continuarán en la próxima fase.")
    readme = readme.replace(
        "Los datos ya fueron descargados y separados. El modelamiento básico está cerrado. Todavía no se realizó la evaluación del test local reservado ni un envío a Kaggle.",
        "El modelamiento básico y su cierre operativo están completados. El holdout se evaluó una sola vez y SUB_001 fue aceptada y puntuada por Kaggle. La actividad académica sigue pendiente de la entrega del notebook mediante el buzón de la PUCP.")
    operational = f"""## Primera submission verificada — SUB_001

- Fecha de ejecución: **{date_local.strftime('%d/%m/%Y %H:%M')}, hora de Lima**.
- Modelo: `DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, random_state=42)`, con los 14 predictores originales.
- Evaluación única: entrenamiento con **117 043** filas y holdout de **29 261** filas.
- ROC AUC del holdout: **{auc:.12f}**; CV previamente registrado: **0.880587**; diferencia holdout menos CV: **{delta:+.12f}**.
- La condición estricta de AUC > 0.80 se cumplió. Un modelo nuevo se reentrenó con las **146 304** filas etiquetadas originales y produjo **62 702** probabilidades.
- Kaggle: identificador **58791609**, estado **COMPLETE**, puntuación pública **0.884**. Se efectuó **una sola submission**.
- El modelo final persistido se recargó y reprodujo las probabilidades del CSV con diferencia máxima **0.0**, bajo tolerancia absoluta **1e-12** y relativa **0**.

Artefactos de [SUB_001](99_Submissions/SUB_001/):

| Archivo | Contenido |
|---|---|
| [holdout_model.joblib](99_Submissions/SUB_001/holdout_model.joblib) | Árbol entrenado en el 80 %, usado para evaluar el holdout |
| [final_model.joblib](99_Submissions/SUB_001/final_model.joblib) | Modelo exacto reentrenado con el 100 % y utilizado para el envío |
| [SUB_001.csv](99_Submissions/SUB_001/SUB_001.csv) | CSV exacto enviado a Kaggle |
| [submission_manifest.json](99_Submissions/SUB_001/submission_manifest.json) | Métricas, procedencia, rutas, estado y hashes SHA-256 |
| [run_sub001.py](99_Submissions/SUB_001/run_sub001.py) | Código de verificación, evaluación única, reentrenamiento y persistencia |
| [kaggle_verification.json](99_Submissions/SUB_001/kaggle_verification.json) | Evidencia de las consultas oficiales del resultado |

La carpeta incluye configuración efectiva, versiones, esquema y orden de características, predicciones del holdout, comprobación de reproducibilidad y respuesta del envío. Un fallo de codificación de consola posterior al envío se resolvió consultando su estado, sin volver a enviar; queda registrado en `operational_events.json`.

Los scripts operativos tienen protecciones para evitar repetir la evaluación y el envío. No se deben volver a ejecutar como un experimento. Los notebooks y las conclusiones de fases anteriores permanecen intactos.

"""
    assert "## Primera submission verificada" not in readme
    readme = readme.replace("## Estructura del proyecto\n", operational + "## Estructura del proyecto\n", 1)
    readme = readme.replace("├── requirements.txt", "├── 99_Submissions/\n│   └── SUB_001/                       # Modelos, CSV enviado, código y manifiesto\n├── requirements.txt", 1)
    readme = readme.replace("| `test.csv` | 20 % del train original | 29 261 | Evaluación local reservada de la solución elegida |",
                            "| `test.csv` | 20 % del train original | 29 261 | Holdout evaluado una sola vez para SUB_001; no usar para optimizar |")
    old = "Los análisis exploratorios adicionales se retomarán cuando ayuden a diseñar o interpretar estos experimentos. El test local seguirá reservado y las mejoras se compararán inicialmente mediante validación cruzada dentro del nuevo entrenamiento. La elección final, el reentrenamiento y la generación y envío del CSV a Kaggle quedan para fases posteriores."
    new = "Los análisis exploratorios adicionales se retomarán cuando ayuden a diseñar o interpretar estos experimentos. Las mejoras se compararán mediante validación cruzada dentro del entrenamiento de desarrollo. El holdout ya fue evaluado para SUB_001 y no se utilizará para optimizar; tampoco debe presentarse una nueva consulta sobre él como una evaluación final intacta. El modelo operativo de SUB_001 ya incorpora esas filas en el reentrenamiento completo. Futuras submissions serán decisiones separadas.\n\n**Pendiente académico:** entregar el notebook mediante el buzón de la PUCP. El envío a Kaggle no sustituye esa entrega."
    assert old in readme
    readme = readme.replace(old, new)
    readme_path.write_text(readme, encoding="utf-8")
    manifest["project_readme"] = {"path": "README.md", "sha256": digest(readme_path)}
    checkpoint(manifest)
    saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert saved["status"] == "complete" and saved["kaggle"]["attempt_count"] == 1
    assert all(digest(ROOT / name) == info["sha256"] for name, info in saved["artifacts"].items())
    assert saved["reproducibility"]["passed"] and saved["holdout_evaluation_count"] == 1
    print(json.dumps({"status": saved["status"], "holdout_auc": auc, "cv_auc": 0.880587,
                      "delta": delta, "kaggle_ref": saved["kaggle"]["ref"],
                      "kaggle_status": saved["kaggle"]["status"], "public_score": 0.884,
                      "artifacts_verified": len(saved["artifacts"]),
                      "manifest": relative(MANIFEST)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
