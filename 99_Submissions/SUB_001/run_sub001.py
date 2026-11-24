"""One-time local preparation for SUB_001; never submits or reruns a holdout evaluation."""
from __future__ import annotations

import ast
import json
import platform
import re
import sys
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RAW = ROOT / "00_data" / "raw"
SPLIT = ROOT / "00_data" / "split_80_20"
NOTEBOOK = ROOT / "04_Modelamiento_basico" / "01_modelamiento_basico.ipynb"
MANIFEST = OUT / "submission_manifest.json"
TARGET, ID = "RECARGA", "ID"
ATOL, RTOL = 1e-12, 0.0


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def checkpoint(manifest: dict) -> None:
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["artifacts"] = {
        relative(p): {"sha256": digest(p), "bytes": p.stat().st_size}
        for p in sorted(OUT.iterdir())
        if p.is_file() and p != MANIFEST and not p.name.endswith(".tmp")
    }
    temporary = OUT / "submission_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(MANIFEST)


def main() -> None:
    if MANIFEST.exists() or (OUT / "holdout_model.joblib").exists():
        raise RuntimeError("SUB_001 already started. Do not repeat evaluation or overwrite artifacts; inspect manifest.")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    trees = [ast.parse(s) for s in code_cells]
    constants = {}
    for tree in trees:
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for name in node.targets:
                    if isinstance(name, ast.Name):
                        constants[name.id] = ast.literal_eval(node.value)
    calls = [node for tree in trees for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id == "DecisionTreeClassifier"]
    assert len(calls) == 1 and not calls[0].args
    parameters = {}
    for keyword in calls[0].keywords:
        assert keyword.arg is not None
        parameters[keyword.arg] = (constants[keyword.value.id] if isinstance(keyword.value, ast.Name)
                                   else ast.literal_eval(keyword.value))
    assert parameters == {"max_depth": 5, "min_samples_leaf": 100, "random_state": 42}
    assert constants["SEED"] == 42 and constants["N_SPLITS"] == 5

    summary_text = "\n".join(
        "".join(output.get("data", {}).get("text/plain", []))
        for cell in notebook["cells"] if cell["cell_type"] == "code"
        and "summary = results.groupby" in "".join(cell["source"])
        for output in cell.get("outputs", [])
    )
    cv_match = re.search(r"arbol_pequeno\s+(0\.\d+)\s+(0\.\d+)\s+(0\.\d+)\s+(0\.\d+)", summary_text)
    assert cv_match, "Missing saved CV results; do not retrain CV."
    cv_mean, cv_std, cv_min, cv_max = map(float, cv_match.groups())
    assert cv_mean == 0.880587

    sources = {"train_original": RAW / "train.csv", "kaggle_test_original": RAW / "test.csv",
               "sample_submission": RAW / "submission.csv", "train_local": SPLIT / "train.csv",
               "holdout_local": SPLIT / "test.csv", "kaggle_val": SPLIT / "val.csv",
               "split_metadata": SPLIT / "split_metadata.json", "baseline_notebook": NOTEBOOK}
    source_hashes = {key: digest(path) for key, path in sources.items()}
    split_metadata = json.loads(sources["split_metadata"].read_text(encoding="utf-8"))
    for name in ["train.csv", "test.csv", "val.csv"]:
        assert digest(SPLIT / name) == split_metadata["outputs_sha256"][name], f"Changed partition: {name}"
    assert source_hashes["train_original"] == split_metadata["sources_sha256"]["train.csv"]
    assert source_hashes["kaggle_val"] == source_hashes["kaggle_test_original"]

    train = pd.read_csv(sources["train_local"])
    holdout = pd.read_csv(sources["holdout_local"])
    original = pd.read_csv(sources["train_original"])
    val = pd.read_csv(sources["kaggle_val"])
    sample = pd.read_csv(sources["sample_submission"])
    assert (len(train), len(holdout), len(original), len(val)) == (117043, 29261, 146304, 62702)
    features = [c for c in train.columns if c not in [ID, TARGET]]
    assert len(features) == 14 and len(set(features)) == 14
    assert list(original.columns) == list(train.columns) == list(holdout.columns)
    assert list(val.columns) == [ID, *features] and TARGET not in val
    assert list(sample.columns) == [ID, TARGET] and sample[ID].equals(val[ID])
    for frame in [train, holdout, original, val]:
        assert frame[ID].notna().all() and frame[ID].is_unique
        values = frame[features]
        assert values.select_dtypes(include="number").shape[1] == len(features)
        assert np.isfinite(values.to_numpy(dtype=float)).all()
    for frame in [train, holdout, original]:
        assert frame[TARGET].notna().all() and set(frame[TARGET].unique()) == {0, 1}
    assert set(train[ID]).isdisjoint(holdout[ID])
    assert set(original[ID]).isdisjoint(val[ID])
    pd.testing.assert_frame_equal(
        pd.concat([train, holdout]).set_index(ID).sort_index(),
        original.set_index(ID).sort_index(), check_exact=False, rtol=1e-12, atol=1e-12)
    template = DecisionTreeClassifier(**parameters)
    environment = {"python": platform.python_version(), "executable": relative(Path(sys.executable)),
                   "platform": platform.platform(),
                   "dependencies": {name: version(name) for name in
                                    ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "threadpoolctl"]}}
    assert environment["python"] == "3.13.3"
    assert environment["dependencies"]["scikit-learn"] == split_metadata["versions"]["scikit-learn"]
    schema = {"id_column": ID, "target": TARGET, "positive_class": 1, "features": features,
              "dtypes": {name: str(train[name].dtype) for name in features},
              "submission_columns": [ID, TARGET], "expected_submission_rows": 62702}
    config = {"estimator": "sklearn.tree.DecisionTreeClassifier", "explicit_parameters": parameters,
              "effective_parameters": template.get_params(deep=True),
              "holdout_gate": {"metric": "roc_auc", "operator": ">", "threshold": 0.80},
              "notebook": relative(NOTEBOOK), "code": relative(Path(__file__)),
              "cv": {"type": "StratifiedKFold", "n_splits": 5, "shuffle": True, "random_state": 42},
              "prediction_reproducibility_tolerance": {"atol": ATOL, "rtol": RTOL}}
    manifest = {"submission_id": "SUB_001", "status": "inputs_verified",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "created_at_lima": datetime.now(ZoneInfo("America/Lima")).isoformat(),
                "competition": "desafio-de-programacion-2026-2",
                "submission_message": "SUB_001 - Decision Tree Baseline - max_depth=5",
                "sources": {key: {"path": relative(path), "sha256": source_hashes[key]}
                            for key, path in sources.items()},
                "checks": {"original_equals_local_partition_union": True, "original_disjoint_from_kaggle": True,
                           "split_hashes_match": True},
                "holdout_evaluation_count": 0,
                "configuration": relative(OUT / "training_config.json"),
                "environment": relative(OUT / "environment.json"),
                "schema": relative(OUT / "feature_schema.json"),
                "kaggle": {"attempt_count": 0, "status": "not_submitted", "ref": None, "public_score": None}}
    write_new(OUT / "environment.json", environment)
    write_new(OUT / "feature_schema.json", schema)
    write_new(OUT / "training_config.json", config)
    write_new(OUT / "notebook_configuration_reference.json", {
        "notebook": relative(NOTEBOOK), "sha256": source_hashes["baseline_notebook"],
        "configuration_cells": [s for s in code_cells if "models = {" in s or "N_SPLITS = 5" in s],
        "saved_cv_summary": summary_text})
    checkpoint(manifest)
    try:
        evaluated_model = DecisionTreeClassifier(**parameters)
        start = perf_counter()
        evaluated_model.fit(train[features], train[TARGET])
        holdout_fit_seconds = perf_counter() - start
        joblib.dump(evaluated_model, OUT / "holdout_model.joblib", compress=3)
        manifest["status"] = "holdout_evaluation_started"
        manifest["holdout_evaluation_count"] = 1
        checkpoint(manifest)
        positive_index = int(np.flatnonzero(evaluated_model.classes_ == 1)[0])
        holdout_probabilities = evaluated_model.predict_proba(holdout[features])[:, positive_index]
        # The only holdout metric calculation in this procedure.
        holdout_auc = float(roc_auc_score(holdout[TARGET], holdout_probabilities))
        metrics = {"cv_auc_mean_previously_recorded": cv_mean, "cv_auc_std": cv_std,
                   "cv_auc_min": cv_min, "cv_auc_max": cv_max,
                   "cv_source_precision": "six decimals from saved notebook; CV not rerun",
                   "holdout_auc": holdout_auc, "holdout_minus_cv_auc": holdout_auc - cv_mean,
                   "train_rows": len(train), "holdout_rows": len(holdout), "final_training_rows": None,
                   "holdout_evaluation_count": 1, "holdout_gate_passed": holdout_auc > 0.80,
                   "holdout_fit_seconds": holdout_fit_seconds}
        write_new(OUT / "metrics.json", metrics)
        pd.DataFrame({ID: holdout[ID], TARGET: holdout[TARGET], "probability": holdout_probabilities}).to_csv(
            OUT / "holdout_predictions.csv", index=False, encoding="utf-8", mode="x")
        manifest["metrics"] = metrics
        manifest["models"] = {"holdout": {"path": relative(OUT / "holdout_model.joblib"), "training_rows": len(train)}}
        manifest["status"] = "holdout_passed" if holdout_auc > 0.80 else "stopped_holdout_threshold"
        checkpoint(manifest)
        print(f"Holdout AUC: {holdout_auc:.12f}; CV: {cv_mean:.6f}; delta: {holdout_auc - cv_mean:+.12f}", flush=True)
        if not holdout_auc > 0.80:
            print("Threshold not passed. No full training or submission.", flush=True)
            return

        final_model = DecisionTreeClassifier(**parameters)
        start = perf_counter()
        final_model.fit(original[features], original[TARGET])
        metrics["final_fit_seconds"] = perf_counter() - start
        metrics["final_training_rows"] = len(original)
        assert final_model is not evaluated_model
        assert final_model.get_params() == evaluated_model.get_params()
        assert list(final_model.feature_names_in_) == features
        joblib.dump(final_model, OUT / "final_model.joblib", compress=3)
        probabilities = final_model.predict_proba(val[features])[:, int(np.flatnonzero(final_model.classes_ == 1)[0])]
        submission = pd.DataFrame({ID: val[ID], TARGET: probabilities})
        assert len(submission) == 62702 and list(submission.columns) == [ID, TARGET]
        assert submission[ID].is_unique and submission[ID].equals(val[ID])
        assert submission.notna().all().all() and np.isfinite(submission.to_numpy(dtype=float)).all()
        assert submission[TARGET].between(0, 1).all()
        csv_path = OUT / "SUB_001.csv"
        submission.to_csv(csv_path, index=False, encoding="utf-8", float_format="%.17g", mode="x")
        saved_csv = pd.read_csv(csv_path, float_precision="round_trip")
        assert list(saved_csv.columns) == [ID, TARGET] and saved_csv[ID].equals(val[ID])
        assert saved_csv[TARGET].between(0, 1).all() and np.isfinite(saved_csv[TARGET]).all()
        restored = joblib.load(OUT / "final_model.joblib")
        reproduced = restored.predict_proba(val[features])[:, int(np.flatnonzero(restored.classes_ == 1)[0])]
        np.testing.assert_allclose(reproduced, saved_csv[TARGET].to_numpy(), atol=ATOL, rtol=RTOL)
        reproducibility = {"passed": True, "rows": len(val), "atol": ATOL, "rtol": RTOL,
                           "max_absolute_difference": float(np.max(np.abs(reproduced - saved_csv[TARGET].to_numpy()))),
                           "model": relative(OUT / "final_model.joblib"), "csv": relative(csv_path)}
        write_new(OUT / "reproducibility.json", reproducibility)
        # This is an in-run update to this run's metrics, not an overwrite of a prior run.
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        assert all(digest(path) == source_hashes[key] for key, path in sources.items())
        manifest["models"]["final"] = {"path": relative(OUT / "final_model.joblib"), "training_rows": len(original)}
        manifest["submission_csv"] = relative(csv_path)
        manifest["reproducibility"] = reproducibility
        manifest["checks"]["sources_unchanged_after_preparation"] = True
        manifest["status"] = "ready_to_submit"
        checkpoint(manifest)
        print(f"Final model fitted with {len(original)} rows. CSV ready: {csv_path}", flush=True)
        print(f"Reload reproducibility passed: max difference={reproducibility['max_absolute_difference']}; atol={ATOL}", flush=True)
    except Exception as exc:
        manifest["status"] = "local_preparation_failed"
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
        checkpoint(manifest)
        raise


if __name__ == "__main__":
    main()
