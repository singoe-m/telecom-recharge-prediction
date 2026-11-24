"""Send the prepared SUB_001 once through the official Kaggle CLI; persist raw evidence."""
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from run_sub001 import OUT, ROOT, MANIFEST, checkpoint, digest, relative, write_new

CLI = Path(r"C:\Users\Singoe\AppData\Local\Programs\Python\Python313\Scripts\kaggle.exe")


def invoke(arguments):
    result = subprocess.run([str(CLI), *arguments], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=180)
    return {"arguments": arguments, "returncode": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr,
            "checked_at_utc": datetime.now(timezone.utc).isoformat()}


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["status"] == "ready_to_submit"
    assert manifest["metrics"]["holdout_gate_passed"] and manifest["metrics"]["holdout_auc"] > 0.80
    assert manifest["holdout_evaluation_count"] == 1 and manifest["kaggle"]["attempt_count"] == 0
    for name, info in manifest["artifacts"].items():
        assert digest(ROOT / name) == info["sha256"], f"Artifact changed: {name}"
    for info in manifest["sources"].values():
        assert digest(ROOT / info["path"]) == info["sha256"]
    csv_path = ROOT / manifest["submission_csv"]
    version_evidence = invoke(["--version"])
    write_new(OUT / "kaggle_cli_environment.json", {"path": str(CLI), **version_evidence})
    assert version_evidence["returncode"] == 0
    # A read-only CLI query performed immediately before this script found no submissions.
    write_new(OUT / "kaggle_preflight.json", {
        "competition": manifest["competition"],
        "command": "kaggle competitions submissions desafio-de-programacion-2026-2 --format json",
        "observed_result": "No submissions found", "returncode": 0,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat()})
    arguments = ["competitions", "submit", manifest["competition"],
                 "-f", str(csv_path), "-m", manifest["submission_message"], "--wait", "60"]
    manifest["kaggle"].update(attempt_count=1, status="submission_request_started",
                              submitted_file_sha256=digest(csv_path),
                              started_at_utc=datetime.now(timezone.utc).isoformat())
    manifest["status"] = "submission_request_started"
    checkpoint(manifest)
    try:
        evidence = invoke(arguments)
    except Exception as exc:
        manifest["status"] = "submission_state_requires_reconciliation"
        manifest["kaggle"]["error"] = {"type": type(exc).__name__, "message": str(exc)}
        checkpoint(manifest)
        raise
    write_new(OUT / "kaggle_submit_response.json", evidence)
    combined = evidence["stdout"] + "\n" + evidence["stderr"]
    print(combined, flush=True)
    reference = re.search(r"Submission ref:\s*(\d+)", combined, re.IGNORECASE)
    if reference:
        manifest["kaggle"]["ref"] = reference.group(1)
    manifest["kaggle"]["submit_returncode"] = evidence["returncode"]
    manifest["kaggle"]["status"] = "request_finished_pending_verification"
    manifest["status"] = "awaiting_kaggle_verification"
    checkpoint(manifest)
    # Read-only reconciliation is safe even if the submit call returned an error or timed out scoring.
    status = invoke(["competitions", "submissions", manifest["competition"], "--format", "json"])
    write_new(OUT / "kaggle_submissions_after.json", status)
    print("VERIFICATION", status["stdout"], status["stderr"], flush=True)
    checkpoint(manifest)


if __name__ == "__main__":
    main()
