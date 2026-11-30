"""Envío único de SUB_003; --reconcile solo consulta su estado en Kaggle."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess

from prepare_sub003 import OUT, ROOT, MANIFEST, checkpoint, digest, load_json, save_json, verify

CLI = Path(r'C:\Users\Singoe\AppData\Local\Programs\Python\Python313\Scripts\kaggle.exe')
MESSAGE = 'SUB_003 - XGBP_06 85% + MLP_S 15% - horizontal blending'


def invoke(arguments):
    result = subprocess.run([str(CLI), *arguments], capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=90)
    return {'arguments': arguments, 'returncode': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr,
            'checked_at_utc': datetime.now(timezone.utc).isoformat()}


def reconcile(m):
    evidence = invoke(['competitions', 'submissions', m['competition'], '--format', 'json'])
    name = datetime.now(timezone.utc).strftime('kaggle_verification_%Y%m%d_%H%M%S.json')
    save_json(OUT / name, evidence)
    assert evidence['returncode'] == 0, 'Consulta fallida; no volver a enviar.'
    rows = json.loads(evidence['stdout'])
    reference = m['kaggle'].get('ref')
    matches = [r for r in rows if str(r['ref']) == reference] if reference else [
        r for r in rows if r.get('fileName') == 'SUB_003.csv' and r.get('description') == MESSAGE]
    assert len(matches) <= 1
    if matches:
        row = matches[0]
        m['kaggle'].update(ref=str(row['ref']), status=str(row['status']),
            public_score=float(row['publicScore']) if row.get('publicScore') not in [None, ''] else None,
            private_score=float(row['privateScore']) if row.get('privateScore') not in [None, ''] else None,
            submitted_at_raw=row.get('date'), file_name=row.get('fileName'), description=row.get('description'),
            verification_record=(OUT / name).relative_to(ROOT).as_posix())
        status = str(row['status']).upper()
        m['status'] = ('complete' if status.endswith('COMPLETE') else
                       'kaggle_failed' if 'ERROR' in status or 'FAIL' in status else 'awaiting_kaggle_verification')
    else:
        m['status'] = 'submission_state_requires_reconciliation'
    checkpoint(m)
    print(json.dumps({'status': m['status'], 'kaggle': m['kaggle']}), flush=True)


def submit():
    m = load_json(MANIFEST)
    assert m['status'] == 'ready_to_submit' and m['kaggle']['attempt_count'] == 0
    verify()  # Integridad y reproducción desde modelos, sin volver a evaluar test.
    before = invoke(['competitions', 'submissions', m['competition'], '--format', 'json'])
    save_json(OUT / 'kaggle_preflight.json', before)
    assert before['returncode'] == 0
    assert not any(r.get('fileName') == 'SUB_003.csv' or r.get('description') == MESSAGE
                   for r in json.loads(before['stdout'])), 'SUB_003 ya existe; reconciliar sin repetir envío.'
    csv = ROOT / m['submission_csv']
    m['status'] = 'submission_request_started'
    m['kaggle'].update(attempt_count=1, status='request_started', submitted_file_sha256=digest(csv),
                       message=MESSAGE, authorization='Instruccion explicita del usuario: Ok, subelo',
                       started_at_utc=datetime.now(timezone.utc).isoformat())
    checkpoint(m)  # Bloqueo persistido antes de cualquier petición de envío.
    try:
        evidence = invoke(['competitions', 'submit', m['competition'], '-f', str(csv),
                           '-m', MESSAGE, '--wait', '20'])
        save_json(OUT / 'kaggle_submit_response.json', evidence)
        ref = re.search(r'Submission ref:\s*(\d+)', evidence['stdout'] + '\n' + evidence['stderr'], re.I)
        if ref:
            m['kaggle']['ref'] = ref.group(1)
        m['kaggle']['submit_returncode'] = evidence['returncode']
        m['status'] = 'awaiting_kaggle_verification'
    except Exception as error:
        m['status'] = 'submission_state_requires_reconciliation'
        m['kaggle']['request_exception'] = {'type': type(error).__name__, 'message': str(error)}
    checkpoint(m)
    reconcile(m)  # Solo lectura, incluso si la respuesta de envío fue ambigua.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reconcile', action='store_true')
    args = parser.parse_args()
    if args.reconcile:
        manifest = load_json(MANIFEST)
        assert manifest['kaggle']['attempt_count'] == 1
        reconcile(manifest)
    else:
        submit()
