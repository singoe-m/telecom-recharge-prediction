"""Envía SUB_002 una sola vez; permite verificar o reconciliar sin repetir el envío."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess

from prepare_sub002 import OUT, ROOT, MANIFEST, checkpoint, digest, new_json, read_json, verify_sources

CLI = Path(r'C:\Users\Singoe\AppData\Local\Programs\Python\Python313\Scripts\kaggle.exe')
MESSAGE = 'SUB_002 - XGBoost Parallel - XGBP_06 - reg_lambda=10'


def invoke(arguments, timeout=120):
    result = subprocess.run([str(CLI), *arguments], capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=timeout)
    return {'arguments': arguments, 'returncode': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr,
            'checked_at_utc': datetime.now(timezone.utc).isoformat()}


def verify(manifest):
    verify_sources(manifest)
    for relative, item in manifest['artifacts'].items():
        assert digest(ROOT / relative) == item['sha256'], relative
    assert manifest['test_evaluation_count'] == 3
    assert manifest['checks']['csv_matches_persisted_model']
    assert manifest['reproducibility']['passed']
    csv_path = ROOT / manifest['submission_csv']
    if manifest['kaggle'].get('submitted_file_sha256'):
        assert digest(csv_path) == manifest['kaggle']['submitted_file_sha256']
    return csv_path


def reconciliation(manifest, record_name):
    evidence = invoke(['competitions', 'submissions', manifest['competition'], '--format', 'json'])
    new_json(OUT / record_name, evidence)
    assert evidence['returncode'] == 0, 'La consulta falló; no repetir el envío.'
    records = json.loads(evidence['stdout'])
    reference = manifest['kaggle'].get('ref')
    if reference:
        matches = [item for item in records if str(item['ref']) == str(reference)]
    else:
        matches = [item for item in records if item.get('fileName') == 'SUB_002.csv'
                   and item.get('description') == MESSAGE]
    assert len(matches) <= 1
    if matches:
        item = matches[0]
        manifest['kaggle'].update(ref=str(item['ref']), status=str(item['status']),
            public_score=float(item['publicScore']) if item.get('publicScore') not in [None, ''] else None,
            private_score=float(item['privateScore']) if item.get('privateScore') not in [None, ''] else None,
            submitted_at_raw=item.get('date'), file_name=item.get('fileName'),
            description=item.get('description'), verification_record=(OUT / record_name).relative_to(ROOT).as_posix())
        status = str(item['status']).upper()
        manifest['status'] = ('complete' if status.endswith('COMPLETE') else
                              'kaggle_failed' if 'ERROR' in status or 'FAIL' in status else 'awaiting_kaggle_verification')
    else:
        manifest['status'] = 'submission_state_requires_reconciliation'
    checkpoint(manifest)
    print(json.dumps({'status': manifest['status'], 'kaggle': manifest['kaggle']}, ensure_ascii=True), flush=True)


def submit():
    manifest = read_json(MANIFEST)
    assert manifest['status'] == 'ready_to_submit' and manifest['kaggle']['attempt_count'] == 0
    csv_path = verify(manifest)
    version = invoke(['--version'])
    new_json(OUT / 'kaggle_cli_environment.json', {'path': str(CLI), **version})
    assert version['returncode'] == 0
    before = invoke(['competitions', 'submissions', manifest['competition'], '--format', 'json'])
    new_json(OUT / 'kaggle_preflight.json', before)
    assert before['returncode'] == 0
    rows = json.loads(before['stdout'])
    assert not any(item.get('fileName') == 'SUB_002.csv' or item.get('description') == MESSAGE for item in rows), 'Ya existe SUB_002 en Kaggle; reconciliar sin volver a enviar.'
    arguments = ['competitions', 'submit', manifest['competition'], '-f', str(csv_path),
                 '-m', MESSAGE, '--wait', '60']
    manifest['status'] = 'submission_request_started'
    manifest['kaggle'].update(attempt_count=1, status='request_started',
        submitted_file_sha256=digest(csv_path), message=MESSAGE,
        started_at_utc=datetime.now(timezone.utc).isoformat())
    checkpoint(manifest)
    try:
        evidence = invoke(arguments, timeout=180)
        new_json(OUT / 'kaggle_submit_response.json', evidence)
        reference = re.search(r'Submission ref:\s*(\d+)', evidence['stdout'] + '\n' + evidence['stderr'], re.I)
        if reference:
            manifest['kaggle']['ref'] = reference.group(1)
        manifest['kaggle']['submit_returncode'] = evidence['returncode']
        manifest['status'] = 'awaiting_kaggle_verification'
        checkpoint(manifest)
    except Exception as error:
        manifest['status'] = 'submission_state_requires_reconciliation'
        manifest['kaggle']['request_exception'] = {'type': type(error).__name__, 'message': str(error)}
        checkpoint(manifest)
    # Reconciliar mediante una consulta de lectura incluso ante un timeout.
    reconciliation(manifest, 'kaggle_verification.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--verify', action='store_true', help='Verificar hashes locales sin enviar ni consultar Kaggle.')
    group.add_argument('--reconcile', action='store_true', help='Consultar Kaggle sin enviar de nuevo.')
    args = parser.parse_args()
    if args.verify:
        state = read_json(MANIFEST)
        verify(state)
        print(json.dumps({'status': state['status'], 'kaggle': state['kaggle'], 'hashes_valid': True}, ensure_ascii=True))
    elif args.reconcile:
        state = read_json(MANIFEST)
        assert state['kaggle']['attempt_count'] == 1
        name = datetime.now(timezone.utc).strftime('kaggle_reconciliation_%Y%m%d_%H%M%S_%f.json')
        reconciliation(state, name)
    else:
        submit()
