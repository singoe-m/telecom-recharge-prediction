"""Comprueba un checkpoint local sin entrenar, predecir, evaluar test ni acceder a Kaggle."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / '00_trazabilidad/20261124_post_SUB_002/checkpoint.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_hash(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def notebook_source_hash(path):
    notebook = load(path)
    source = {'nbformat': notebook['nbformat'], 'nbformat_minor': notebook['nbformat_minor'],
        'cells': [{'cell_type': cell['cell_type'], 'source': ''.join(cell['source'])}
                  for cell in notebook['cells']]}
    return sha256(json.dumps(source, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def local(relative):
    path = (ROOT / relative).resolve()
    assert path.is_relative_to(ROOT.resolve()) and path.is_file(), relative
    return path


def verify(record_path):
    record = load(record_path)
    checked = 0
    for relative, expected in record['files_sha256'].items():
        assert file_hash(local(relative)) == expected, relative
        checked += 1
    for relative, expected in record['notebook_sources_sha256'].items():
        assert notebook_source_hash(local(relative)) == expected, relative
    manifest = load(local(record['submission_manifest']))
    assert manifest['status'] == 'complete'
    assert manifest['submission_id'] == 'SUB_002' and manifest['test_evaluation_count'] == 3
    kaggle = manifest['kaggle']
    assert kaggle['attempt_count'] == 1 and kaggle['status'].endswith('COMPLETE')
    assert kaggle['ref'] == record['kaggle_ref'] and kaggle['public_score'] == record['public_score']
    for key, item in manifest['sources'].items():
        assert file_hash(local(item['path'])) == item['sha256'], key
        checked += 1
    for relative, item in manifest['artifacts'].items():
        assert file_hash(local(relative)) == item['sha256'], relative
        checked += 1
    for relative, expected in manifest['sub001_preserved_sha256'].items():
        assert file_hash(local(relative)) == expected, relative
        checked += 1
    # La referencia documental de SUB_001 es histórica; no exige congelar el README actual.
    for item in record['historical_document_references']:
        historical = load(local(item['manifest']))[item['field']]
        assert historical['path'] == item['original_path']
        assert historical['sha256'] == file_hash(local(item['snapshot']))

    metrics = load(local('99_Submissions/SUB_002/metrics.json'))
    assert len(metrics['test_results']) == 3
    assert {item['configuration'] for item in metrics['test_results']} == {'XGBP_06', 'CAT_07', 'LGB_06'}
    assert all(item['evaluation_count'] == 1 for item in metrics['test_results'])
    ranked = sorted(metrics['test_results'], key=lambda item: (-item['test_auc'], item['test_log_loss'],
        item['test_brier'], item['configuration']))
    assert ranked[0]['configuration'] == manifest['selected_configuration'] == 'XGBP_06'
    assert ranked[0]['test_auc'] == manifest['selected_test_auc']
    assert manifest['final_training_rows'] == 146304 and manifest['submission_rows'] == 62702
    evidence = load(local(kaggle['verification_record']))
    assert evidence['returncode'] == 0
    matches = [item for item in json.loads(evidence['stdout']) if str(item['ref']) == kaggle['ref']]
    assert len(matches) == 1
    assert matches[0]['status'].endswith('COMPLETE') and float(matches[0]['publicScore']) == kaggle['public_score']
    assert matches[0]['fileName'] == 'SUB_002.csv'
    csv_path = local(manifest['submission_csv'])
    assert file_hash(csv_path) == kaggle['submitted_file_sha256']
    schema = load(local('99_Submissions/SUB_002/feature_schema.json'))
    identifiers = []
    with csv_path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == schema['submission_columns']
        for row in reader:
            identifiers.append(row[schema['id_column']])
            p = float(row[schema['target']])
            assert math.isfinite(p) and 0 <= p <= 1
    assert len(identifiers) == len(set(identifiers)) == 62702
    with local(manifest['sources']['sample_submission']['path']).open(encoding='utf-8', newline='') as stream:
        assert identifiers == [row[schema['id_column']] for row in csv.DictReader(stream)]
    certificate = load(local('99_Submissions/SUB_002/reproducibility.json'))
    assert certificate['passed'] and certificate['max_absolute_difference'] == 0.0
    assert certificate['model'] == manifest['final_model'] and certificate['csv'] == manifest['submission_csv']
    return {'status': 'passed', 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'checkpoint': record_path.relative_to(ROOT).as_posix(), 'hash_checks': checked,
        'notebook_sources_checked': len(record['notebook_sources_sha256']),
        'submission_id': manifest['submission_id'], 'kaggle_ref': kaggle['ref'],
        'public_score': kaggle['public_score'], 'submission_attempt_count': kaggle['attempt_count'],
        'csv_rows': len(identifiers), 'sub001_unchanged': True,
        'historical_readme_reference_resolved': True,
        'reproducibility_certificate_preserved': True,
        'training_performed': False, 'predictions_computed': False,
        'test_metrics_recomputed': False, 'network_requests_performed': False,
        'full_training_reproducibility_claimed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT)
    parser.add_argument('--informe', type=Path, help='Guardar exclusivamente el informe de integridad.')
    args = parser.parse_args()
    result = verify(args.checkpoint.resolve())
    payload = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.informe:
        args.informe.write_text(payload, encoding='utf-8')
    print(payload, end='')
