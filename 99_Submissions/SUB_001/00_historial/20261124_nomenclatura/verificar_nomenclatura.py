"""Read-only verification of active paths, hashes, imports and loading; never fits or scores."""
import ast
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import joblib
import nbformat

HISTORY = Path(__file__).resolve().parent
ROOT = HISTORY.parents[3]
SUB = ROOT / '99_Submissions' / 'SUB_001'
DIAG = ROOT / '05_Evaluacion_errores_SUB_001'
RESULTS = DIAG / '00_resultados'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    checked_links = 0
    notebook_count = 0
    dirs = [p for p in ROOT.iterdir() if p.is_dir() and p.name not in ['.venv', '00_data', '99_Submissions']]
    documents = [(ROOT / 'README.md', (ROOT / 'README.md').read_text(encoding='utf-8'))]
    for directory in dirs:
        for path in directory.rglob('*'):
            if path.suffix == '.ipynb':
                nb = nbformat.read(path, as_version=4)
                nbformat.validate(nb)
                notebook_count += 1
                for cell in nb.cells:
                    if cell.cell_type == 'code':
                        ast.parse(cell.source)
                documents.append((path, '\n'.join(c.source for c in nb.cells if c.cell_type == 'markdown')))
            elif path.suffix == '.md':
                documents.append((path, path.read_text(encoding='utf-8')))
    for path, text in documents:
        assert '\ufffd' not in text, path
        for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', text):
            link = link.strip('<>').split('#')[0]
            if not link or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', link):
                continue
            target = path.parent / link
            assert target.exists(), f'Broken link: {path.relative_to(ROOT)} -> {link}'
            checked_links += 1
    for path in list(SUB.glob('*.py')) + [DIAG / 'metricas_oof.py']:
        ast.parse(path.read_text(encoding='utf-8'))

    manifest = load(SUB / 'submission_manifest.json')
    for name, info in manifest['artifacts'].items():
        path = ROOT / name
        assert path.is_file() and sha(path) == info['sha256'], f'Artifact mismatch: {name}'
    for name, info in manifest['sources'].items():
        path = ROOT / info['path']
        assert path.is_file() and sha(path) == info['sha256'], f'Source mismatch: {name}'
    assert sha(ROOT / manifest['project_readme']['path']) == manifest['project_readme']['sha256']
    for key in ['configuration', 'environment', 'schema', 'submission_csv']:
        assert (ROOT / manifest[key]).is_file(), key
    assert (ROOT / manifest['kaggle']['verification']).is_file()
    config = load(ROOT / manifest['configuration'])
    schema = load(ROOT / manifest['schema'])
    assert (ROOT / config['notebook']).is_file() and (ROOT / config['code']).is_file()
    reference = load(SUB / 'notebook_configuration_reference.json')
    assert sha(ROOT / reference['notebook']) == reference['sha256']
    assert sha(ROOT / reference['historical_notebook_snapshot']) == reference['historical_notebook_sha256']
    for kind, expected in [('holdout', 117043), ('final', 146304)]:
        model = joblib.load(ROOT / manifest['models'][kind]['path'])
        assert int(model.tree_.n_node_samples[0]) == expected
        assert list(model.feature_names_in_) == schema['features']
        assert model.get_params() == config['effective_parameters']
    reproducibility = load(SUB / 'reproducibility.json')
    assert (ROOT / reproducibility['model']).is_file() and (ROOT / reproducibility['csv']).is_file()

    provenance = load(RESULTS / 'oof_procedencia.json')
    assert sha(ROOT / provenance['notebook_before_expansion_snapshot']) == provenance['notebook_before_expansion_sha256']
    assert (ROOT / provenance['current_notebook_path']).is_file()
    diagnostic_manifest = load(RESULTS / 'diagnostico_manifest.json')
    assert sha(ROOT / diagnostic_manifest['notebook_path']) == diagnostic_manifest['notebook_sha256']
    assert sha(ROOT / diagnostic_manifest['module_path']) == diagnostic_manifest['module_sha256']
    assert (ROOT / diagnostic_manifest['results_directory']).is_dir()
    for name, expected in diagnostic_manifest['files_sha256'].items():
        assert sha(RESULTS / name) == expected, name
    for name, expected in diagnostic_manifest['models_unchanged_sha256'].items():
        assert sha(SUB / name) == expected, name
    migration = load(HISTORY / 'migracion.json')
    for name, expected in migration['protected_files_sha256'].items():
        assert sha(ROOT / name) == expected
    for name, info in migration['originals'].items():
        assert sha(ROOT / info['snapshot']) == info['sha256']

    # Execute only the notebook's import, integrity and frozen-data loading cells.
    # These contain no fit/prediction/scoring calls, exports or network requests.
    notebook_path = DIAG / '01_diagnostico_roc_SUB_001.ipynb'
    notebook = load(notebook_path)
    scope = {'__name__': '__reference_loading_check__'}
    cwd = Path.cwd()
    try:
        os.chdir(DIAG)
        for index in [2, 4, 6]:
            source = ''.join(notebook['cells'][index]['source'])
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Call):
                    name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', '')
                    assert name not in ['fit', 'predict', 'predict_proba', 'roc_auc_score', 'log_loss', 'to_csv', 'write_text']
            exec(compile(source, str(notebook_path) + f':cell{index}', 'exec'), scope)
            scope['display'] = lambda *args, **kwargs: None
        assert len(scope['diagnostic']) == 117043
    finally:
        os.chdir(cwd)

    # Completed operational scripts must stop before fitting, writes or a new upload.
    sys.path.insert(0, str(SUB))
    import run_sub001
    import submit_once
    import finalize_sub001
    assert run_sub001.NOTEBOOK == ROOT / '04_Modelamiento_basico' / '01_modelamiento_basico.ipynb'
    assert run_sub001.ROOT == ROOT

    def forbidden(*args, **kwargs):
        raise RuntimeError('Unexpected operational side effect during guard verification')

    def check_guard(function, exception, expected_message=None):
        try:
            function()
        except exception as exc:
            if expected_message:
                assert expected_message in str(exc)
        else:
            raise AssertionError('Completed-run replay was not blocked')

    # In addition to the initial guards, prevent accidental writes/network during this check.
    run_sub001.checkpoint = forbidden
    submit_once.checkpoint = forbidden
    finalize_sub001.checkpoint = forbidden
    submit_once.invoke = forbidden
    finalize_sub001.write_new = forbidden
    check_guard(run_sub001.main, RuntimeError, 'already started')
    check_guard(submit_once.main, AssertionError)
    check_guard(finalize_sub001.main, RuntimeError, 'already complete')
    assert manifest['status'] == 'complete' and manifest['kaggle']['attempt_count'] == 1
    assert manifest['holdout_evaluation_count'] == 1
    print(json.dumps({'notebooks_validated': notebook_count, 'local_links_checked': checked_links,
                      'submission_artifacts_hash_verified': len(manifest['artifacts']),
                      'oof_rows_loaded': len(scope['diagnostic']), 'models_reloaded_without_predictions': 2,
                      'operational_replay_guards_verified': 3, 'fit_or_score_performed': False,
                      'network_requests_performed': False}, ensure_ascii=True))


if __name__ == '__main__':
    main()
