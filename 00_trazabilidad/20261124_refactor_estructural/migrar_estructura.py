"""Migración estructural única. No importa ni entrena modelos."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
TRACE = Path(__file__).resolve().parent
RECORD = TRACE / 'migracion.json'
NAMES = ['01_arboles_y_random_forest.ipynb',
         '02_boosting_lightgbm_catboost_xgboost.ipynb',
         '03_bosques_paralelos_extra_trees_y_dart.ipynb']
MOVES = {f'06_Modelos_avanzados/{name}': f'06_Modelos_avanzados/notebooks/{name}'
         for name in NAMES}
RUNS = ['RUN_20261124_191946_164533', 'BOOST_20261124_205929_062145']


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    if RECORD.exists():
        raise FileExistsError('La migración ya está registrada; no repetir.')
    initial = json.loads((TRACE / 'inventario_inicial.json').read_text(encoding='utf-8'))
    for item in initial['files']:
        assert digest(ROOT / item['path']) == item['sha256'], item['path']
    manifests = [f'06_Modelos_avanzados/00_resultados/{run}/experiment_manifest.json' for run in RUNS]
    for rel in ['README.md', '99_Submissions/SUB_001/submission_manifest.json', *manifests]:
        dest = TRACE / 'originales' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    notebook_changes = []
    for old, new in MOVES.items():
        src, dst = ROOT / old, ROOT / new
        assert src.resolve().is_relative_to(ROOT.resolve())
        assert dst.resolve().is_relative_to(ROOT.resolve()) and not dst.exists()
        nb = json.loads(src.read_text(encoding='utf-8'))
        for cell in nb['cells']:
            code = ''.join(cell['source'])
            if cell['cell_type'] == 'markdown':
                code = code.replace('](../', '](../../')
            else:
                for old_path, new_path in MOVES.items():
                    code = code.replace(old_path, new_path)
            if code != ''.join(cell['source']):
                cell['source'] = code.splitlines(keepends=True)
        dst.parent.mkdir(exist_ok=True)
        src.rename(dst)
        dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        notebook_changes.append({'old': old, 'new': new, 'sha256_after': digest(dst)})
    # Actualizar primero RUN; BOOST contiene su hash como referencia encadenada.
    for rel in manifests:
        path = ROOT / rel
        manifest = json.loads(path.read_text(encoding='utf-8'))
        manifest['notebook'] = MOVES[manifest['notebook']]
        if 'reference_experiment' in manifest:
            manifest['reference_experiment_sha256'] = digest(ROOT / manifest['reference_experiment'])
        manifest['structural_refactor'] = {
            'record': RECORD.relative_to(ROOT).as_posix(),
            'previous_manifest': (TRACE / 'originales' / rel).relative_to(ROOT).as_posix(),
            'scientific_artifacts_changed': False,
        }
        write_json(path, manifest)
    backup = ROOT / '.local_backups/20261124_pre_refactor.zip'
    write_json(RECORD, {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'baseline_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        'moves': notebook_changes,
        'manifests_updated': manifests + ['99_Submissions/SUB_001/submission_manifest.json'],
        'local_full_backup': {'path': backup.relative_to(ROOT).as_posix(), 'sha256': digest(backup)},
        'shared_components_extracted': [],
        'reason_no_extraction': 'Conservar registros independientes y evitar dependencias nuevas sin beneficio verificable sobre resultados históricos.',
        'models_fitted': False, 'holdout_evaluated': False, 'submissions_performed': False,
    })
    print('Trasladados:', len(MOVES), '| datos, modelos, OOF y tablas de métricas sin cambios.')
