"""One-time path migration. Preserves original files, predictions, models and outputs."""
import ast
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

HISTORY = Path(__file__).resolve().parent
ROOT = HISTORY.parents[3]
SUB = ROOT / '99_Submissions' / 'SUB_001'
DIAG = ROOT / '05_Evaluacion_errores_SUB_001'
RESULTS = DIAG / '00_resultados'
ORIGINALS = HISTORY / 'originales'
REPORT = HISTORY / 'migracion.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    assert (ROOT / 'README.md').is_file()
    if REPORT.exists():
        raise RuntimeError('Migration already completed; do not replay.')
    mapping = {
        '05_Submissions/': '99_Submissions/',
        '01_conclusiones.md': '02_conclusiones.md',
        '02_train_test_split.ipynb': '01_train_test_split.ipynb',
        '03_eda_segunda_iteracion.ipynb': '01_eda_segunda_iteracion.ipynb',
        '03_conclusiones.md': '02_conclusiones.md',
        '04_modelamiento_basico.ipynb': '01_modelamiento_basico.ipynb',
        '04_conclusiones.md': '02_conclusiones.md',
        '05_diagnostico_roc_SUB_001.ipynb': '01_diagnostico_roc_SUB_001.ipynb',
        '05_diagnostico_holdout_SUB_001.ipynb': '01_diagnostico_holdout_SUB_001.ipynb',
        '05_diagnostico_oof_antes_ampliacion.ipynb': '02_diagnostico_oof_antes_ampliacion.ipynb',
        'archivo/': '00_archivo/',
        'resultados/': '00_resultados/',
    }
    backups = {}
    changes = []

    def backup(path):
        key = rel(path)
        if key not in backups:
            target = ORIGINALS / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(path.read_bytes())
            backups[key] = {'snapshot': rel(target), 'sha256': sha(target)}
        return ROOT / backups[key]['snapshot']

    def replace_text(text):
        text = text.replace("['99_Submissions', '05_Submissions']", "['99_Submissions']")
        text = text.replace("/ 'resultados'", "/ '00_resultados'")
        for old, new in mapping.items():
            text = text.replace(old, new)
        text = text.replace('desde 01_EDA.', 'desde 01_EDA_primera_iteracion.')
        text = text.replace('carpeta 01_EDA.', 'carpeta 01_EDA_primera_iteracion.')
        text = text.replace('Se admite la organización actual 99_Submissions y la ruta histórica 05_Submissions.',
                            'La ubicación canónica de los artefactos es 99_Submissions.')
        return text

    manifest_path = SUB / 'submission_manifest.json'
    original_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    backup(manifest_path)
    protected = [SUB / name for name in ['final_model.joblib', 'holdout_model.joblib', 'SUB_001.csv', 'holdout_predictions.csv']]
    protected += list(RESULTS.glob('*.csv'))
    protected_hashes = {rel(p): sha(p) for p in protected}

    # Current notebook names are already adopted by the user. Update their references,
    # preserving every output, execution count and non-source cell field.
    directories = [p for p in ROOT.iterdir() if p.is_dir() and p.name not in ['.venv', '00_data', '99_Submissions']]
    notebook_paths = [p for directory in directories for p in directory.rglob('*.ipynb')]
    old_nb_sources = {}
    for path in notebook_paths:
        before = json.loads(path.read_text(encoding='utf-8'))
        after = deepcopy(before)
        for cell in after['cells']:
            cell['source'] = replace_text(''.join(cell['source'])).splitlines(keepends=True)
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
        if before != after:
            backup(path)
            old_nb_sources[rel(path)] = before
            path.write_text(json.dumps(after, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
            for a, b in zip(before['cells'], after['cells']):
                assert {k: v for k, v in a.items() if k != 'source'} == {k: v for k, v in b.items() if k != 'source'}
            assert before['metadata'] == after['metadata']
            changes.append({'path': rel(path), 'type': 'notebook_source_paths_only', 'outputs_preserved': True})

    for old, new in [('05_diagnostico_holdout_SUB_001.ipynb', '01_diagnostico_holdout_SUB_001.ipynb'),
                     ('05_diagnostico_oof_antes_ampliacion.ipynb', '02_diagnostico_oof_antes_ampliacion.ipynb')]:
        source, dest = DIAG / '00_archivo' / old, DIAG / '00_archivo' / new
        assert source.resolve().is_relative_to(ROOT.resolve()) and dest.resolve().is_relative_to(ROOT.resolve())
        assert source.is_file() and not dest.exists()
        backup(source)
        source.rename(dest)
        changes.append({'from': rel(source), 'to': rel(dest), 'type': 'archive_notebook_rename'})

    markdown_paths = [ROOT / 'README.md'] + [p for directory in directories for p in directory.rglob('*.md')]
    for path in markdown_paths:
        before = path.read_text(encoding='utf-8')
        after = replace_text(before)
        if path == ROOT / 'README.md':
            marker = '├── 99_Submissions/'
            phase_five = ('├── 05_Evaluacion_errores_SUB_001/\n'
                          '│   ├── 00_archivo/                    # Diagnósticos anteriores\n'
                          '│   ├── 00_resultados/                 # Predicciones OOF, métricas y procedencia\n'
                          '│   ├── 01_diagnostico_roc_SUB_001.ipynb\n'
                          '│   └── metricas_oof.py                # Funciones auxiliares importables\n')
            if '├── 05_Evaluacion_errores_SUB_001/' not in after:
                after = after.replace(marker, phase_five + marker)
            convention = '''## Convención de nombres y referencias

Las carpetas de fases conservan su secuencia (`01_` a `05_`). Dentro de cada fase, el notebook principal se identifica con `01_` y las conclusiones con `02_`. Las carpetas auxiliares usan `00_`, como `00_archivo` y `00_resultados`. Los módulos Python mantienen nombres importables y descriptivos, como `metricas_oof.py`.

Las submissions se organizan en `99_Submissions/SUB_XXX`; modelos, CSV y metadatos conservan sus nombres de función para mantener estables los identificadores de artefactos. Los registros originales de SUB_001 y las versiones anteriores a la reparación de referencias se conservan en `99_Submissions/SUB_001/00_historial/20261124_nomenclatura`. Los manifiestos actuales registran la migración y las huellas vigentes sin cambiar modelos, datos ni resultados.

El [diagnóstico OOF ampliado](05_Evaluacion_errores_SUB_001/01_diagnostico_roc_SUB_001.ipynb) utiliza probabilidades congeladas de `00_resultados` y requiere `metricas_oof.py` en su carpeta. Su ejecución actual calcula diagnósticos, sin volver a entrenar modelos.

'''
            if '## Convención de nombres y referencias' not in after:
                after = after.replace('## Datos y convención de nombres\n', convention + '## Datos y convención de nombres\n')
            after = after.replace('Solo se carga', 'Solo se carga')
        if after != before:
            backup(path)
            path.write_text(after, encoding='utf-8')
            changes.append({'path': rel(path), 'type': 'documentation_paths'})

    for path in SUB.glob('*.py'):
        before = path.read_text(encoding='utf-8')
        after = replace_text(before)
        if path.name == 'finalize_sub001.py':
            needle = '    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))\n'
            guard = needle + '    if manifest["status"] == "complete":\n        raise RuntimeError("SUB_001 is already complete; do not replay finalization.")\n'
            assert needle in after
            after = after.replace(needle, guard, 1)
        ast.parse(after)
        if after != before:
            backup(path)
            path.write_text(after, encoding='utf-8')
            changes.append({'path': rel(path), 'type': 'operational_paths_and_replay_guard'})

    baseline = ROOT / '04_Modelamiento_basico' / '01_modelamiento_basico.ipynb'
    for name in ['training_config.json', 'notebook_configuration_reference.json', 'reproducibility.json']:
        path = SUB / name
        original_value = json.loads(path.read_text(encoding='utf-8'))
        value = json.loads(replace_text(json.dumps(original_value, ensure_ascii=False)))
        backup(path)
        if name == 'notebook_configuration_reference.json':
            value['historical_notebook_sha256'] = original_value['sha256']
            value['historical_notebook_snapshot'] = backups[rel(baseline)]['snapshot']
            value['sha256'] = sha(baseline)
            assert sha(ROOT / value['historical_notebook_snapshot']) == value['historical_notebook_sha256']
        dump(path, value)
        changes.append({'path': rel(path), 'type': 'metadata_paths'})

    # OOF provenance keeps the original before-expansion digest, and gains an
    # explicit path to its exact byte-preserved snapshot.
    provenance_path = RESULTS / 'oof_procedencia.json'
    backup(provenance_path)
    provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
    archived_key = rel(DIAG / '00_archivo' / '05_diagnostico_oof_antes_ampliacion.ipynb')
    provenance['notebook_before_expansion_snapshot'] = backups[archived_key]['snapshot']
    assert sha(ROOT / provenance['notebook_before_expansion_snapshot']) == provenance['notebook_before_expansion_sha256']
    provenance['current_notebook_path'] = rel(DIAG / '01_diagnostico_roc_SUB_001.ipynb')
    dump(provenance_path, provenance)

    diag_manifest_path = RESULTS / 'diagnostico_manifest.json'
    backup(diag_manifest_path)
    dm = json.loads(diag_manifest_path.read_text(encoding='utf-8'))
    dm['notebook_sha256'] = sha(DIAG / '01_diagnostico_roc_SUB_001.ipynb')
    dm['notebook_path'] = rel(DIAG / '01_diagnostico_roc_SUB_001.ipynb')
    dm['module_path'] = rel(DIAG / 'metricas_oof.py')
    dm['results_directory'] = rel(RESULTS)
    dm['files_sha256'] = {name: sha(RESULTS / name) for name in dm['files_sha256']}
    dm['path_migration'] = {'date_lima': '2026-11-24', 'record': rel(REPORT),
                            'previous_manifest': backups[rel(diag_manifest_path)]['snapshot']}
    dump(diag_manifest_path, dm)
    changes.append({'path': rel(diag_manifest_path), 'type': 'current_paths_and_hashes_with_original_preserved'})

    migrated = json.loads(replace_text(json.dumps(original_manifest, ensure_ascii=False)))
    for key, info in migrated['sources'].items():
        if key == 'baseline_notebook':
            info['sha256'] = sha(ROOT / info['path'])
    for name, info in migrated['artifacts'].items():
        artifact = ROOT / name
        assert artifact.is_file(), name
        info.update(sha256=sha(artifact), bytes=artifact.stat().st_size)
    migrated['project_readme']['sha256'] = sha(ROOT / migrated['project_readme']['path'])
    migrated['path_migration'] = {'date_lima': '2026-11-24', 'record': rel(REPORT),
                                 'previous_manifest': backups[rel(manifest_path)]['snapshot'],
                                 'reason': 'User adopted per-phase file numbering, 00_ auxiliary folders and 99_Submissions.',
                                 'models_data_predictions_unchanged': True}
    migrated['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
    dump(manifest_path, migrated)

    assert protected_hashes == {name: sha(ROOT / name) for name in protected_hashes}
    assert migrated['metrics'] == original_manifest['metrics']
    assert migrated['kaggle'] == json.loads(replace_text(json.dumps(original_manifest['kaggle'])))
    report = {'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'path_mapping': mapping, 'changes': changes, 'originals': backups,
              'protected_files_sha256': protected_hashes,
              'model_training_performed': False, 'metric_evaluation_repeated': False,
              'kaggle_requests_performed': False}
    dump(REPORT, report)
    print(f'Migrated {len(changes)} references/files. Preserved {len(backups)} originals and {len(protected_hashes)} protected artifacts.')
    print(rel(REPORT))


if __name__ == '__main__':
    main()
