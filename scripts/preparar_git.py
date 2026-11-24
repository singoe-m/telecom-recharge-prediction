"""Configura exclusivamente el filtro local de notebooks de este repositorio."""
from pathlib import Path
import subprocess


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    subprocess.run(['git', '-C', str(root), 'rev-parse', '--show-toplevel'],
                   check=True, stdout=subprocess.DEVNULL)
    for key, value in {
        'filter.notebook-source.clean': 'python scripts/notebook_para_git.py',
        'filter.notebook-source.required': 'true',
        'core.whitespace': 'blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol',
    }.items():
        subprocess.run(['git', '-C', str(root), 'config', '--local', key, value], check=True)
    print('Filtro local configurado; los notebooks de trabajo conservan sus salidas.')
