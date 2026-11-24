"""Filtro clean de Git: omite salidas y metadatos locales sin tocar el notebook."""
import json
import sys


def limpiar(notebook):
    notebook['metadata'] = {
        key: value for key, value in notebook.get('metadata', {}).items()
        if key in {'kernelspec', 'language_info'}
    }
    for cell in notebook['cells']:
        cell['metadata'] = {}
        cell.pop('attachments', None)
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None
    return notebook


if __name__ == '__main__':
    notebook = json.loads(sys.stdin.buffer.read().decode('utf-8-sig'))
    payload = json.dumps(limpiar(notebook), ensure_ascii=False, indent=1) + '\n'
    sys.stdout.buffer.write(payload.encode('utf-8'))
