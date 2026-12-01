"""Relocatable package imports and source integrity verification."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
_active = None

def configure(group='A'):
    global _active
    if group not in 'ABCDEFG' or len(group) != 1: raise ValueError('Select an A-G condition')
    if _active is not None:
        if _active != group: raise RuntimeError('Use one condition per process')
        return
    _active = group
    selected = ROOT/'src' if group == 'A' else ROOT/'variants'/group
    sys.path[:0] = list(dict.fromkeys(map(str, [selected, ROOT/'src', ROOT, ROOT/'integrations'])))

def verify():
    manifest = json.loads((ROOT/'CHECKSUMS.json').read_text())
    for name, expected in manifest.items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file(): raise RuntimeError('Missing or unsafe source: '+name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected: raise RuntimeError('Changed source: '+name)
    return len(manifest)

def task_entry(task, layout):
    if layout < 0: raise ValueError('Layout must be nonnegative')
    catalog = json.loads((ROOT/'integrations/robodojo/tasks.json').read_text())
    if task not in catalog: raise ValueError('Unknown RoboDojo task: '+task)
    return dict(task=task, layout=layout, eval_seed=0, **catalog[task])

if __name__ == '__main__': print(json.dumps({'verified_files': verify()}))
