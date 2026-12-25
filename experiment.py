"""Frozen six-cell experiment; no GPU or ML imports."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent
TASKS = tuple(f'speed{speed}_{space}' for speed in (2, 5, 8) for space in ('original', 'narrow'))
SEED = 4
TRAIN_STEPS = 60_000_000


def run_dir(task):
    if task not in TASKS:
        raise ValueError(task)
    return ROOT / 'runs' / f'{task}-seed{SEED}'


def budget_reached(steps, budget):
    return int(steps) >= int(budget)


def remaining_epochs(steps, budget, step_history):
    if budget_reached(steps, budget):
        return 0
    per_epoch = sum(step_history[-10:]) / len(step_history[-10:]) if step_history else 50_000
    return math.ceil((budget - steps) / per_epoch)


def verify_source():
    manifest = json.loads((ROOT / 'source-manifest.json').read_text())
    mismatch = []
    for name, digest in manifest.items():
        p = ROOT / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            mismatch.append(name)
    if mismatch:
        raise RuntimeError('Frozen source/config mismatch: ' + ', '.join(mismatch))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)
