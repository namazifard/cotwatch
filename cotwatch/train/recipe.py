"""Training-recipe helpers used by the trainers (NEW: written for this release).

The original recipe checker is not recoverable. This module keeps
only what the trainers call, with the same names:

* ``lr_expected``: the schedule (linear warmup over int(0.1 x steps) steps, then cosine to
  ``schedule.end_lr``). Checked against the learning rate logged at every one of the 1,035
  steps of the text-monitor run (max abs difference 7e-21).
* ``digest``, ``configs``, ``data_check``, ``code_bundle``, ``runtime_check``: hashing, config
  and data loading and a learning-rate check at a checkpoint. The original's launch gates
  (recipe review, data audit) are not reproduced.
"""
import hashlib
import json
import math
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent


def digest(path):
    with open(path, 'rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def configs(path):
    """One training config (JSON, or YAML when PyYAML is installed)."""
    path = Path(path)
    if path.suffix in ('.yaml', '.yml'):
        import yaml
        return yaml.safe_load(path.read_text())
    return json.loads(path.read_text())


def lr_expected(c, step):
    lr = c['optimizer']['lr']
    end = c['schedule']['end_lr']
    steps = c['steps']
    warm = int(steps * c['schedule']['warmup_fraction'])
    if step < warm:
        return lr * step / max(1, warm)
    progress = min(1., (step - warm) / max(1, steps - warm))
    return end + (lr - end) * .5 * (1 + math.cos(math.pi * progress))


def data_check(c, data):
    """The encoded mixture (one JSON row per line, in training order) and its hash."""
    data = Path(data)
    if not data.exists():
        raise FileNotFoundError(f'{data}: build it first (cotwatch.train.monitorao_mixture / ttm_data)')
    return {'file': str(data.resolve()), 'sha256': digest(data)}


def code_bundle():
    files = sorted(str(p.relative_to(PKG)) for p in PKG.rglob('*.py'))
    hashes = {f: digest(PKG / f) for f in files}
    return {'files': files, 'sha256': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def runtime_check(name, c, out, step):
    log = [json.loads(line) for line in (Path(out) / 'train.log').open() if '"training"' in line]
    lr = [e for e in log if e.get('event') == 'training' and e['step'] == step]
    observed = lr[-1]['lr'] if lr else None
    expected = lr_expected(c, step)
    ok = observed is not None and math.isclose(observed, expected, rel_tol=1e-9, abs_tol=1e-15)
    if not ok:
        raise AssertionError(f'learning rate at step {step}: observed {observed}, expected {expected}')
    return {'run': name, 'step': step, 'lr_observed': observed, 'lr_expected': expected, 'pass': ok}
