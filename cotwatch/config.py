"""Configuration files: YAML under configs/ (relative names) or any path."""
from pathlib import Path

CONFIGS = Path(__file__).resolve().parent.parent / 'configs'


def resolve(name):
    p = Path(name)
    return p if p.is_absolute() or p.exists() else CONFIGS / name


def load_yaml(name):
    import yaml
    with open(resolve(name), encoding='utf-8') as fh:
        return yaml.safe_load(fh)
