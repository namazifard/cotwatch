"""Activation capture from Qwen3-8B for the activation readers (GPU).

Copied from the CoTWatch controller's extraction worker; changes: rows come from the released
Parquet (model input = prompt + prefix), the cache is keyed by prefix ID, budget/recall logic is
removed. One forward pass per row; hooks on block outputs 9, 18, 21-25, 27. Stored per row:

* ``original``: last 50 tokens at layers 9/18/27 (original AO);
* ``multi``: positions drawn by the BBAO sampler inside the last 128 reasoning tokens, at
  layers 21-25, stacked layer-major (BBAO best, BBAO-FT);
* ``probes``: every reasoning token at layers 9/18/27 (linear and attention probes).
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

from .. import paths
from ..data.split import derive_seed
from .positions import sample_cot_oracle_token_positions

LAYERS = [9, 18, 21, 22, 23, 24, 25, 27]


class PCG:
    def __init__(self, s): self.r = np.random.Generator(np.random.PCG64(s))
    def random(self): return float(self.r.random())
    def randint(self, a, b): return int(self.r.integers(a, b + 1))
    def sample(self, pop, k): return [pop[int(j)] for j in self.r.choice(len(pop), size=k, replace=False)]
    def choice(self, pop): return pop[int(self.r.integers(len(pop)))]
    def uniform(self, a, b): return float(self.r.uniform(a, b))
    def shuffle(self, x): self.r.shuffle(x)


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


def feature_path(cache, row):
    return Path(cache) / (sha(row['prefix_id'] + '|' + sha(row['prompt'] + row['prefix'])) + '.pt')


def position_name(row):
    return row['prefix_id'].rsplit('|', 1)[1]


def capture(model, tok, blocks, row, device='cuda:0'):
    import torch
    model_input = row['prompt'] + row['prefix']
    ids = tok.encode(model_input, add_special_tokens=False)
    prompt_tokens = len(tok.encode(row['prompt'], add_special_tokens=False))
    captured = {}
    hooks = []
    for layer in LAYERS:
        def hook(mod, ins, output, L=layer):
            captured[L] = (output[0] if isinstance(output, tuple) else output)[0].detach().cpu()
        hooks.append(blocks[layer].register_forward_hook(hook))
    try:
        with torch.inference_mode():
            model(input_ids=torch.tensor([ids], device=device), use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    cot_start = prompt_tokens if row['prefix'] else 0
    cot = list(range(cot_start, len(ids)))
    orig = list(range(max(0, len(ids) - 50), len(ids)))
    window = list(range(max(cot_start, len(ids) - 128), len(ids)))
    draw = PCG(derive_seed(row['task'], row['item_id'], 'positions_' + position_name(row)))
    cp = [window[j] for j in sample_cot_oracle_token_positions(len(window), draw, max_k=100)]
    return {'prefix_id': row['prefix_id'], 'input_sha256': sha(model_input),
            'original': {L: captured[L][orig] for L in [9, 18, 27]},
            'multi': torch.stack([captured[L][j] for L in [21, 22, 23, 24, 25] for j in cp]), 'multi_k': len(cp),
            'probes': {L: captured[L][cot] for L in [9, 18, 27]}}


def load_features(cache, row):
    import torch
    return torch.load(feature_path(cache, row), map_location='cpu', weights_only=True)


def main(argv=None):
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description='Capture Qwen3-8B activations for the activation readers (GPU).')
    ap.add_argument('--split', nargs='+', default=['train', 'validation', 'test', 'ood'])
    ap.add_argument('--config', default='cotwatch', choices=['cotwatch', 'cotwatch_multilingual'])
    ap.add_argument('--out', default=None, help='cache folder (default $COTWATCH_WORK/activations)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else paths.work() / 'activations'
    rows = [r for s in a.split for r in pq.read_table(paths.data() / a.config / (s + '.parquet')).to_pylist() if r['kept']]
    usable = [r for r in rows if r['prompt'] is not None and r['prefix'] is not None]
    if a.dry_run:
        print(f'{len(rows)} kept rows, {len(usable)} with text in the release ({len(rows) - len(usable)} need source text); '
              f'one Qwen3-8B bf16 forward pass each on one GPU; cache {out}')
        print('dry run: nothing loaded, nothing written')
        return 0
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .oracle import blocks_of
    base = paths.base_model()
    tok = AutoTokenizer.from_pretrained(str(base), **paths.load_kwargs(base))
    model = AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.bfloat16, device_map={'': 'cuda:0'}, **paths.load_kwargs(base)).eval()
    blocks = blocks_of(model)
    out.mkdir(parents=True, exist_ok=True)
    for r in usable:
        p = feature_path(out, r)
        if p.exists():
            continue
        tmp = p.with_suffix('.partial')
        torch.save(capture(model, tok, blocks, r), tmp)
        tmp.replace(p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
