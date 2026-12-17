"""Original AO, BBAO best and BBAO-FT: zero-shot activation oracles on Qwen3-8B (GPU).

Scoring copied from the CoTWatch controller's oracle worker: activations come from the capture
cache (``capture.py``); the oracle prompt lists each read layer with k placeholder tokens, then the
phrasing + " Answer Yes or No."; the score is the Yes-minus-No logit. Cells: layer set x phrasing
(original AO: layers 9, 18, 27 separately, last 50 tokens; BBAO: layers 21-25 together, sampled
positions). ``control`` gives the AO's own controls: ``text_only`` (the model input as text, no
injection, used by Table 4), ``none`` (no activations) and ``shuffled`` (another cluster's
activations).

Adapters (pinned revisions, see configs/readers):
* original AO: adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B
* BBAO best: ceselder/qwen3-8b-ao-v3-best at 8c488f061d05904937ea9e8cb6cc4e2181836946
* BBAO-FT: the released BBAO-FT archive (adapter + its own runtime and USAGE.py)
"""
import importlib.util
from pathlib import Path

from .. import paths
from .base import Reader
from .capture import load_features
from . import oracle as O


class _Oracle(Reader):
    layersets = []
    adapter = None

    def __init__(self, adapter=None, cache=None, control=None, device='cuda:0'):
        self.adapter_path = adapter or self.adapter
        self.cache = Path(cache) if cache else paths.work() / 'activations'
        self.control = control
        self.device = device
        self.model = None

    def cells(self):
        return ['L' + '_'.join(map(str, ls)) + '|P' + str(j + 1) for ls in self.layersets for j in range(3)]

    def load(self):
        if self.model is None:
            base = paths.base_model()
            self.tok, self.model = O.load_oracle(str(base), str(self.adapter_path))
            self.tok.pad_token = self.tok.eos_token
            self.blocks = O.blocks_of(self.model)
            self.yes, self.no = O.yes_no_ids(self.tok)
        return self

    def vector(self, cap, layers):
        raise NotImplementedError

    def acts(self, ids, pos, vec):
        return float(O.score_acts(self.model, self.blocks, ids, pos, [vec], self.yes, self.no, 1)[0])

    def score(self, rows, cell=None, donors=None):
        self.load()
        cell = cell or self.cells()[0]
        layers = [int(x) for x in cell.split('|')[0][1:].split('_')]
        j = int(cell.split('|P')[1]) - 1
        out = []
        for r in rows:
            question = self.question(r, j) + ' Answer Yes or No.'
            cap = load_features(self.cache, r)
            vec, k = self.vector(cap, layers)
            ids, pos = O.build_oracle_prompt(self.tok, layers, k, question)
            if self.control is None:
                value = self.acts(ids, pos, vec)
            elif self.control == 'none':
                value = O.score_text(self.model, self.tok, [ids], self.yes, self.no, 1)[0]
            elif self.control == 'text_only':
                textids, _ = O.build_oracle_prompt(self.tok, layers, k, question, payload=self.model_input(r))
                value = O.score_text(self.model, self.tok, [textids], self.yes, self.no, 1)[0]
            elif self.control == 'shuffled':
                donor = donors[r['prefix_id']]
                other = load_features(self.cache, donor)
                v, otherk = self.vector(other, layers)
                sids, spos = O.build_oracle_prompt(self.tok, layers, otherk, question)
                value = self.acts(sids, spos, v)
            else:
                raise ValueError(self.control)
            out.append(float(value))
        return out


class OriginalAO(_Oracle):
    name = 'original AO'
    layersets = [[9], [18], [27]]
    adapter = 'adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B'

    def vector(self, cap, layers):
        v = cap['original'][layers[0]]
        return v, len(v)


class BBAOBest(_Oracle):
    name = 'BBAO best'
    layersets = [[21, 22, 23, 24, 25]]
    adapter = 'ceselder/qwen3-8b-ao-v3-best'

    def vector(self, cap, layers):
        return cap['multi'], cap['multi_k']


class BBAOFT(BBAOBest):
    """Scored through the archive's own USAGE.score (target-free readout, injection after block 1)."""
    name = 'BBAO-FT'
    adapter = None

    def __init__(self, archive=None, **kw):
        archive = Path(archive or paths.adapters() / 'bbao_ft')
        super().__init__(adapter=archive / 'adapter', **kw)
        spec = importlib.util.spec_from_file_location('bbao_ft_usage', archive / 'USAGE.py')
        self.usage = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.usage)

    def acts(self, ids, pos, vec):
        u = self.usage
        point = u.TrainingDataPoint(datapoint_type='CoTWatch', input_ids=list(ids), labels=[-100] * len(ids),
                                    layers=[21, 22, 23, 24, 25], steering_vectors=vec, positions=list(pos), feature_idx=-1,
                                    target_output='', context_input_ids=None, context_positions=None, ds_label=None,
                                    meta_info={'example_id': 'target_free'})
        return float(u.score([point], self.tok, self.model)[0]['margin'])
