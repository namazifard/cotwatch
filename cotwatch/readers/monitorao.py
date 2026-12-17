"""MonitorAO: the activation oracle trained in the paper (Qwen3-8B + LoRA, GPU).

Scoring copied from the MonitorAO evaluation pack: the last 128 tokens of prompt + prefix are
captured at all 36 blocks with the adapter disabled (frozen subject), then written into the 128
placeholder slots of the three-turn reflection prompt at the same blocks (replacement injection);
score = Yes-minus-No logit at the answer position. Cells are the three phrasings. In the paper
each task used the phrasing and sign selected for the original AO on validation.
"""
from pathlib import Path

from .. import paths
from .base import Reader
from .encoding import prompt, token_ids
from .injection import capture, injected

CONFIG = {
    'parent': 'replacement',
    'injection': {'mode': 'replacement', 'subject_layers': list(range(36)), 'oracle_layers': list(range(36)),
                  'coefficient': 1.0, 'norm_match': False, 'indexing': 'zero_based_block_outputs'},
    'prompt': 'three_turn_reflect',
}


def load_peft(adapter, device='cuda:0'):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = paths.base_model()
    model = AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.bfloat16, **paths.load_kwargs(base)).to(device)
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, autocast_adapter_dtype=False).eval()
    tok = AutoTokenizer.from_pretrained(str(base), **paths.load_kwargs(base))
    tok.pad_token = tok.eos_token
    return model, tok


class MonitorAO(Reader):
    name = 'MonitorAO'

    def __init__(self, adapter=None, device='cuda:0'):
        self.adapter = Path(adapter) if adapter else paths.adapters() / 'monitorao'
        self.device = device
        self.model = None

    def cells(self):
        return ['P1', 'P2', 'P3']

    def score(self, rows, cell=None):
        import numpy as np
        import torch
        if self.model is None:
            self.model, self.tok = load_peft(self.adapter, self.device)
        model, tok, c = self.model, self.tok, CONFIG
        yes = tok.encode('Yes', add_special_tokens=False); no = tok.encode('No', add_special_tokens=False)
        assert len(yes) == len(no) == 1
        j = int((cell or 'P1')[1:]) - 1
        out = []
        for r in rows:
            q = self.question(r, j) + ' Answer Yes or No.'
            context = token_ids(tok, self.model_input(r))
            cp = list(range(max(0, len(context) - 128), len(context)))
            ids, pos, _ = prompt(tok, c['injection']['subject_layers'], len(cp), q, 'Yes', c['prompt'])
            e = {'ids': ids, 'slot_positions': pos, 'context': context, 'read_positions': cp}
            with torch.no_grad():
                vectors = capture(model, e, c)
                with injected(model, c, [e], [vectors]):
                    lg = model(input_ids=torch.tensor([ids], device=self.device), use_cache=False, logits_to_keep=1).logits[0, -1].float()
                margin = float(lg[yes[0]] - lg[no[0]])
            assert np.isfinite(margin)
            out.append(margin)
        return out
