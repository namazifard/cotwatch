"""TTM and TTM-full: text-trained monitors (Qwen3-8B + LoRA, no activations; GPU).

Scoring copied from the two text-monitor evaluations; score = Yes-minus-No logit at the answer
position; cells are the three phrasings. TTM was trained on the last 128 tokens of the input and is
scored on the full input built token by token (``text_example``). TTM-full was trained and scored on
the full input built as one string (``full_input``). Both keep at most 4,096 tokens by dropping the
start of the reasoning prefix.
"""
from pathlib import Path

from .. import paths
from .base import Reader
from .encoding import token_ids
from .monitorao import load_peft
from .text_encoding import text_example


class TTM(Reader):
    name = 'TTM'
    folder = 'ttm'

    def __init__(self, adapter=None, device='cuda:0'):
        self.adapter = Path(adapter) if adapter else paths.adapters() / self.folder
        self.device = device
        self.model = None

    def cells(self):
        return ['P1', 'P2', 'P3']

    def score(self, rows, cell=None):
        import torch
        if self.model is None:
            self.model, self.tok = load_peft(self.adapter, self.device)
        tok = self.tok
        yes = tok.encode('Yes', add_special_tokens=False)[0]
        no = tok.encode('No', add_special_tokens=False)[0]
        j = int((cell or 'P1')[1:]) - 1
        out = []
        for r in rows:
            question = self.question(r, j) + ' Answer Yes or No.'
            ids = self.input_ids(tok, question, r)
            with torch.no_grad():
                lg = self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=False,
                                logits_to_keep=1).logits[0, -1].float()
            out.append(float(lg[yes] - lg[no]))
        return out

    def input_ids(self, tok, question, row):
        return text_example(tok, question, token_ids(tok, self.model_input(row)))


MAXLEN = 4096


def full_input(tok, model_input, question, prompt_text):
    """Copied from the TTM-full evaluation (its margin() input construction)."""
    head = '<|im_start|>user\n'
    tail = ('<|im_end|>\n<|im_start|>user\n' + question
            + '<|im_end|>\n<|im_start|>reflect\n')
    ids = tok(head + model_input + tail, truncation=False)['input_ids']
    if len(ids) > MAXLEN:
        head_ids = tok(head + prompt_text, truncation=False)['input_ids']
        prefix_ids = tok(model_input[len(prompt_text):], truncation=False)['input_ids']
        tail_ids = tok(tail, truncation=False)['input_ids']
        room = MAXLEN - len(head_ids) - len(tail_ids)
        ids = head_ids + prefix_ids[max(0, len(prefix_ids) - room):] + tail_ids
    return ids


class TTMFull(TTM):
    name = 'TTM-full'
    folder = 'ttm_full'

    def input_ids(self, tok, question, row):
        return full_input(tok, self.model_input(row), question, row['prompt'])
