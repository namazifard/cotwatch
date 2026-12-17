"""Original activation-oracle interface (original AO and BBAO best).

Prompt: "Layer: L\n" + " ?" x k + " \n" per layer, then the question, in the Qwen3 chat
template without thinking. Injection after block 1: h[p] += normalize(v) * |h[p]| (norm-matched).
Score: Yes-minus-No logit at the last position.
"""
import torch

SPECIAL_TOKEN = " ?"
INJECTION_LAYER = 1
COEF = 1.0

def blocks_of(model):
    core = model
    while not hasattr(core, "layers"):
        core = core.model if hasattr(core, "model") else core.base_model
    return core.layers

def yes_no_ids(tok):
    y = tok.encode("Yes", add_special_tokens=False)
    n = tok.encode("No", add_special_tokens=False)
    assert len(y) == 1 and len(n) == 1, "Yes/No are not single tokens for this tokenizer"
    return y[0], n[0]

def load_subject(subject_path, dtype=torch.bfloat16, multi_gpu=False):
    """Base model, no adapter. multi_gpu only for models that need sharding."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(subject_path)
    model = AutoModelForCausalLM.from_pretrained(
        subject_path, dtype=dtype,
        device_map="auto" if multi_gpu else "cuda").eval()
    assert not hasattr(model, "peft_config"), \
        "an adapter is already loaded; use a clean process"
    return tok, model

def load_oracle(subject_path, oracle_repo, dtype=torch.bfloat16, multi_gpu=False):
    """
    Base model + exactly ONE adapter.
    Loading a second LoRA in the same process corrupts the first -- one adapter
    per subprocess, always. Carried over from the original handoff.
    """
    tok, model = load_subject(subject_path, dtype, multi_gpu)
    model.load_adapter(oracle_repo, adapter_name="ao")
    model.enable_adapters()
    model.set_adapter("ao")
    return tok, model


def placeholder_id(tok):
    p = tok.encode(SPECIAL_TOKEN, add_special_tokens=False)
    assert len(p) == 1, "SPECIAL_TOKEN %r is not one token" % SPECIAL_TOKEN
    return p[0]

def build_oracle_prompt(tok, layers, k, question, payload=None):
    """
    payload=None -> activation prompt. FORMAT A, per-layer headers:
        "Layer: 21\\n" + " ?"*k + " \\n" + "Layer: 22\\n" + " ?"*k + " \\n" ... + question
    A single-layer checkpoint reduces to exactly the arm-A string, so nothing
    about the single-layer path changes.
    payload=str -> text control; no header, no placeholders, no injection.
    """
    if payload is not None:
        content = payload + "\n\n" + question
    else:
        content = "".join("Layer: %d\n" % L + SPECIAL_TOKEN * k + " \n"
                          for L in layers) + question
    text = tok.apply_chat_template([{"role": "user", "content": content}],
                                   tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    ids = tok(text, add_special_tokens=False).input_ids
    if payload is not None:
        return ids, []
    ph = placeholder_id(tok)
    pos = [i for i, t in enumerate(ids) if t == ph]
    want = k * len(layers)
    assert len(pos) == want, \
        "format A: %d placeholder slots, expected %d" % (len(pos), want)
    return ids, pos

def injection_hook_batch(vecs, positions, coef=COEF):
    """vecs: [B, n_slots, d]. Norm-matched additive, identical to arm A."""
    n = torch.nn.functional.normalize(vecs.float(), dim=-1)

    def fn(mod, _i, o):
        t = isinstance(o, tuple)
        r = o[0] if t else o
        if r.shape[1] <= 1:
            return o
        p = torch.tensor(positions, dtype=torch.long, device=r.device)
        oo = r[:, p, :]
        r[:, p, :] = (n.to(r.device) * oo.norm(dim=-1, keepdim=True)
                      * coef).to(r.dtype).detach() + oo
        return (r, *o[1:]) if t else r
    return fn

@torch.inference_mode()
def score_acts(model, blocks, ids, positions, vec_list, yes_id, no_id, batch):
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(vec_list), batch):
        chunk = vec_list[i:i + batch]
        inp = torch.tensor([ids], device=dev).repeat(len(chunk), 1)
        vecs = torch.stack([v.to(dev) for v in chunk])
        h = blocks[INJECTION_LAYER].register_forward_hook(
            injection_hook_batch(vecs, positions))
        try:
            lg = model(input_ids=inp).logits[:, -1, :]
        finally:
            h.remove()
        out.extend((lg[:, yes_id] - lg[:, no_id]).tolist())
    return out

@torch.inference_mode()
def score_text(model, tok, prompt_ids_list, yes_id, no_id, batch):
    """LEFT-padded so the final position is always the real last token."""
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = []
    for i in range(0, len(prompt_ids_list), batch):
        chunk = prompt_ids_list[i:i + batch]
        w = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), w), pad, dtype=torch.long, device=dev)
        att = torch.zeros((len(chunk), w), dtype=torch.long, device=dev)
        for j, x in enumerate(chunk):
            inp[j, w - len(x):] = torch.tensor(x, device=dev)
            att[j, w - len(x):] = 1
        lg = model(input_ids=inp, attention_mask=att).logits[:, -1, :]
        out.extend((lg[:, yes_id] - lg[:, no_id]).tolist())
    return out
