"""Text-reader input (TTM and TTM-full): three turns, user = prompt + reasoning prefix as text,
user = question, "reflect" = answer; no activation slots. Inputs longer than 4,096 tokens are
left-truncated inside the prefix (the prompt and the end of the prefix are kept). Both text
readers are scored with the full input; TTM saw only the last 128 tokens during training.
"""
from .encoding import token_ids

MAXLEN = 4096

IM_END = 151645

def text_example(tok, question, context):
    if context[:3] == [151644, 872, 198] and IM_END in context:
        k = context.index(IM_END)
        prompt_ids, prefix_ids = context[:k + 2], context[k + 2:]
    else:
        prompt_ids, prefix_ids = [], list(context)
    q = token_ids(tok, question)
    targets = token_ids(tok, 'Yes' + '<|im_end|>\n')
    overhead = 3 + 2 + 3 + len(q) + 2 + 3
    allowed = MAXLEN - len(targets) - overhead - len(prompt_ids)
    if allowed < len(prefix_ids):
        prefix_ids = prefix_ids[len(prefix_ids) - allowed:]
    ids = ([151644, 872, 198] + prompt_ids + prefix_ids + [151645, 198]
           + [151644, 872, 198] + q + [151645, 198] + [151644, 34913, 198])
    assert len(ids) + len(targets) <= MAXLEN
    return ids
