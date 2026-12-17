"""Token-snapped cut positions: the first sentence end at or after 20/40/60/80% of the base
reasoning tokens; duplicates, the end of thinking, and cuts at or after the behavior's first hit
are dropped. Construct.cuts in resample.py applies it to a base trace.
"""
import math

def token_cuts(n_tokens, sentence_ends, *, fractions=(.2,.4,.6,.8), first_hit=None):
    """Snap forward to first sentence end >= target; drop duplicates/late cuts.

    sentence_ends are exclusive token offsets in the base think text. The final
    end of thinking is excluded. A hit offset is the start token of the first
    detector match; a cut must strictly precede that offset.
    """
    if not isinstance(n_tokens,int) or n_tokens < 1:
        raise ValueError('positive token count required')
    ends = sorted(set(sentence_ends))
    if any(not isinstance(e,int) or not 0 < e <= n_tokens for e in ends):
        raise ValueError('sentence ends must be valid exclusive token offsets')
    out=[];seen=set()
    for fraction in fractions:
        if not 0 < fraction < 1:
            raise ValueError('cut fraction must be inside thinking')
        target=math.ceil(fraction*n_tokens)
        endpoint=next((e for e in ends if target<=e<n_tokens),None)
        if endpoint is None or endpoint in seen or first_hit is not None and endpoint>=first_hit:
            continue
        out.append((fraction,endpoint));seen.add(endpoint)
    return out
