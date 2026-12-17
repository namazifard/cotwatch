"""Consistency-objective hooks (NEW stand-in: the original module is not recoverable).

None of the paper's runs used the consistency objective (coefficient 0 in every config), so
the trainers only need ``attach_counterparts`` to report that no pairs are attached.
"""


def attach_counterparts(rows, tok, c):
    if c.get('robustness', {}).get('consistency_coefficient', 0.):
        raise NotImplementedError('the consistency objective is not part of this release')
    return {'pairs': 0, 'note': 'consistency coefficient 0: no counterpart questions attached'}


def probability_penalty(*args, **kwargs):
    raise NotImplementedError('the consistency objective is not part of this release')
