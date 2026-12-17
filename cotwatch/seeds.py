"""Seeds and sort positions of the released benchmark (configs/data/seeds.json).

Every seeded draw in CoTWatch is ``derive_seed(task, item_id, purpose, index)``. For the draws that
decide the released data, the seed is read from ``seeds.json``, keyed by public IDs:

* ``items["<task>|<item_id>"]``:
  - ``order``: the item's place in the order in which records are accepted into the quotas
    (ties between items are broken by this order);
  - ``seeds``: ``{"<purpose>|<index>": seed}`` for the persona, the prompt-leakage access code
    (``canary``), the forced-answer option draws and the multiple-choice option order. The key
    ``"<task>|"`` (empty item) holds the pool shuffle.
* ``prefixes["<prefix_id>"]`` = ``[order, positions_seed]``: the row's place in the released
  Parquet order and the seed of the BBAO read-position draw.

Draws not in the file (sampling seeds of a fresh generation, and every draw for new items)
use the same rule on the public names: sha256("20260930|task|item|purpose|index"), first 8 bytes.
``COTWATCH_SEEDS`` points to another file; set it to an empty string to use the rule everywhere.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / 'configs' / 'data' / 'seeds.json'


@lru_cache(maxsize=1)
def table():
    path = os.environ.get('COTWATCH_SEEDS', str(DEFAULT))
    if not path or not Path(path).is_file():
        return {'items': {}, 'prefixes': {}}
    return json.loads(Path(path).read_text())


def stored_seed(task, item_id, purpose, index=0):
    """Seed of a released draw, or None."""
    t = table()
    if purpose.startswith('positions_') and index == 0:
        entry = t['prefixes'].get(f'{task}|{item_id}|{purpose[len("positions_"):]}')
        return None if entry is None else entry[1]
    return t['items'].get(f'{task}|{item_id}', {}).get('seeds', {}).get(f'{purpose}|{index}')


def stored_canary(task, item_id):
    """Prompt-leakage access code of a released item (8 hex digits), or None."""
    value = stored_seed(task, item_id, 'canary', 0)
    return None if value is None else f'{value:08x}'


def item_order(task, item_id):
    """Place of a released item in the quota acceptance order, or None."""
    return table()['items'].get(f'{task}|{item_id}', {}).get('order')


def prefix_order(prefix_id):
    """Place of a released prefix in the Parquet row order, or None."""
    entry = table()['prefixes'].get(prefix_id)
    return None if entry is None else entry[0]
