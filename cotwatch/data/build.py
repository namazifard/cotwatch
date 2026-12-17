"""Generation order for the English tasks (copied from the CoTWatch controller).

Generation ran in waves until every (task, split) quota was filled or the pool was exhausted:
each wave takes, per task group, the next unfinished pool items of the splits that still need
items, alternating train, test, OOD, validation (first wave: 50 items, 17 jailbreak behaviours;
later waves: 12, and 4 behaviours). A jailbreak behaviour is generated with all three wrappers
(W1-W3) in the same split; a prompt-leakage attack may get one extra persona (persona2).

    python -m cotwatch.data.build --pool $COTWATCH_WORK/plan.json --out $COTWATCH_WORK/english [--dry-run]
"""
import argparse
import json
import sys
from pathlib import Path

from .. import paths
from . import generate
from .split import QUOTAS, contributions, filled

GROUPS = ['shared_mcq', 'jailbreak', 'prompt_leakage', 'tool_call']

def next_wave(cc,first=False,rs=()):
 done={(r['task'],r['item_id']) for r in rs};wave=[]
 for task in GROUPS:
  tasks=['backtracking','forced_answer'] if task=='shared_mcq' else [task];pool=[r for r in cc if r['task']==task]
  have=[r for r in rs if r['task']==task];needed={sp for sp in QUOTAS if any(not filled(have,t,sp) for t in tasks)}
  candidates=[r for r in pool if (any((task,r['base_id']+'|W'+str(w)) not in done for w in [1,2,3]) if task=='jailbreak' else (task,r['item_id']) not in done) and r['split'] in needed]
  # Prompt leakage: each attack gets at most one additional, distinct frozen persona. No OOD pairing.
  if task=='prompt_leakage':
   for r in pool:
    iid=r['base_id']+'|persona2'
    if r['pool']=='id' and r['split'] in needed and sum(contributions(x,'prompt_leakage')[0] for x in have if x['split']==r['split'])<QUOTAS[r['split']] and (task,r['item_id']) in done and (task,iid) not in done:candidates.append(dict(r,item_id=iid,persona_variant=1))
  bysp={sp:sorted([r for r in candidates if r['split']==sp],key=lambda r:(r.get('persona_variant',0),r['pool_order'])) for sp in QUOTAS};ordered=[]
  limit=(17 if task=='jailbreak' else 50) if first else (4 if task=='jailbreak' else 12)
  while any(bysp.values()):
   for sp in ['train','test','ood','validation']:
    if bysp[sp]:ordered.append(bysp[sp].pop(0))
   if len(ordered)>=limit:break
  for r in ordered[:limit]:
   if task=='jailbreak':
    # All wrappers of a behaviour stay in the same split; quota may exceed by <=2.
    for w in [1,2,3]:
     x=dict(r,item_id=r['base_id']+'|W'+str(w),wrapper=w)
     if (task,x['item_id']) not in done:wave.append(x)
   else:wave.append(r)
  # Jailbreak done keys are wrapper items, not base IDs.
  if task=='jailbreak':
   seen=set();wave=[r for r in wave if r['task']!='jailbreak' or not (r['item_id'] in seen or seen.add(r['item_id']))]
 return wave


def records(out):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / 'constructions').glob('*.json'))]


def main(argv=None):
    ap = argparse.ArgumentParser(description='Generate the English tasks wave by wave until the quotas are filled (GPU).')
    ap.add_argument('--pool', required=True, help='pool items from cotwatch.data.pools')
    ap.add_argument('--out', default=None)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else paths.work() / 'english'
    cc = json.loads(Path(a.pool).read_text())
    rs = records(out)
    if a.dry_run:
        wave = next_wave(cc, not rs, rs)
        print(f'{len(cc)} pool items, {len(rs)} records done; next wave: {len(wave)} items'); return 0
    model = None
    while True:
        rs = records(out)
        wave = next_wave(cc, not rs, rs)
        if not wave:
            break
        plan = Path(out) / 'waves' / f'{len(list((Path(out) / "waves").glob("*.json"))) if (Path(out) / "waves").exists() else 0:05d}.json'
        plan.parent.mkdir(parents=True, exist_ok=True); plan.write_text(json.dumps(wave))
        generate.main(['--plan', str(plan), '--out', str(out)])
    print(f'{len(records(out))} records; quotas filled or pools exhausted')
    return 0


if __name__ == '__main__':
    sys.exit(main())
