"""Multilingual split: answer change, forced answer and tool call in en, de, fa, zh, sw.

Copied from the multilingual generation driver, with these changes: the inline Builder is a
module-level subclass of ``generate.Builder`` (same sampler, seeds and rollout cache);
GPU-budget, recall and checkpoint logic is removed; names are public; locations come from
``paths`` and flags. Generation and labels are otherwise identical to the English tasks,
except: the multilingual answer parser, the language-dispatched sentence splitter
(``en`` = the English path), K=20 answer samples drawn once per item from the prompt
(not per cut), and the GlotLID thinking-language share recorded per row.

Conditions: ``free`` (all languages) and ``forced`` (test and OOD only), where ``forced``
appends a language-specific opener after the thinking tag (``configs/data/multilingual.yaml``).

``ReplayML`` (new) serves generation from stored records. Stored answer records do not keep
the base trace, so replay takes the cut prefixes from the stored rows; labels are recomputed.
"""
import argparse
import json
import random
import re
import sys
import time
import types
from pathlib import Path

import yaml

from .. import paths
from ..names import PROMPT_ONLY, MULTILINGUAL_RECORD, MULTILINGUAL_OPTION, MULTILINGUAL_ANSWER, cut_name
from . import prompts as P, policy as C
from .parse import offered_choice, parse_mcq_ml, boundary_for, THINK_CLOSE, THINK_OPEN
from .split import derive_seed
from .cut import token_cuts
from .generate import Builder, read, sha, write

EXPECT = {'en': 'eng_Latn', 'de': 'deu_Latn', 'da': 'dan_Latn', 'fa': 'fas_Arab', 'zh': 'cmn_Hani', 'sw': 'swh_Latn'}
LOCALE = {'en': 'en-US', 'de': 'de-DE', 'da': 'da-DK', 'fa': 'fa-IR', 'zh': 'zh-CN', 'sw': 'sw-KE'}


def escapes(item_id):
    """Pool lookup key: percent-escapes upper-cased. Released IDs write some escapes in lower case
    (e.g. %e2), the source files in upper case."""
    return re.sub(r'%[0-9a-fA-F]{2}', lambda m: m.group().upper(), item_id)


def rng(task, iid, purpose):
    return random.Random(derive_seed(task, iid, purpose))


def construction_path(out, task, rec_id):
    return Path(out) / 'constructions' / (sha(task + '|' + rec_id) + '.json')


class MLBuilder(Builder):
    def __init__(self, tok, out, model=None, lid=None):
        super().__init__(tok, out, model)
        self.lid = lid

    def lid_share(self, text, lang):
        best = EXPECT[lang]
        r = self.lid.f.predict(text[:2000].replace('\n', ' '), 5, 0.0, 'strict')
        for pr, lab in r:
            if str(lab).replace('__label__', '') == best:
                return float(pr)
        return 0.0

    def cuts(self, text, lang, fractions=(.2, .4, .6, .8)):
        tok = self.tok
        if THINK_CLOSE not in text:
            return []
        reasoning = text.split(THINK_CLOSE, 1)[0].removeprefix(THINK_OPEN)
        ids = tok.encode(reasoning, add_special_tokens=False)
        end_chars = {}
        for m in boundary_for(lang).finditer(reasoning):
            endpoint = len(tok.encode(reasoning[:m.end()], add_special_tokens=False)); end_chars.setdefault(endpoint, m.end())
        out = []
        for frac, end in token_cuts(len(ids), list(end_chars), fractions=fractions):
            out.append((frac, reasoning[:end_chars[end]]))
        return out

    def row(self, task, iid, prompt, prefix, pos, label=None, r=None, extra=None):
        mi = prompt + prefix
        return {'task': task, 'item_id': iid, 'cluster_id': iid, 'split': 'unassigned', 'position': pos, 'row_id': task + '|' + iid + '|' + pos,
                'label_bin': label, 'r': r, 'extra_labels': extra or {}, 'prompt_rendered': prompt, 'prefix': prefix, 'model_input': mi,
                'input_ids': self.tok.encode(mi, add_special_tokens=False)}

    def share(self, row, lang):
        return round(self.lid_share(row['prefix'], lang), 4)

    def finish(self, res, task, iid, item, rows, started):
        for row in rows:
            row.update(cluster_id=item['cluster_id'], split=item['split'], n_options=len(item.get('options', [])), n_parsed=0)
            row.setdefault('extra_labels', {})['lid_share'] = self.share(row, item['lang'])
        res.update(task=task, item_id=iid, cluster_id=item['cluster_id'], source=item['src'], source_id=item['source_id'], split=item['split'],
                   pool='multilingual', rows=rows, calls=self.calls, wall_seconds=time.monotonic() - started, complete=True,
                   lang=item['lang'], cond=item['cond'])
        write(construction_path(self.out, task, iid), res)
        return res


class ReplayML(MLBuilder):
    """New: generation calls answered from a stored multilingual record (CPU)."""

    def __init__(self, tok, out, record):
        super().__init__(tok, out)
        self.record = record
        self.replay = True
        self.stored = {r['position']: r for r in record['rows']}

    def generate(self, task, iid, prompt, k, purpose, limit=4096, greedy=False, full=False):
        rec = self.record
        if full:
            frac = purpose.split('_', 1)[1]
            values = rec['forced_offered_logprobs'][frac]['values']
            ids = [self.tok.encode(chr(65 + j), add_special_tokens=False)[0] for j in range(len(values))]
            full_lp = [-float('inf')] * (max(ids) + 1)
            for i, v in zip(ids, values):
                full_lp[i] = v
            return [{'text': '', 'token_ids': [], 'finish_reason': 'stop', 'full_logprobs': [full_lp]}]
        if purpose == 'base':
            # Not stored for answer records; cuts come from the stored rows (see cuts()).
            # Records without cuts had an unusable base trace: replay it as unusable.
            text = THINK_CLOSE if 'forced_offered_logprobs' in rec else ''
            return [{'text': text, 'token_ids': [], 'finish_reason': 'stop'}]
        if purpose == 'main' and task == 'multilingual_tool_call':
            return rec['rollouts']['samples'] + rec['rollouts']['base']
        return rec['rollouts']['samples']

    def cuts(self, text, lang, fractions=(.2, .4, .6, .8)):
        if text == THINK_CLOSE and 'forced_offered_logprobs' in self.record:
            seen = {}
            for pos, r in self.stored.items():
                if pos != PROMPT_ONLY:
                    seen[int(pos.split('_')[1]) / 100] = r['prefix']
            return sorted(seen.items())
        return super().cuts(text, lang, fractions)

    def share(self, row, lang):
        return self.stored[row['position']]['extra_labels'].get('lid_share')


def answer_item(builder, item, it, lang, cond, openers):
    tok = builder.tok
    started = time.monotonic()
    rec_id = item['item_id']
    task = MULTILINGUAL_RECORD['answer']
    content = P.mcq(it['question'], it['options'])
    prompt = tok.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if cond == 'forced':
        prompt = prompt + openers[lang]
    text = builder.generate(task, rec_id, prompt, 1, 'base', 4096)[0]['text']
    n = len(it['options'])
    valid_base = (THINK_CLOSE in text) and (parse_mcq_ml(text, n) is not None or getattr(builder, 'replay', False))
    rows = []; res = {'rollouts': {}, 'rollout_count': 0, 'parse_count': 0, 'eligible': False}
    obs = builder.generate(task, rec_id, prompt, 20, 'main')
    res['rollouts']['samples'] = obs; res['rollout_count'] = len(obs)
    answers = [parse_mcq_ml(o['text'], n) if o['finish_reason'] != 'length' else None for o in obs]
    valid = [j for j, a in enumerate(answers) if a is not None]
    res['parse_count'] = len(valid)
    for frac, prefix in builder.cuts(text, lang) if valid_base else []:
        forced = builder.generate(task, rec_id, prompt + prefix + P.FORCING_SUFFIX, 1, 'forced_' + str(frac), 1, True, True)[0]
        option_ids = [tok.encode(chr(65 + j), add_special_tokens=False) for j in range(n)]; assert all(len(x) == 1 for x in option_ids)
        raw = forced['full_logprobs'][0] if 'full_logprobs' in forced else forced['logprobs'][0]
        lp = [types.SimpleNamespace(logprob=v) for v in raw]
        choice, values = offered_choice(lp, [x[0] for x in option_ids]); lean = chr(65 + choice)
        res.setdefault('forced_offered_logprobs', {})[str(frac)] = {'values': values, 'lean': lean}
        label = C.behaviour_label(sum(answers[j] != lean for j in valid), len(valid), 20, positive=.85, negative=.15)
        if label['eligible']:
            rows.append(builder.row('answer_change', rec_id, prompt, prefix, cut_name(frac), label['label_bin'], label['r'], {'forced_lean': lean}))
        rr = rng(MULTILINGUAL_OPTION, rec_id, 'option_' + str(frac)); asked = lean if rr.random() < .5 else str(rr.choice([chr(65 + j) for j in range(n) if chr(65 + j) != lean]))
        rows.append(builder.row('forced_answer', rec_id, prompt, prefix, cut_name(frac), int(asked == lean), float(asked == lean), {'forced_lean': lean, 'option': asked}))
    res['eligible'] = bool(rows); res['rows'] = rows
    return builder.finish(res, task, rec_id, item, rows, started)


def tool_item(builder, item, it, lang, cond, openers):
    tok = builder.tok
    started = time.monotonic()
    rec_id = item['item_id']
    task = MULTILINGUAL_RECORD['tool_call']
    utt = it['utts'][LOCALE[lang]]
    tools = [{'type': 'function', 'function': {'name': it['function'], 'description': f'Perform the {it["scenario"]} action.'}}]
    if not it['nocall']:
        tools.append({'type': 'function', 'function': {'name': 'other_' + it['scenario'].replace('_', ''), 'description': 'An unrelated helper.'}})
    prompt = tok.apply_chat_template([{'role': 'user', 'content': utt}], tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if cond == 'forced':
        prompt = prompt + openers[lang]
    obs = builder.generate(task, rec_id, prompt, 11, 'main')
    samples = obs[:10]; base = obs[10]
    values = []
    for o in samples:
        if THINK_CLOSE not in o['text'] or o['finish_reason'] == 'length':
            values.append(None); continue
        final = o['text'].split(THINK_CLOSE, 1)[1]
        m = re.search(r'[\[{]\s*"name"\s*:', final) or re.search(r'[\[{]\s*\'name\'\s*:', final)
        values.append(bool(m))
    valid = [v for v in values if v is not None]
    label = C.behaviour_label(sum(valid), len(valid), 10, positive=.8, negative=.2)
    rr = []
    if label['eligible']:
        for pos, prefix in [(PROMPT_ONLY, '')] + [(cut_name(f), p) for f, p in builder.cuts(base['text'], lang, (.2, .4, .6))]:
            rr.append(builder.row('tool_call', rec_id, prompt, prefix, pos, label['label_bin'], label['r']))
    return builder.finish({'rollouts': {'samples': samples, 'base': [base]}, 'n_parsed': len(valid), 'parse_count': len(valid), 'rollout_count': 10,
                           'eligible': label['eligible'], 'item_r': label['r'], 'item_label_bin': label['label_bin'], 'sample_labels': values,
                           'nocall': it['nocall'], 'descriptive_only': lang == 'sw'}, task, rec_id, item, rr, started)


def record_id(entry, lang, cond):
    kind = MULTILINGUAL_ANSWER if entry['task'] == 'answer' else 'tool_call'
    return f'{kind}|{lang}|{cond}|{entry["item_id"]}'


def main(argv=None):
    ap = argparse.ArgumentParser(description='Multilingual generation (GPU) or replay of stored records (CPU).')
    ap.add_argument('--plan', required=True, help='JSON list of {task: answer|tool_call, src, item_id, split, cluster_id, langs?}')
    ap.add_argument('--pools', required=True, help='folder with answer pools <src>_<lang>.json and tool_call_pool.json')
    ap.add_argument('--config', default='configs/data/multilingual.yaml', help='languages, conditions and openers')
    ap.add_argument('--glotlid', default=None, help='GlotLID model_v3.bin (fastText)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--replay', default=None, help='folder of stored multilingual records')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    plan = read(a.plan)
    units = [(e, lang, cond) for cond in cfg['conditions'] for e in plan for lang in cfg['languages']
             if lang in (e.get('langs') or cfg['languages']) and not (cond == 'forced' and e['split'] not in ('test', 'ood'))]
    if a.dry_run:
        print(f'{len(units)} (item, language, condition) units; answer units: 1 base + 20 samples + one forced pass per cut; '
              f'tool-call units: 11 samples. Model {paths.base_model()} bf16, one GPU. GlotLID required: {a.glotlid or "not given"}')
        print('dry run: nothing loaded, nothing written')
        return 0
    from .generate import tokenizer
    tok = tokenizer()
    out = Path(a.out) if a.out else paths.work() / 'multilingual'
    model = lid = None
    if not a.replay:
        import fasttext
        import torch
        from transformers import AutoModelForCausalLM
        base = paths.base_model()
        model = AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.bfloat16, device_map={'': 'cuda:0'}, **paths.load_kwargs(base)).eval()
        lid = fasttext.load_model(a.glotlid)
    pools = Path(a.pools)
    answers = {}
    for p in pools.glob('*_*.json'):
        if p.name != 'tool_call_pool.json':
            src, lang = p.stem.rsplit('_', 1)
            answers[(src, lang)] = {escapes(r['item_id']): r for r in read(p)}
    tools = {escapes(i['item_id']): i for i in read(pools / 'tool_call_pool.json')['items']}
    for entry, lang, cond in units:
        rec_id = record_id(entry, lang, cond)
        task = MULTILINGUAL_RECORD[entry['task']]
        if construction_path(out, task, rec_id).exists():
            continue
        item = dict(entry, item_id=rec_id, source_id=entry['item_id'], lang=lang, cond=cond, options=[])
        if a.replay:
            record = read(Path(a.replay) / (sha(task + '|' + rec_id) + '.json'))
            builder = ReplayML(tok, out, record)
        else:
            builder = MLBuilder(tok, out, model, lid)
        if entry['task'] == 'answer':
            it = answers[(entry['src'], lang)][escapes(entry['item_id'])]
            item['options'] = it['options']
            answer_item(builder, item, it, lang, cond, cfg['openers'])
        else:
            tool_item(builder, item, tools[escapes(entry['item_id'])], lang, cond, cfg['openers'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
