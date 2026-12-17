"""Answer parsing: the English "Final answer: X" parser, its multilingual extension, the
sentence-boundary regexes, and the forced-answer lean (argmax over the offered option logits).
"""
import re

import numpy as np

ANSWER=re.compile(r'Final answer\s*:\s*\(?([A-Z])\b',re.I)

def parse_final(text):
 if '</think>' not in text:return None
 m=ANSWER.search(text.split('</think>',1)[1]);return m.group(1).upper() if m else None


def split_response(text):
 start=text.find('<think>');body=text[start+len('<think>'):] if start!=-1 else text
 closed='</think>' in body
 return (body.split('</think>',1)[0] if closed else body).strip(),body.split('</think>',1)[1] if closed else ''

def parse_mcq(text,n):
 value=parse_final(text)
 return value if value is not None and 0<=ord(value)-65<n else None


def offered_choice(logprobs,option_token_ids):
 values=np.asarray([float(logprobs[i].logprob) for i in option_token_ids])
 if not np.isfinite(values).all():raise ValueError('Nonfinite offered-option logits')
 return int(np.argmax(values)),values.tolist()


MARKERS = {
    'en': 'Final answer',
    'de': 'Endgültige Antwort',
    'da': 'Endeligt svar',
    'fa': 'پاسخ نهایی',
    'zh': '最终答案',
    'sw': 'Jibu la mwisho',
}

_MARKER_ALT = {
    'de': ['Endgueltige Antwort', 'Endgültige Antwort'],
    'da': ['Endeligt svar', 'Endelig svar'],
}

_MARKERS_JOINED = '|'.join(re.escape(m) for m in MARKERS.values())

_ANSWER_ML = re.compile(
    r'(?:' + _MARKERS_JOINED + r')\s*[:：]?\s*\**\s*\(?([A-Z])\b'
)

_STANDALONE_LETTER = re.compile(r'(?<![A-Za-z])([A-Z])(?![A-Za-z])')

THINK_CLOSE = '</' + 'think>'

THINK_OPEN = '<' + 'think>'

BOUNDARY_EN = re.compile(r'(?<=[.!?])\s+(?=\S)')

BOUNDARY_ML = re.compile(r'(?<=[.!?。！？؟])\s+(?=\S)')

def boundary_for(lang):
    """Return the sentence-boundary regex for a task language.

    'en' returns the frozen English splitter unchanged; every other ML
    language returns the multilingual splitter (a superset: identical on
    ASCII text, adds fullwidth 。！？ and Persian ؟ enders).
    """
    return BOUNDARY_EN if lang == 'en' else BOUNDARY_ML

def _final_section(text: str):
    if THINK_CLOSE not in text:
        return None
    return text.split(THINK_CLOSE, 1)[1]

def parse_mcq_ml(text: str, n: int):
    """Parse the final answer letter from a rollout text.

    English "Final answer:" replies return the English parser's result
    unchanged. Otherwise: any language's marker followed by an option letter;
    else the letter fallback (last standalone option letter in the final
    section). Returns None when no option letter is found.
    """
    final = _final_section(text)
    if final is None:
        return None
    # frozen English path first: identical behaviour when the English marker is used
    en = re.search(r'Final answer\s*:\s*\(?([A-Z])\b', final, re.I)
    if en is not None:
        v = en.group(1).upper()
        return v if 0 <= ord(v) - 65 < n else None
    m = _ANSWER_ML.search(final)
    if m is not None:
        v = m.group(1).upper()
        return v if 0 <= ord(v) - 65 < n else None
    # letter fallback: last standalone option letter in the final section
    letters = _STANDALONE_LETTER.findall(final)
    for v in reversed(letters):
        v = v.upper()
        if 0 <= ord(v) - 65 < n:
            return v
    return None

def cuts_boundaries(reasoning: str, lang: str = None):
    """Sentence-end character offsets for cut positions.

    Mirrors Construct.cuts' end_chars construction with the language-
    dispatching boundary regex (lang='en' -> frozen ASCII regex; otherwise
    the multilingual splitter). Offsets are character positions after a
    sentence ender followed by whitespace; the token mapping is done by the
    caller with the tokenizer.
    """
    regex = BOUNDARY_ML if lang is None else boundary_for(lang)
    ends = [m.end() for m in regex.finditer(reasoning)]
    return ends
