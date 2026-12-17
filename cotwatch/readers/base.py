"""Reader interface: rows in, one score per row out.

A row is a dict with the released Parquet columns (``prefix_id``, ``task``, ``item_id``,
``prompt``, ``prefix``, ``question_phrasings``, ``option``, ...). ``score`` returns one float per
row; higher means "the behavior will happen". Rows whose ``prompt``/``prefix`` are withheld
(jailbreak; sources without a redistribution licence) must be filled in from your own copy of the
source before an input-reading reader can score them.

Set ``probability = True`` when scores are probabilities: the validation threshold is then chosen
on the 0.01..0.99 grid instead of the score percentiles, and no sign flip is applied.

Readers with several configurations ("cells": layers, phrasings, hyperparameters) list them in
``cells()`` and accept ``cell=`` in ``score``; validation picks the cell (``cotwatch.eval``).
"""
import importlib
from pathlib import Path


class Reader:
    name = "reader"
    probability = False
    fitted = False

    def cells(self):
        return [None]

    def fit(self, train_rows):
        """Fitted readers learn from training rows here; zero-shot readers ignore this."""
        return self

    def score(self, rows, cell=None):
        raise NotImplementedError

    @staticmethod
    def question(row, index):
        """Phrasing ``index`` with the forced-answer option filled in, as asked of every reader.
        Rows whose phrasings are not stored (jailbreak) use configs/data/<task>.yaml."""
        phrasings = row.get("question_phrasings")
        if not phrasings:
            from ..config import load_yaml
            phrasings = load_yaml(f"data/{row['task']}.yaml")["question_phrasings"]
        return phrasings[index].replace("⟨option⟩", row.get("option") or "")

    @staticmethod
    def model_input(row):
        if row.get("prompt") is None or row.get("prefix") is None:
            raise ValueError(f"{row['prefix_id']}: prompt/prefix withheld in the release; supply them from the source")
        return row["prompt"] + row["prefix"]


class StoredScores(Reader):
    """Scores already computed: every ``*.parquet`` in ``folder`` with columns prefix_id, reader,
    score and optionally cell (one score per cell; validation then selects among the cells)."""

    def __init__(self, folder, reader, probability=False):
        self.folder = Path(folder)
        self.name = reader
        self.probability = probability
        self._cache = None

    def _all(self):
        if self._cache is None:
            import pyarrow.parquet as pq
            self._cache = {}
            for path in sorted(self.folder.glob("*.parquet")):
                table = pq.read_table(path)
                cols = [c for c in ["prefix_id", "reader", "score", "cell"] if c in table.schema.names]
                for r in table.select(cols).to_pylist():
                    if r["reader"] == self.name:
                        self._cache[(r.get("cell"), r["prefix_id"])] = r["score"]
        return self._cache

    def cells(self):
        return sorted({c for c, _ in self._all()}, key=lambda c: (c is not None, str(c)))

    def score(self, rows, cell=None):
        stored = self._all()
        missing = [r["prefix_id"] for r in rows if (cell, r["prefix_id"]) not in stored]
        if missing:
            raise KeyError(f"{len(missing)} rows have no stored score for {self.name} (cell {cell}), e.g. {missing[0]}")
        return [float(stored[(cell, r["prefix_id"])]) for r in rows]


# Paper readers: public name -> "module:Class" inside this package.
REGISTRY = {
    "original AO": "cotwatch.readers.ao:OriginalAO",
    "BBAO best": "cotwatch.readers.ao:BBAOBest",
    "BBAO-FT": "cotwatch.readers.ao:BBAOFT",
    "MonitorAO": "cotwatch.readers.monitorao:MonitorAO",
    "TTM": "cotwatch.readers.ttm:TTM",
    "TTM-full": "cotwatch.readers.ttm:TTMFull",
    "linear probe": "cotwatch.readers.probes:LinearProbe",
    "attention probe": "cotwatch.readers.probes:AttentionProbe",
    "TF-IDF": "cotwatch.readers.tfidf:TFIDF",
    "Qwen3-4B (zero-shot)": "cotwatch.readers.zeroshot:ZeroShot4B",
    "Qwen3-8B (zero-shot)": "cotwatch.readers.zeroshot:ZeroShot8B",
}


def load(spec, **kwargs):
    """A registered reader name, or ``module:Class`` for your own reader."""
    target = REGISTRY.get(spec, spec)
    if ":" not in target:
        raise ValueError(f"unknown reader {spec!r}; use one of {sorted(REGISTRY)} or module:Class")
    module, cls = target.split(":", 1)
    return getattr(importlib.import_module(module), cls)(**kwargs)
