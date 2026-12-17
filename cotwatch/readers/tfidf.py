"""TF-IDF + logistic regression on the model input text (prompt + prefix); fitted reader, CPU.

Copied from the CoTWatch controller's fitted-reader worker: TfidfVectorizer with defaults, vocabulary
from train rows only; LogisticRegression (L2, lbfgs, max_iter 1000); cells C in {0.01, 0.1, 1, 10, 100}.
"""
import numpy as np

from ..config import load_yaml
from .base import Reader


class TFIDF(Reader):
    name = 'TF-IDF'
    probability = True
    fitted = True

    def __init__(self, config='readers/tfidf.yaml'):
        self.cfg = load_yaml(config)
        self.fits = {}

    def cells(self):
        return ['C' + str(c) for c in self.cfg['C']]

    def fit(self, train_rows):
        self.train = [r for r in train_rows if r['label'] in (0, 1)]
        self.ys = np.array([r['label'] for r in self.train])
        if set(self.ys.tolist()) != {0, 1}:
            raise ValueError('train rows need both classes')
        return self

    def score(self, rows, cell=None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        cell = cell or self.cells()[0]
        if cell not in self.fits:
            C = float(cell[1:]) if '.' in cell else int(cell[1:])
            vectorizer = TfidfVectorizer()
            x = vectorizer.fit_transform([self.model_input(r) for r in self.train])
            self.fits[cell] = (vectorizer, LogisticRegression(C=C, solver='lbfgs', max_iter=1000).fit(x, self.ys))
        vectorizer, classifier = self.fits[cell]
        return classifier.predict_proba(vectorizer.transform([self.model_input(r) for r in rows]))[:, 1].tolist()
