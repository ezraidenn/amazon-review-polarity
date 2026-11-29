"""Pickle-free TF-IDF + logistic regression scorer.

The trained `TfidfLogRegClassifier` is exported as plain files (a JSON term list and a NumPy
`.npz` with IDF weights, coefficients and intercept). `PortableTfidfLogReg` reproduces
scikit-learn's TF-IDF transform (same token pattern, word 1-2-grams, sublinear TF, L2 norm) with
NumPy only, so the serving app needs neither scikit-learn nor pickle files from the network.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

VOCAB_FILE = "tfidf_terms.json"
WEIGHTS_FILE = "tfidf_logreg_weights.npz"
CONFIG_FILE = "tfidf_logreg_config.json"


def export_portable(clf, directory: str | Path) -> Path:
    """Write a fitted TfidfLogRegClassifier as portable files; returns the directory."""
    clf._check()
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    vec = clf.vectorizer
    terms = [""] * len(vec.vocabulary_)
    for term, idx in vec.vocabulary_.items():
        terms[idx] = term
    (d / VOCAB_FILE).write_text(json.dumps(terms, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(d / WEIGHTS_FILE, idf=vec.idf_.astype(np.float32),
                        coef=clf.model.coef_[0].astype(np.float32),
                        intercept=np.asarray(clf.model.intercept_, dtype=np.float64))
    config = {"token_pattern": vec.token_pattern, "ngram_range": list(vec.ngram_range),
              "lowercase": bool(vec.lowercase), "sublinear_tf": bool(vec.sublinear_tf),
              "norm": vec.norm, "labels": {"0": "negative", "1": "positive"},
              "params": clf.params}
    (d / CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8")
    return d


class PortableTfidfLogReg:
    """NumPy-only re-implementation of the fitted TF-IDF + logistic regression scorer."""

    def __init__(self, terms: list[str], idf: np.ndarray, coef: np.ndarray, intercept: float,
                 config: dict):
        if not (len(terms) == len(idf) == len(coef)):
            raise ValueError("terms, idf and coef must have the same length")
        if config.get("norm") != "l2" or not config.get("sublinear_tf"):
            raise ValueError("only sublinear TF with L2 normalisation is supported")
        self.index = {t: i for i, t in enumerate(terms)}
        self.idf = np.asarray(idf, dtype=np.float64)
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        self.token_re = re.compile(config["token_pattern"])
        self.lowercase = bool(config.get("lowercase", True))
        self.ngram_range = tuple(config["ngram_range"])

    @classmethod
    def load(cls, directory: str | Path) -> "PortableTfidfLogReg":
        d = Path(directory)
        terms = json.loads((d / VOCAB_FILE).read_text(encoding="utf-8"))
        with np.load(d / WEIGHTS_FILE, allow_pickle=False) as w:
            idf, coef, intercept = w["idf"], w["coef"], float(np.ravel(w["intercept"])[0])
        config = json.loads((d / CONFIG_FILE).read_text(encoding="utf-8"))
        return cls(terms, idf, coef, intercept, config)

    def _ngrams(self, text: str) -> list[str]:
        tokens = self.token_re.findall(text.lower() if self.lowercase else text)
        lo, hi = self.ngram_range
        out = []
        for n in range(lo, hi + 1):
            out.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
        return out

    def decision(self, text: str) -> float:
        """Logit of P(positive) for one text."""
        counts = Counter(g for g in self._ngrams(text) if g in self.index)
        if not counts:
            return self.intercept
        idx = np.fromiter((self.index[g] for g in counts), dtype=np.int64, count=len(counts))
        tf = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
        x = (1.0 + np.log(tf)) * self.idf[idx]
        norm = math.sqrt(float(np.dot(x, x)))
        return float(np.dot(x / norm, self.coef[idx])) + self.intercept

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        """P(positive) for each text, shape (n,)."""
        z = np.array([self.decision(t) for t in texts], dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_with_confidence(self, texts: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Labels (0/1) and the probability of the predicted label."""
        p = self.predict_proba(texts)
        labels = (p >= 0.5).astype(np.int8)
        return labels, np.where(labels == 1, p, 1.0 - p)
