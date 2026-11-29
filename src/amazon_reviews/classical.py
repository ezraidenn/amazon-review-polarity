"""TF-IDF + logistic regression polarity classifier, implemented as a class."""
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class TfidfLogRegClassifier:
    """Word uni+bigram TF-IDF features fed to an L2-regularised logistic regression.

    Labels are 0 = negative, 1 = positive. `predict_proba` returns P(positive).
    """

    def __init__(self, max_features: int | None = 500_000, ngram_range: tuple[int, int] = (1, 2),
                 min_df: int = 3, max_df: float = 0.95, C: float = 4.0, max_iter: int = 1000,
                 seed: int = 42):
        self.params = {"max_features": max_features, "ngram_range": tuple(ngram_range),
                       "min_df": min_df, "max_df": max_df, "C": C, "max_iter": max_iter,
                       "seed": seed}
        self.vectorizer = TfidfVectorizer(
            ngram_range=tuple(ngram_range), min_df=min_df, max_df=max_df,
            max_features=max_features, sublinear_tf=True, dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b|[!?]")  # keep 1-char words and ! ? as tokens
        self.model = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter,
                                        random_state=seed)
        self.fitted = False

    def fit(self, texts: Iterable[str], labels: np.ndarray) -> "TfidfLogRegClassifier":
        """Fit the vocabulary, IDF weights and the logistic regression on the training texts."""
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, np.asarray(labels))
        self.fitted = True
        return self

    def _check(self) -> None:
        if not self.fitted:
            raise RuntimeError("TfidfLogRegClassifier is not fitted; call fit() first")

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        """P(positive) for each text, shape (n,)."""
        self._check()
        return self.model.predict_proba(self.vectorizer.transform(texts))[:, 1]

    def predict(self, texts: Iterable[str], threshold: float = 0.5) -> np.ndarray:
        """Hard 0/1 labels."""
        return (self.predict_proba(texts) >= threshold).astype(np.int8)

    def predict_with_confidence(self, texts: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Labels and the probability of the predicted label (the API's confidence score)."""
        p = self.predict_proba(texts)
        labels = (p >= 0.5).astype(np.int8)
        return labels, np.where(labels == 1, p, 1.0 - p)

    def top_features(self, k: int = 20) -> dict[str, list[tuple[str, float]]]:
        """The k most negative and most positive n-grams by coefficient."""
        self._check()
        names = self.vectorizer.get_feature_names_out()
        coef = self.model.coef_[0]
        order = np.argsort(coef)
        return {"negative": [(str(names[i]), float(coef[i])) for i in order[:k]],
                "positive": [(str(names[i]), float(coef[i])) for i in order[::-1][:k]]}

    def save(self, path: str | Path) -> None:
        """Persist the whole object with joblib (compressed)."""
        self._check()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> "TfidfLogRegClassifier":
        """Load an object saved with `save`."""
        obj = joblib.load(path)
        if not isinstance(obj, TfidfLogRegClassifier):
            raise TypeError(f"{path} does not hold a TfidfLogRegClassifier")
        return obj
