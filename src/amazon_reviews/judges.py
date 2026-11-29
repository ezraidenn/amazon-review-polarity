"""The two polarity judges (TF-IDF + logistic regression, Keras DNN) loaded from portable files."""
from pathlib import Path

import numpy as np

from .portable import PortableTfidfLogReg


def load_judges(models_dir: str | Path, with_dnn: bool = True):
    """Return (tfidf_proba, dnn_proba or None). Each maps a list of cleaned texts to
    P(positive). The DNN runs on CPU."""
    d = Path(models_dir)
    tfidf = PortableTfidfLogReg.load(d / "tfidf_portable")
    dnn_proba = None
    if with_dnn and (d / "review_dnn").exists():
        from .notebook_env import hide_gpus_from_tensorflow
        hide_gpus_from_tensorflow()
        from .dnn import ReviewDNN
        dnn = ReviewDNN.load(d / "review_dnn")
        dnn_proba = lambda texts: np.asarray(dnn.predict_proba(list(texts)))  # noqa: E731
    return tfidf.predict_proba, dnn_proba
