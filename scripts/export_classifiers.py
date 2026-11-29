"""Export the trained classifiers to portable, pickle-free files and verify them.

- models/tfidf_portable/: term list (JSON) + IDF/coefficients (NPZ) + config, read by
  `PortableTfidfLogReg` (NumPy only).
- models/review_dnn/model.weights.h5: weights-only copy of the Keras DNN, rebuilt from code.

Both are checked against the original models on a sample of the official test split; the
maximum absolute difference in P(positive) is written to results/export_check.json.

Usage: python scripts/export_classifiers.py [--n 2000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from amazon_reviews.classical import TfidfLogRegClassifier  # noqa: E402
from amazon_reviews.portable import PortableTfidfLogReg, export_portable  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--n", type=int, default=2000)
    args = parser.parse_args(argv)

    test = pd.read_parquet(ROOT / "data/processed/test.parquet", columns=["review"])
    texts = test["review"].sample(args.n, random_state=7).tolist()

    clf = TfidfLogRegClassifier.load(args.models / "tfidf_logreg.joblib")
    out = export_portable(clf, args.models / "tfidf_portable")
    portable = PortableTfidfLogReg.load(out)
    tfidf_diff = float(np.max(np.abs(clf.predict_proba(texts) - portable.predict_proba(texts))))

    from amazon_reviews.dnn import ReviewDNN
    import keras
    d = args.models / "review_dnn"
    full = ReviewDNN(**json.loads((d / "config.json").read_text(encoding="utf-8")))
    full.vectorizer.set_vocabulary(json.loads((d / "vocab.json").read_text(encoding="utf-8")))
    full.model = keras.models.load_model(d / "model.keras")
    full.model.save_weights(d / "model.weights.h5")
    rebuilt = ReviewDNN.load(d)  # uses the weights file
    dnn_diff = float(np.max(np.abs(full.predict_proba(texts) - rebuilt.predict_proba(texts))))

    result = {"n_texts": args.n, "tfidf_portable_max_abs_diff": tfidf_diff,
              "dnn_weights_max_abs_diff": dnn_diff}
    (ROOT / "results/export_check.json").write_text(json.dumps(result, indent=2),
                                                    encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if tfidf_diff < 1e-5 and dnn_diff < 1e-5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
