"""Train and evaluate the two polarity classifiers (TF-IDF + logistic regression, Keras DNN).

1. Stratified K-fold CV (same folds for both models) on a fixed stratified sample of train.
2. Final fit of each model on a (larger) stratified sample of train.
3. One evaluation on the official test split (or a fixed stratified sample of it).

Train rows whose exact title + text also appears in test are removed first (no leakage), and
exact duplicates inside train are dropped.

Usage: python scripts/train_classifiers.py [--cv-n 200000] [--final-n 400000] [--test-n 0]
Writes results/classifiers.json, models/tfidf_logreg.joblib and models/review_dnn/.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from amazon_reviews.classical import TfidfLogRegClassifier  # noqa: E402
from amazon_reviews.data import stratified_sample  # noqa: E402
from amazon_reviews.evaluate import cross_validate, report  # noqa: E402

DNN_FIT = {"epochs": 4, "batch_size": 256, "patience": 1}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_splits(processed: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load cached parquet splits; drop train rows leaked into test and train duplicates."""
    train = pd.read_parquet(processed / "train.parquet")
    test = pd.read_parquet(processed / "test.parquet")
    n0 = len(train)
    leaked = train["hash"].isin(set(test["hash"]))
    train = train[~leaked]
    n1 = len(train)
    train = train.drop_duplicates("hash")
    info = {"train_rows_raw": n0, "train_rows_removed_in_test": int(n0 - n1),
            "train_rows_removed_duplicates": int(n1 - len(train)),
            "train_rows_clean": int(len(train)), "test_rows": int(len(test))}
    return train.reset_index(drop=True), test.reset_index(drop=True), info


def make_dnn(**overrides):
    from amazon_reviews.dnn import ReviewDNN  # imported lazily: TensorFlow start-up is slow
    return ReviewDNN(**overrides)


def dnn_fit_predict(dnn_kwargs: dict):
    """Fit on 90% of the fold's train part, early-stop on the other 10%, predict the fold."""
    def fit_predict(tr, ytr, va):
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(tr))
        cut = int(0.9 * len(tr))
        a, b = idx[:cut], idx[cut:]
        tr = np.asarray(tr, dtype=object)
        dnn = make_dnn(**dnn_kwargs).fit(list(tr[a]), ytr[a], list(tr[b]), ytr[b], **DNN_FIT)
        return dnn.predict_proba(va)
    return fit_predict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--cv-n", type=int, default=200_000)
    parser.add_argument("--final-n", type=int, default=400_000,
                        help="train sample for the final fits (0 = all clean train rows)")
    parser.add_argument("--test-n", type=int, default=0, help="0 = full official test split")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--encoder", default="cnn", choices=["cnn", "bigru"])
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "results/classifiers.json")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    args = parser.parse_args(argv)

    train, test, info = load_splits(args.processed)
    log(f"data: {info}")
    cv_df = stratified_sample(train, args.cv_n, seed=42)
    final_df = train if args.final_n == 0 else stratified_sample(train, args.final_n, seed=7)
    test_df = test if args.test_n == 0 else stratified_sample(test, args.test_n, seed=42)
    tfidf_kwargs = {}
    dnn_kwargs = {"encoder": args.encoder}
    results = {
        "data": {**info, "cv_sample": int(len(cv_df)), "final_train_sample": int(len(final_df)),
                 "test_eval_rows": int(len(test_df)),
                 "cv_class_counts": {str(k): int(v) for k, v in
                                     cv_df["label"].value_counts().sort_index().items()},
                 "test_class_counts": {str(k): int(v) for k, v in
                                       test_df["label"].value_counts().sort_index().items()}},
        "machine": {"platform": platform.platform(), "python": platform.python_version()},
        "models": {},
    }
    texts, labels = cv_df["review"].tolist(), cv_df["label"].to_numpy()

    # ---- TF-IDF + logistic regression ----
    tf_res = {"params": TfidfLogRegClassifier(**tfidf_kwargs).params}
    if not args.skip_cv:
        log(f"TF-IDF + LogReg: {args.k}-fold CV on {len(cv_df):,} reviews")
        start = time.perf_counter()
        tf_res["cv"] = cross_validate(
            lambda tr, y, va: TfidfLogRegClassifier(**tfidf_kwargs).fit(tr, y).predict_proba(va),
            texts, labels, k=args.k, log=log)
        tf_res["cv_seconds"] = time.perf_counter() - start
    log(f"TF-IDF + LogReg: final fit on {len(final_df):,} reviews")
    start = time.perf_counter()
    clf = TfidfLogRegClassifier(**tfidf_kwargs).fit(final_df["review"].tolist(),
                                                     final_df["label"].to_numpy())
    tf_res["fit_seconds"] = time.perf_counter() - start
    tf_res["vocabulary_size"] = int(len(clf.vectorizer.vocabulary_))
    start = time.perf_counter()
    p = clf.predict_proba(test_df["review"].tolist())
    tf_res["predict_seconds"] = time.perf_counter() - start
    tf_res["test"] = report(test_df["label"].to_numpy(), p)
    tf_res["top_features"] = clf.top_features(15)
    clf.save(args.models / "tfidf_logreg.joblib")
    log(f"TF-IDF + LogReg test:\n{tf_res['test']['classification_report_text']}")
    results["models"]["tfidf_logreg"] = tf_res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # ---- Keras DNN ----
    dnn_res = {"config": make_dnn(**dnn_kwargs).config, "fit": DNN_FIT}
    if not args.skip_cv:
        log(f"ReviewDNN ({args.encoder}): {args.k}-fold CV on {len(cv_df):,} reviews")
        start = time.perf_counter()
        dnn_res["cv"] = cross_validate(dnn_fit_predict(dnn_kwargs), texts, labels, k=args.k,
                                       log=log)
        dnn_res["cv_seconds"] = time.perf_counter() - start
    log(f"ReviewDNN: final fit on {len(final_df):,} reviews (10% held out for early stopping)")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(final_df))
    cut = int(0.9 * len(final_df))
    tr, va = final_df.iloc[idx[:cut]], final_df.iloc[idx[cut:]]
    start = time.perf_counter()
    dnn = make_dnn(**dnn_kwargs).fit(tr["review"].tolist(), tr["label"].to_numpy(),
                                     va["review"].tolist(), va["label"].to_numpy(),
                                     verbose=2, **DNN_FIT)
    dnn_res["fit_seconds"] = time.perf_counter() - start
    dnn_res["history"] = dnn.history
    dnn_res["params"] = int(dnn.model.count_params())
    start = time.perf_counter()
    p = dnn.predict_proba(test_df["review"].tolist())
    dnn_res["predict_seconds"] = time.perf_counter() - start
    dnn_res["test"] = report(test_df["label"].to_numpy(), p)
    dnn.save(args.models / "review_dnn")
    log(f"ReviewDNN test:\n{dnn_res['test']['classification_report_text']}")
    results["models"]["review_dnn"] = dnn_res
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
