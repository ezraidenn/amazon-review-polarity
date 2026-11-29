import numpy as np
import pytest

from amazon_reviews.classical import TfidfLogRegClassifier
from amazon_reviews.dnn import ReviewDNN
from amazon_reviews.evaluate import binary_metrics, cross_validate, report

POS = ["great product, works perfectly", "love it, excellent quality", "amazing, highly recommend",
       "wonderful and great value", "excellent sound, love the design", "perfect fit, great buy"]
NEG = ["terrible, broke after a day", "awful quality, waste of money", "do not buy, horrible",
       "poor and disappointing", "broke quickly, terrible support", "worst purchase, awful"]


def toy(n_repeat: int = 10):
    texts = (POS + NEG) * n_repeat
    labels = np.array(([1] * len(POS) + [0] * len(NEG)) * n_repeat)
    return texts, labels


def test_tfidf_logreg_fits_and_predicts(tmp_path):
    texts, labels = toy()
    clf = TfidfLogRegClassifier(min_df=1, max_df=1.0, C=10.0).fit(texts, labels)
    assert clf.predict(["excellent, love it", "terrible waste"]).tolist() == [1, 0]
    p = clf.predict_proba(texts)
    assert p.shape == (len(texts),) and ((p >= 0) & (p <= 1)).all()
    labels_hat, conf = clf.predict_with_confidence(["excellent", "awful"])
    assert labels_hat.tolist() == [1, 0] and (conf >= 0.5).all()
    top = clf.top_features(3)
    assert len(top["positive"]) == 3 and top["positive"][0][1] > 0 > top["negative"][0][1]
    clf.save(tmp_path / "m.joblib")
    again = TfidfLogRegClassifier.load(tmp_path / "m.joblib")
    np.testing.assert_allclose(again.predict_proba(texts), p)


def test_tfidf_logreg_requires_fit():
    with pytest.raises(RuntimeError):
        TfidfLogRegClassifier().predict(["x"])


@pytest.mark.parametrize("encoder", ["cnn", "bigru"])
def test_review_dnn_builds_and_learns(tmp_path, encoder):
    texts, labels = toy(20)
    dnn = ReviewDNN(vocab_size=200, seq_len=12, emb_dim=8, filters=8, rnn_units=4,
                    dense_units=8, encoder=encoder, lr=1e-2)
    dnn.fit(texts, labels, val_texts=texts[:24], val_labels=labels[:24], epochs=8,
            batch_size=16, patience=3)
    assert dnn.model.name == f"review_dnn_{encoder}"
    assert dnn.model.output.shape == (None, 1)
    assert dnn.predict(["excellent, love it", "terrible waste of money"]).tolist() == [1, 0]
    assert {"loss", "val_loss", "accuracy"} <= set(dnn.history)
    end_to_end = dnn.export_model()
    p = np.asarray(end_to_end(np.array([["excellent, love it"]]))).reshape(-1)
    assert p.shape == (1,) and p[0] > 0.5
    dnn.save(tmp_path / "dnn")
    again = ReviewDNN.load(tmp_path / "dnn")
    np.testing.assert_allclose(again.predict_proba(texts[:5]), dnn.predict_proba(texts[:5]),
                               rtol=1e-5, atol=1e-6)


def test_review_dnn_rejects_unknown_encoder():
    with pytest.raises(ValueError):
        ReviewDNN(encoder="lstm-xyz")


def test_metrics_and_report():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.7, 0.9])
    m = binary_metrics(y, p)
    assert m["accuracy"] == 0.75 and m["recall"] == 1.0 and np.isclose(m["precision"], 2 / 3)
    r = report(y, p)
    assert r["confusion_matrix"] == [[1, 1], [0, 2]]
    assert {"negative", "positive", "macro avg"} <= set(r["classification_report"])
    assert "positive" in r["classification_report_text"]


def test_cross_validate_stratified_k5():
    texts, labels = toy(5)
    seen = []

    def fit_predict(tr, ytr, va):
        seen.append((len(tr), int(ytr.sum())))
        clf = TfidfLogRegClassifier(min_df=1, max_df=1.0, C=10.0).fit(tr, ytr)
        return clf.predict_proba(va)

    cv = cross_validate(fit_predict, texts, labels, k=5, log=lambda s: None)
    assert cv["k"] == 5 and len(cv["folds"]) == 5
    assert all(n == 48 and pos == 24 for n, pos in seen)  # stratified: balanced folds
    assert cv["summary"]["accuracy"]["mean"] > 0.9 and cv["summary"]["accuracy"]["sd"] >= 0
