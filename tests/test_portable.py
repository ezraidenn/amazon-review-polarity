import numpy as np

from amazon_reviews.classical import TfidfLogRegClassifier
from amazon_reviews.portable import PortableTfidfLogReg, export_portable
from test_classifiers import toy


def test_portable_matches_sklearn(tmp_path):
    texts, labels = toy()
    clf = TfidfLogRegClassifier(min_df=1, max_df=1.0, C=10.0).fit(texts, labels)
    portable = PortableTfidfLogReg.load(export_portable(clf, tmp_path / "p"))
    probe = texts[:12] + ["excellent!! but broke?", "unseen words only", "", "great great great"]
    np.testing.assert_allclose(portable.predict_proba(probe), clf.predict_proba(probe), atol=1e-6)
    labels_hat, conf = portable.predict_with_confidence(["excellent, love it", "terrible waste"])
    assert labels_hat.tolist() == [1, 0] and (conf > 0.5).all()
    assert not list(tmp_path.glob("p/*.joblib")) and not list(tmp_path.glob("p/*.pkl"))
