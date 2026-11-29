import numpy as np
import pandas as pd
import pytest

from amazon_reviews.data import (clean_text, encode_labels, join_title_text, prepare,
                                 read_raw_csv, stratified_sample)
from amazon_reviews.profile import overlap, profile_split, text_hashes


def test_encode_labels_maps_1_2_to_0_1():
    assert encode_labels(pd.Series([1, 2, 2, 1])).tolist() == [0, 1, 1, 0]


def test_encode_labels_rejects_unknown():
    with pytest.raises(ValueError):
        encode_labels(pd.Series([1, 3]))


def test_clean_text():
    assert clean_text("Great &amp; <b>Cheap</b>!!  See http://x.com/a\nNow") == \
        "great & cheap !! see now"


def test_join_title_text():
    assert join_title_text("Great CD", "Loved it.") == "Great CD. Loved it."
    assert join_title_text("Wow!", "Loved it.") == "Wow! Loved it."
    assert join_title_text("", "Body") == "Body"
    assert join_title_text("Title", " ") == "Title"


def test_read_raw_and_prepare(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text('"2","Good","Works ""fine"", really"\n"1","","Broke, sadly"\n',
                    encoding="utf-8")
    df = read_raw_csv(path)
    assert df["title"].tolist() == ["Good", ""]
    out = prepare(df)
    assert out["label"].tolist() == [1, 0]
    assert out["review"].tolist() == ['good. works "fine", really', "broke, sadly"]


def test_stratified_sample_keeps_proportions():
    df = pd.DataFrame({"label": [0] * 300 + [1] * 700, "review": [str(i) for i in range(1000)]})
    s = stratified_sample(df, 101, seed=1)
    assert len(s) == 101 and s["review"].is_unique
    assert s["label"].value_counts().to_dict() == {1: 71, 0: 30}
    assert stratified_sample(df, 101, seed=1).equals(s)  # deterministic


def test_profile_and_overlap():
    tr = pd.DataFrame({"polarity": [1, 2, 2, 1], "title": ["a", "b", "b", "c"],
                       "text": ["x y", "z", "z", "w"]})
    te = pd.DataFrame({"polarity": [2, 1], "title": ["b", "q"], "text": ["z", "r s t"]})
    htr, hte = text_hashes(tr), text_hashes(te)
    p = profile_split(tr, htr)
    assert p["rows"] == 4 and p["class_counts"] == {"1": 2, "2": 2}
    assert p["exact_duplicates"] == 1
    assert p["duplicate_groups_with_conflicting_labels"] == 0
    assert p["text_words"]["max"] == 2
    assert overlap(htr, hte) == {"test_rows_in_train": 1, "test_share_in_train": 0.5}
    assert np.isclose(profile_split(te, hte)["text_words"]["mean"], 2.0)
