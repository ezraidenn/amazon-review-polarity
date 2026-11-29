import numpy as np
import pandas as pd

from amazon_reviews.pairs import (FilterConfig, assign_split, build_messages, filter_pairs,
                                  is_meta, jaccard, length_ratio, normalize_output, sample_sources,
                                  source_pool, to_examples, with_prefix)


def raw_split():
    return pd.DataFrame({
        "polarity": [1, 2, 1, 2, 2],
        "title": ["Broke fast", "Love it", "Meh", "Great", "Long"],
        "text": ["the handle broke after one week and the seller ignored me completely sadly",
                 "works perfectly, the sound is clear and the battery lasts all day long",
                 "too short", "excellent value for the price, my two kids use it every single day after school",
                 "word " * 120]})


def test_source_pool_and_sampling():
    pool = source_pool(raw_split())
    assert set(pool.columns) == {"label", "source_raw", "source"}
    assert pool["source"].str.len().max() <= 300 and len(pool) == 3
    assert pool["source_raw"].iloc[0].startswith("Broke fast.")
    sample = sample_sources(pool, 2, seed=1)
    assert sorted(sample["label"].tolist()) == [0, 1] and sample["id"].is_unique


def test_text_helpers():
    assert normalize_output('  "“Great product.”"  ') == "Great product."
    assert is_meta("Here is the rewritten review: bad") and is_meta("Sure! terrible")
    assert is_meta("awful.\n\nNote: I changed the tone")
    assert not is_meta("okay product, but it broke")
    assert length_ratio("abcd", "ab") == 0.5
    assert jaccard("great sound", "awful sound") == 1 / 3
    msgs = build_messages("nice")
    assert msgs[-1]["role"] == "user" and msgs[-1]["content"].endswith("Review: nice")
    assert with_prefix("x", 1) == "to_positive: x" and with_prefix("x", 0) == "to_negative: x"


def fake_proba(texts):
    return np.array([0.95 if "great" in t else 0.05 for t in texts])


def test_filter_pairs_counts_each_stage():
    src = "the blender is great, it crushes ice fast and cleans easily"
    df = pd.DataFrame({
        "id": list("abcdefg"),
        "label": [1, 1, 1, 1, 0, 0, 0],
        "source": [src, src, src, src,
                   "the blender is awful, it barely crushes ice and is hard to clean",
                   "the blender is awful, it barely crushes ice and is hard to clean",
                   "the blender is awful, it barely crushes ice and is hard to clean"],
        "output": ["The blender is awful, it barely crushes ice and is hard to clean",  # keep
                   "Here is the rewritten review: awful",  # meta
                   "bad",  # length
                   "the blender is great, it crushes ice fast and cleans easily",  # flip fails
                   "The blender is great, it crushes ice fast and cleans easily",  # keep
                   "\"The blender is great, it crushes ice fast and cleans easily\"",  # duplicate
                   "Ce mixeur est génial, il écrase la glace très vite et se nettoie bien"]})
    kept, stats = filter_pairs(df, fake_proba, fake_proba, FilterConfig())
    assert stats["generated"] == 7 and stats["after_format"] == 5
    assert stats["after_length"] == 4 and stats["kept"] == 2
    assert kept["target_label"].tolist() == [0, 1]
    assert (kept["tfidf_p_target"] >= 0.8).all() and "dnn_p_target" in kept


def test_split_and_examples():
    ids = pd.Series([f"id{i}" for i in range(2000)])
    split = assign_split(ids)
    assert split.equals(assign_split(ids))
    share = split.value_counts(normalize=True)
    assert 0.87 < share["train"] < 0.93 and 0.03 < share["test"] < 0.07
    pairs = pd.DataFrame({"id": ["a"], "label": [0], "target_label": [1], "source": ["bad"],
                          "target": ["good"]})
    ex = to_examples(pairs)
    assert ex[["input", "output", "target_label", "direction"]].values.tolist() == [
        ["bad", "good", 1, "forward"], ["good", "bad", 0, "reverse"]]
