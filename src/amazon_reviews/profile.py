"""Descriptive profile of the raw splits (sizes, balance, lengths, duplicates, overlap)."""
import hashlib

import numpy as np
import pandas as pd

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def word_count(values: pd.Series) -> pd.Series:
    """Number of whitespace-separated words per text, without materialising token lists."""
    return values.str.count(r"\S+").astype("int32")


def describe(values: pd.Series) -> dict:
    """Mean, min, max and fixed quantiles of a numeric series, as plain numbers."""
    q = values.quantile(list(QUANTILES))
    return {"mean": float(values.mean()), "min": int(values.min()), "max": int(values.max()),
            **{f"p{round(k * 100)}": float(v) for k, v in q.items()}}


def text_hashes(df: pd.DataFrame) -> pd.Series:
    """Stable 64-bit hash of title + text (exact duplicate detection)."""
    return pd.Series([hashlib.blake2b(f"{t}\x1f{x}".encode("utf-8"), digest_size=8).hexdigest()
                      for t, x in zip(df["title"], df["text"])], index=df.index)


def profile_split(df: pd.DataFrame, hashes: pd.Series) -> dict:
    """Profile one raw split (original 1/2 polarity column)."""
    words = df["text"].pipe(word_count)
    title_words = df["title"].pipe(word_count)
    conflict = (pd.DataFrame({"h": hashes, "p": df["polarity"]})
                .groupby("h")["p"].nunique().gt(1).sum())
    return {
        "rows": int(len(df)),
        "class_counts": {str(k): int(v)
                         for k, v in df["polarity"].value_counts().sort_index().items()},
        "empty_title": int((df["title"].str.strip() == "").sum()),
        "empty_text": int((df["text"].str.strip() == "").sum()),
        "text_chars": describe(df["text"].str.len()),
        "text_words": describe(words),
        "title_words": describe(title_words),
        "text_words_by_class": {str(k): describe(words[df["polarity"] == k])
                                for k in sorted(df["polarity"].unique())},
        "exact_duplicates": int(hashes.duplicated(keep="first").sum()),
        "duplicate_groups_with_conflicting_labels": int(conflict),
    }


def overlap(train_hashes: pd.Series, test_hashes: pd.Series) -> dict:
    """Test rows whose exact title + text also appears in train."""
    in_train = test_hashes.isin(set(train_hashes))
    return {"test_rows_in_train": int(in_train.sum()),
            "test_share_in_train": float(np.mean(in_train))}
