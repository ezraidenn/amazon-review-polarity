"""Loading, cleaning and sampling of the Amazon Review Polarity dataset (Zhang et al., 2015).

The raw CSV files have no header and three columns: polarity (1 = negative, 2 = positive),
title and text. Internally the label is remapped to 0 = negative, 1 = positive, which is also
the encoding the public API returns.
"""
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = ["polarity", "title", "text"]
LABEL_MAP = {1: 0, 2: 1}  # original -> project encoding
LABEL_NAMES = {0: "negative", 1: "positive"}

_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_SPACE_RE = re.compile(r"\s+")


def read_raw_csv(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Read one raw split as strings (missing title/text become '') with its original polarity."""
    df = pd.read_csv(path, header=None, names=RAW_COLUMNS, dtype={"polarity": "int8"},
                     keep_default_na=False, na_values=[], nrows=nrows, encoding="utf-8")
    df["title"] = df["title"].astype(str)
    df["text"] = df["text"].astype(str)
    return df


def encode_labels(polarity: pd.Series) -> np.ndarray:
    """Map the original 1/2 polarity to 0 (negative) / 1 (positive); fail on anything else."""
    unknown = set(pd.unique(polarity)) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"unexpected polarity values: {sorted(unknown)}")
    return polarity.map(LABEL_MAP).to_numpy(dtype=np.int8)


def clean_text(text: str) -> str:
    """Light normalisation shared by every model: unescape HTML, drop tags and URLs,
    lowercase and collapse whitespace. Punctuation is kept (it carries sentiment, e.g. '!!!')."""
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip().lower()


def join_title_text(title: str, text: str) -> str:
    """Concatenate title and body with a period so the title reads as a first sentence."""
    title, text = title.strip(), text.strip()
    if not title:
        return text
    if not text:
        return title
    sep = " " if title[-1] in ".!?" else ". "
    return f"{title}{sep}{text}"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model input column `review` (cleaned title + text) and the 0/1 `label`."""
    return pd.DataFrame({
        "label": encode_labels(df["polarity"]),
        "review": [clean_text(join_title_text(t, x)) for t, x in zip(df["title"], df["text"])],
    })


def stratified_sample(df: pd.DataFrame, n: int, label_col: str = "label",
                      seed: int = 42) -> pd.DataFrame:
    """Draw n rows keeping the class proportions of df (largest-remainder rounding)."""
    if n >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    shares = df[label_col].value_counts(normalize=True).sort_index()
    quotas = np.floor(shares * n).astype(int)
    remainder = int(n - quotas.sum())
    for label in (shares * n - quotas).sort_values(ascending=False).index[:remainder]:
        quotas[label] += 1
    parts = [df[df[label_col] == label].sample(int(q), random_state=seed)
             for label, q in quotas.items()]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
