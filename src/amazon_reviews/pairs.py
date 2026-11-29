"""Synthetic parallel pairs for polarity transfer: source sampling, prompt, quality filters, splits.

A source review (real, from the clean training split) is rewritten by an instruct model with the
opposite sentiment. The rewrite is kept only if it passes every filter below, in this order:

1. format: wrapping quotes stripped; meta text ("here is", "rewritten", notes) and
   non-English output rejected;
2. length ratio target/source (characters) inside LENGTH_RATIO;
3. word-set Jaccard overlap with the source inside JACCARD (not a copy, not a new review);
4. polarity flip: the TF-IDF classifier gives the target polarity with confidence >= FLIP_CONF
   and the DNN (second, independent judge) agrees;
5. exact duplicates of an earlier kept rewrite are dropped.
"""
import hashlib
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .data import LABEL_NAMES, clean_text, join_title_text

PROMPT = ("Rewrite this Amazon review so that it expresses the opposite sentiment. Keep the "
          "product, the details and the length. Output only the rewritten review.")
TARGET_PREFIX = {0: "to_negative: ", 1: "to_positive: "}

_META_RE = re.compile(
    r"^(here is|here's|sure[,!.]|certainly[,!.]|of course[,!.]|rewritten|opposite)"
    r"|\bhere(?: is|'s) (?:the|a|your) (?:rewritten|revised|new|opposite)"
    r"|rewritten review|opposite sentiment|original review|as an ai\b"
    r"|\bnote:|sentiment:|\(note", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9']+")
_QUOTES = "\"'“”‘’"


@dataclass(frozen=True)
class FilterConfig:
    length_ratio: tuple[float, float] = (0.6, 1.6)
    jaccard: tuple[float, float] = (0.2, 0.9)
    flip_conf: float = 0.8
    min_ascii_letter_share: float = 0.95


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def source_pool(raw: pd.DataFrame, min_words: int = 15, max_words: int = 80,
                max_chars: int = 300) -> pd.DataFrame:
    """Eligible sources from a raw split (polarity/title/text): `source_raw` keeps the original
    casing for the prompt, `source` is the cleaned model text, `label` is 0/1."""
    raw_text = [join_title_text(t, x) for t, x in zip(raw["title"], raw["text"])]
    df = pd.DataFrame({"label": raw["polarity"].map({1: 0, 2: 1}).astype("int8"),
                       "source_raw": raw_text})
    df["source"] = [clean_text(t) for t in df["source_raw"]]
    n_words = df["source"].str.count(r"\S+")
    keep = n_words.between(min_words, max_words) & (df["source"].str.len() <= max_chars)
    return df[keep].reset_index(drop=True)


def sample_sources(pool: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Balanced sample (n/2 per polarity) with a stable id per source."""
    per = n // 2
    parts = [pool[pool["label"] == k].sample(per, random_state=seed) for k in (0, 1)]
    out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out.insert(0, "id", [hashlib.blake2b(s.encode("utf-8"), digest_size=6).hexdigest()
                         for s in out["source"]])
    return out.drop_duplicates("id").reset_index(drop=True)


def build_messages(review: str) -> list[dict]:
    """Chat messages for the instruct model."""
    return [{"role": "system", "content": "You are a careful editor of product reviews."},
            {"role": "user", "content": f"{PROMPT}\n\nReview: {review}"}]


def normalize_output(text: str) -> str:
    """Strip whitespace and quotes that wrap the whole output."""
    t = text.strip()
    while len(t) >= 2 and t[0] in _QUOTES and t[-1] in _QUOTES:
        t = t[1:-1].strip()
    return t


def is_meta(text: str) -> bool:
    return bool(_META_RE.search(text)) or "\n\n" in text.strip()


def ascii_letter_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


def length_ratio(source: str, target: str) -> float:
    return len(target) / max(len(source), 1)


def jaccard(source: str, target: str) -> float:
    a, b = set(words(source)), set(words(target))
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def filter_pairs(df: pd.DataFrame,
                 tfidf_proba: Callable[[list[str]], np.ndarray],
                 dnn_proba: Callable[[list[str]], np.ndarray] | None = None,
                 cfg: FilterConfig = FilterConfig()) -> tuple[pd.DataFrame, dict]:
    """Apply the filters to rows with `source`, `label` (source polarity) and `output` (raw model
    text). Returns the kept pairs (with `target`, `target_label` and judge scores) and a stats
    dict with the number of rows left after each filter."""
    stats = {"generated": int(len(df)), "config": asdict(cfg)}
    d = df.copy()
    d["target_label"] = (1 - d["label"]).astype("int8")
    d["output_norm"] = [normalize_output(str(t)) for t in d["output"]]
    ok = ~d["output_norm"].map(is_meta) & (d["output_norm"].str.len() > 0)
    ok &= d["output_norm"].map(ascii_letter_share) >= cfg.min_ascii_letter_share
    d = d[ok].copy()
    stats["after_format"] = int(len(d))
    d["target"] = [clean_text(t) for t in d["output_norm"]]
    d["length_ratio"] = [length_ratio(s, t) for s, t in zip(d["source"], d["target"])]
    d = d[d["length_ratio"].between(*cfg.length_ratio)].copy()
    stats["after_length"] = int(len(d))
    d["jaccard"] = [jaccard(s, t) for s, t in zip(d["source"], d["target"])]
    d = d[d["jaccard"].between(*cfg.jaccard)].copy()
    stats["after_jaccard"] = int(len(d))
    if len(d):
        p = np.asarray(tfidf_proba(d["target"].tolist()), dtype=float)
        d["tfidf_p_target"] = np.where(d["target_label"] == 1, p, 1 - p)
        flip = d["tfidf_p_target"] >= cfg.flip_conf
        if dnn_proba is not None:
            q = np.asarray(dnn_proba(d["target"].tolist()), dtype=float)
            d["dnn_p_target"] = np.where(d["target_label"] == 1, q, 1 - q)
            flip &= d["dnn_p_target"] >= 0.5
        d = d[flip].copy()
    stats["after_flip"] = int(len(d))
    d = d[d["target"] != d["source"]]
    d = d.drop_duplicates("target").copy()
    stats["kept"] = int(len(d))
    stats["keep_rate"] = stats["kept"] / max(stats["generated"], 1)
    stats["kept_by_source_label"] = {LABEL_NAMES[int(k)]: int(v)
                                     for k, v in d["label"].value_counts().sort_index().items()}
    cols = [c for c in ["id", "label", "target_label", "source", "target", "length_ratio",
                        "jaccard", "tfidf_p_target", "dnn_p_target"] if c in d.columns]
    return d[cols].reset_index(drop=True), stats


def assign_split(ids: pd.Series, seed: int = 42,
                 shares: tuple[float, float, float] = (0.90, 0.05, 0.05)) -> pd.Series:
    """Deterministic train/validation/test split by source id (hash-based, seeded)."""
    def bucket(i: str) -> float:
        h = hashlib.blake2b(f"{seed}:{i}".encode("utf-8"), digest_size=8).hexdigest()
        return int(h, 16) / 16 ** 16
    cut1, cut2 = shares[0], shares[0] + shares[1]
    return ids.map(lambda i: "train" if bucket(i) < cut1 else
                   ("validation" if bucket(i) < cut2 else "test"))


def to_examples(pairs: pd.DataFrame, both_directions: bool = True) -> pd.DataFrame:
    """Training examples: forward (real review -> rewrite) and, optionally, reverse
    (rewrite -> real review). Columns: input, output, target_label, direction, id."""
    fwd = pd.DataFrame({"id": pairs["id"], "input": pairs["source"], "output": pairs["target"],
                        "target_label": pairs["target_label"].astype("int8"),
                        "direction": "forward"})
    if not both_directions:
        return fwd.reset_index(drop=True)
    rev = pd.DataFrame({"id": pairs["id"], "input": pairs["target"], "output": pairs["source"],
                        "target_label": pairs["label"].astype("int8"), "direction": "reverse"})
    return pd.concat([fwd, rev], ignore_index=True)


def with_prefix(text: str, target_label: int) -> str:
    """Input for the fine-tuned model: `to_positive: ...` or `to_negative: ...`."""
    return TARGET_PREFIX[int(target_label)] + text
