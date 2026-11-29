"""Profile the raw Kaggle splits and cache cleaned parquet copies for the models.

Usage: python scripts/profile_data.py [--raw data/raw/kaggle]
Writes results/data_profile.json and data/processed/{train,test}.parquet.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from amazon_reviews.data import prepare, read_raw_csv  # noqa: E402
from amazon_reviews.profile import describe, overlap, word_count, profile_split, text_hashes  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/kaggle")
    parser.add_argument("--out", type=Path, default=ROOT / "results/data_profile.json")
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    profile = {"source": "kaggle:kritanjalijain/amazon-reviews",
               "label_encoding_original": {"1": "negative", "2": "positive"},
               "label_encoding_project": {"0": "negative", "1": "positive"}}
    hashes = {}
    args.processed.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        df = read_raw_csv(args.raw / f"{split}.csv")
        hashes[split] = text_hashes(df)
        profile[split] = profile_split(df, hashes[split])
        print(f"{split}: profiled ({time.perf_counter() - start:.0f}s)", flush=True)
        prepared = prepare(df)
        prepared["hash"] = hashes[split].to_numpy()
        del df
        prepared.to_parquet(args.processed / f"{split}.parquet", index=False)
        profile[split]["review_words_after_cleaning"] = describe(
            word_count(prepared["review"]))
        print(f"{split}: {len(prepared):,} rows ({time.perf_counter() - start:.0f}s)", flush=True)
    profile["train_test_overlap"] = overlap(hashes["train"], hashes["test"])
    profile["seconds"] = round(time.perf_counter() - start, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(json.dumps(profile, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
