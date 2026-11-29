"""Build dist/amazon-review-bundle.zip, the Kaggle dataset the notebooks attach as input.

Contents: the `amazon_reviews` package (src/), the portable classifiers (models/tfidf_portable,
models/review_dnn without the full .keras file) and the classifier results. No data, no secrets.
Run scripts/export_classifiers.py first.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    out = ROOT / "dist/amazon-review-bundle.zip"
    out.parent.mkdir(exist_ok=True)
    files = sorted((ROOT / "src/amazon_reviews").glob("*.py"))
    files += sorted((ROOT / "models/tfidf_portable").glob("*"))
    files += [ROOT / "models/review_dnn" / f for f in
              ("config.json", "vocab.json", "model.weights.h5")]
    files += [ROOT / "results" / f for f in ("classifiers.json", "export_check.json")]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing files (run scripts/export_classifiers.py): {missing}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
