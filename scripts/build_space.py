"""Copy the serving modules next to space/app.py so the space/ folder is self-contained.

Run before uploading space/ to the Hugging Face Space (and after any change in src/).
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["__init__", "data", "pairs", "portable", "seq2seq", "serving", "webapp"]


def main() -> int:
    dest = ROOT / "space/amazon_reviews"
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for m in MODULES:
        shutil.copy(ROOT / f"src/amazon_reviews/{m}.py", dest / f"{m}.py")
    print("copied", len(MODULES), "modules to", dest.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
