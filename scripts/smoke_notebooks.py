"""Execute the Kaggle notebooks locally on CPU with tiny sizes (NB_SMOKE=1, no Hub pushes).

Usage: python scripts/smoke_notebooks.py [--work DIR] [names...]
Executed copies are written to DIR (default: build/nb_smoke), never over notebooks/.
"""
import argparse
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["01_synthetic_pairs", "02_char_seq2seq", "03_flan_t5_finetune"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT / "build/nb_smoke")
    p.add_argument("names", nargs="*", default=NAMES)
    args = p.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ.update({"NB_SMOKE": "1", "NB_WORK": str(args.work), "NB_PROJECT": str(ROOT)})
    for name in args.names:
        nb = nbformat.read(ROOT / f"notebooks/{name}.ipynb", as_version=4)
        start = time.time()
        NotebookClient(nb, timeout=3600, kernel_name="python3",
                       resources={"metadata": {"path": str(args.work)}}).execute()
        nbformat.write(nb, args.work / f"{name}.executed.ipynb")
        print(f"{name}: OK in {time.time() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
