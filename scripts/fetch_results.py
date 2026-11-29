"""Download the metrics written by the Kaggle runs from the public Hub repos into results/.

No token needed. Files: char_seq2seq.json, pairs.json, spike_s1.json (char model repo,
data_report/), flan_t5.json and generators_eval.json (fine-tuned model repo).
Usage: python scripts/fetch_results.py [--t5-repo abelcetina/flan-t5-base-amazon-polarity-flip]
"""
import argparse
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from amazon_reviews.notebook_env import REPOS, t5_repo  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--t5-repo", default=t5_repo("google/flan-t5-base"))
    args = p.parse_args(argv)
    wanted = [(REPOS["char"], "char_seq2seq.json"), (REPOS["char"], "data_report/pairs.json"),
              (REPOS["char"], "data_report/spike_s1.json"), (args.t5_repo, "flan_t5.json"),
              (args.t5_repo, "generators_eval.json")]
    status = 0
    for repo, name in wanted:
        try:
            local = hf_hub_download(repo, name)
            shutil.copy(local, ROOT / "results" / Path(name).name)
            print(f"ok   {repo}/{name}")
        except Exception as exc:
            print(f"miss {repo}/{name}: {type(exc).__name__}")
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
