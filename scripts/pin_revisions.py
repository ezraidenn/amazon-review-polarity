"""Write the current commit hash of each public model repo into space/models.json.

Run after the Kaggle notebooks have published the models; the Space then loads exactly these
revisions. Public repos only: no token is needed. Also records them in results/hub_revisions.json.
"""
import json
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    path = ROOT / "space/models.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    api, pinned = HfApi(), {}
    for name, entry in manifest.items():
        if not isinstance(entry, dict) or "repo" not in entry:
            continue
        entry["revision"] = api.model_info(entry["repo"]).sha
        pinned[name] = {"repo": entry["repo"], "revision": entry["revision"]}
        print(f"{name}: {entry['repo']} @ {entry['revision']}")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (ROOT / "results/hub_revisions.json").write_text(json.dumps(pinned, indent=2),
                                                     encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
