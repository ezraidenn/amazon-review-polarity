"""Environment helpers shared by the Kaggle notebooks (and their local smoke runs).

On Kaggle the project bundle and the Amazon dataset are read-only inputs under /kaggle/input;
outputs go to /kaggle/working. The Hugging Face write token is read from the Kaggle secret
`HF_TOKEN` and passed explicitly to each Hub call (it is never written to disk or printed).
"""
import importlib
import os
import subprocess
import sys
from pathlib import Path

HUB_NAMESPACE = "abelcetina"
REPOS = {
    "classifiers": f"{HUB_NAMESPACE}/amazon-review-classifiers",
    "pairs": f"{HUB_NAMESPACE}/amazon-review-polarity-pairs",
    "char": f"{HUB_NAMESPACE}/amazon-review-char-seq2seq",
}


def t5_repo(base_model: str) -> str:
    """Hub repo of the fine-tuned model, e.g. abelcetina/flan-t5-base-amazon-polarity-flip."""
    return f"{HUB_NAMESPACE}/{base_model.split('/')[-1]}-amazon-polarity-flip"


def on_kaggle() -> bool:
    return Path("/kaggle/working").exists()


def smoke() -> bool:
    """Tiny local run (NB_SMOKE=1): small models, a few rows, no Hub pushes."""
    return os.environ.get("NB_SMOKE") == "1"


def work_dir() -> Path:
    d = Path("/kaggle/working") if on_kaggle() else Path(os.environ.get("NB_WORK", "nb_work"))
    d = d.resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_one(pattern: str, roots: list[Path]) -> Path | None:
    for root in roots:
        hits = sorted(root.glob(pattern)) if root.exists() else []
        if hits:
            return hits[0]
    return None


def input_roots() -> list[Path]:
    if on_kaggle():
        return [Path("/kaggle/input")]
    return [Path(os.environ.get("NB_PROJECT", ".")).resolve()]


def hf_token() -> str | None:
    """Kaggle secret HF_TOKEN (None locally or when the secret is not attached)."""
    if not on_kaggle():
        return None
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as exc:  # secret missing or not attached to this notebook
        print(f"HF_TOKEN secret not available ({type(exc).__name__}); Hub steps will be skipped")
        return None


def pip_if_missing(module: str, requirement: str) -> None:
    """Install a package only when it cannot be imported (never touches torch)."""
    try:
        importlib.import_module(module)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", requirement], check=True)


def push_folder(folder: Path, repo_id: str, token: str | None, repo_type: str = "model",
                private: bool = False, message: str = "Upload from Kaggle run") -> str | None:
    """Create the repo if needed and upload the folder; returns the new commit hash."""
    if token is None:
        print(f"[skip push] {repo_id} (no token)")
        return None
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    info = api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type=repo_type,
                             commit_message=message)
    sha = getattr(info, "oid", None)
    print(f"pushed {folder} -> https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}"
          f"{repo_id} (commit {sha})")
    return sha


def hide_gpus_from_tensorflow() -> None:
    """Run TensorFlow (the DNN judge) on CPU so it never competes with PyTorch for GPU memory.
    Must run before TensorFlow touches a device."""
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError as exc:  # devices already initialised
        print(f"TensorFlow devices already initialised: {exc}")
