"""Serving logic shared by the public API: validation, rate limits, request ids, model loading.

Framework-free on purpose: `webapp.py` wires it to Gradio (API endpoints `polarity` and
`generate`) and to plain REST routes, and the tests exercise it with fake models.
"""
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .data import LABEL_NAMES, clean_text
from .pairs import with_prefix

MIN_CHARS, MAX_CHARS = 1, 2000
MAX_BODY_BYTES = 8 * 1024
CHAR_MODEL_MAX = 300
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

logger = logging.getLogger("amazon_review_api")


class InputError(ValueError):
    """Invalid user input (returned as a 422 / validation error)."""


class RateLimited(RuntimeError):
    """Too many requests from one client (429)."""


class Busy(RuntimeError):
    """Generation queue full or wait timed out (503)."""


class ModelUnavailable(RuntimeError):
    """The requested model is not loaded (503)."""


def new_request_id() -> str:
    return uuid.uuid4().hex


def validate_text(text) -> str:
    """Text must be a string with 1-2,000 characters after stripping whitespace."""
    if not isinstance(text, str):
        raise InputError("text must be a string")
    t = text.strip()
    if len(t) < MIN_CHARS:
        raise InputError("text is empty")
    if len(t) > MAX_CHARS:
        raise InputError(f"text is longer than {MAX_CHARS} characters")
    return t


def client_key(forwarded_for: str | None, peer: str | None, trusted_hops: int = 1) -> str:
    """Client address for rate limiting. Behind the Spaces proxy the real address is the entry
    added by the trusted proxy (counted from the right of X-Forwarded-For), which a client
    cannot spoof by sending its own header."""
    if forwarded_for and trusted_hops > 0:
        parts = [p.strip() for p in forwarded_for.split(",") if p.strip()]
        if len(parts) >= trusted_hops:
            return parts[-trusted_hops]
    return peer or "unknown"


def hash_client(key: str) -> str:
    """Short salted hash so logs never store raw IP addresses."""
    salt = os.environ.get("LOG_SALT", "amazon-review-api")
    return hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12]


class RateLimiter:
    """In-memory sliding-window limiter per client key (one process, so no shared store)."""

    def __init__(self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self.clock = limit, window_s, clock
        self.hits: dict[str, deque] = {}
        self.lock = threading.Lock()

    def check(self, key: str) -> None:
        now = self.clock()
        with self.lock:
            q = self.hits.setdefault(key, deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                raise RateLimited(f"rate limit: {self.limit} requests per {self.window:.0f} s")
            q.append(now)
            if len(self.hits) > 10_000:  # bound memory
                for k in [k for k, v in self.hits.items() if not v]:
                    del self.hits[k]


class GenerationGate:
    """At most `max_concurrent` generations at once and `max_waiting` callers in line; others
    get Busy immediately (503), and waiting longer than `timeout_s` also gives Busy."""

    def __init__(self, max_concurrent: int = 1, max_waiting: int = 4, timeout_s: float = 20.0):
        self.sem = threading.Semaphore(max_concurrent)
        self.max_waiting, self.timeout = max_waiting, timeout_s
        self.waiting = 0
        self.lock = threading.Lock()

    def __enter__(self):
        if self.sem.acquire(blocking=False):
            return self
        with self.lock:
            if self.waiting >= self.max_waiting:
                raise Busy("generation queue is full, retry later")
            self.waiting += 1
        try:
            if not self.sem.acquire(timeout=self.timeout):
                raise Busy("generation queue wait timed out, retry later")
        finally:
            with self.lock:
                self.waiting -= 1
        return self

    def __exit__(self, *exc):
        self.sem.release()
        return False


def log_event(**fields) -> None:
    logger.info(json.dumps(fields, ensure_ascii=False, default=str))


def polarity_dict(label: int, confidence: float) -> dict:
    return {"polarity": int(label), "label": LABEL_NAMES[int(label)],
            "confidence": round(float(confidence), 4)}


@dataclass
class ReviewService:
    """Business logic of both endpoints. `t5_generate(inputs) -> outputs` receives prefixed,
    cleaned inputs; `char_model` has `.generate(texts, target_labels)`."""

    classifier: object
    t5_generate: Callable[[list[str]], list[str]] | None = None
    char_model: object | None = None
    t5_name: str = "flan-t5"

    def models(self) -> dict:
        return {"polarity": "tfidf_logreg",
                "generate": [m for m, ok in (("t5", self.t5_generate is not None),
                                             ("char", self.char_model is not None)) if ok]}

    def classify(self, text: str) -> dict:
        labels, conf = self.classifier.predict_with_confidence([clean_text(text)])
        return polarity_dict(int(labels[0]), float(conf[0]))

    def polarity(self, text: str) -> dict:
        return {**self.classify(validate_text(text)), "model": "tfidf_logreg"}

    def generate(self, text: str, model: str = "t5") -> dict:
        text = validate_text(text)
        model = (model or "t5").lower()
        if model not in {"t5", "char"}:
            raise InputError('model must be "t5" or "char"')
        detected = self.classify(text)
        target = 1 - detected["polarity"]
        cleaned = clean_text(text)
        truncated = False
        if model == "t5":
            if self.t5_generate is None:
                raise ModelUnavailable("the fine-tuned model is not loaded")
            out = self.t5_generate([with_prefix(cleaned, target)])[0]
            name = self.t5_name
        else:
            if self.char_model is None:
                raise ModelUnavailable("the character model is not loaded")
            truncated = len(cleaned) > CHAR_MODEL_MAX
            out = self.char_model.generate([cleaned[:CHAR_MODEL_MAX]], [target])[0]
            name = "char-seq2seq"
        out = out.strip()
        result = {"polarity": detected["polarity"], "label": detected["label"],
                  "confidence": detected["confidence"],
                  "target_polarity": target, "target_label": LABEL_NAMES[target],
                  "generated_text": out, "model": name}
        if out:
            result["generated_polarity"] = self.classify(out)
        if truncated:
            result["input_truncated_to"] = CHAR_MODEL_MAX
        return result


# ---------------------------------------------------------------- model loading (Hub, pinned)

def load_manifest(path: str | Path) -> dict:
    """models.json: {"classifier": {...}, "char": {...}, "t5": {...}}; each entry has either a
    local `path` or a Hub `repo` + 40-hex `revision` (+ optional `subdir`). Unpinned revisions
    are refused unless ALLOW_UNPINNED=1 (local testing only)."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, entry in manifest.items():
        if name.startswith("_") or not isinstance(entry, dict) or "path" in entry:
            continue
        if not _SHA_RE.match(str(entry.get("revision", ""))) and \
                os.environ.get("ALLOW_UNPINNED") != "1":
            raise ValueError(f"models.json: '{name}' revision must be a full commit hash")
    return manifest


def resolve(entry: dict, cache_dir: str | None = None) -> Path:
    """Local directory for a manifest entry (downloads a pinned snapshot from the Hub)."""
    if "path" in entry:
        return Path(entry["path"])
    from huggingface_hub import snapshot_download
    allow = [f"{entry['subdir']}/*"] if entry.get("subdir") else None
    root = Path(snapshot_download(entry["repo"], revision=entry["revision"],
                                  allow_patterns=allow, cache_dir=cache_dir))
    return root / entry["subdir"] if entry.get("subdir") else root
