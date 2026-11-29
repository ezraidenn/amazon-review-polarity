import json
import threading

import numpy as np
import pytest

from amazon_reviews.serving import (Busy, GenerationGate, InputError, ModelUnavailable,
                                    RateLimited, RateLimiter, ReviewService, client_key,
                                    load_manifest, validate_text)


class FakeClassifier:
    def predict_with_confidence(self, texts):
        p = np.array([0.9 if "great" in t else 0.2 for t in texts])
        labels = (p >= 0.5).astype(int)
        return labels, np.where(labels == 1, p, 1 - p)


class FakeChar:
    def generate(self, texts, target_labels):
        return ["great stuff" if y == 1 else "awful stuff" for y in target_labels]


def fake_t5(inputs):
    return ["it is great" if i.startswith("to_positive: ") else "it is awful" for i in inputs]


def service(**kw):
    return ReviewService(classifier=FakeClassifier(), **kw)


def test_validate_text():
    assert validate_text("  hi ") == "hi"
    for bad in ["", "   ", None, 5, "x" * 2001]:
        with pytest.raises(InputError):
            validate_text(bad)
    assert validate_text("x" * 2000)


def test_client_key_uses_proxy_entry():
    assert client_key("1.1.1.1, 9.9.9.9", "10.0.0.1") == "9.9.9.9"
    assert client_key(None, "10.0.0.1") == "10.0.0.1"
    assert client_key("1.1.1.1", "10.0.0.1", trusted_hops=0) == "10.0.0.1"


def test_rate_limiter_window():
    now = [0.0]
    rl = RateLimiter(2, 60, clock=lambda: now[0])
    rl.check("a"), rl.check("a")
    with pytest.raises(RateLimited):
        rl.check("a")
    rl.check("b")
    now[0] = 61
    rl.check("a")


def test_generation_gate_rejects_when_full():
    gate = GenerationGate(max_concurrent=1, max_waiting=0, timeout_s=0.1)
    with gate:
        with pytest.raises(Busy):
            with gate:
                pass
    gate2 = GenerationGate(max_concurrent=1, max_waiting=1, timeout_s=0.05)
    hold = threading.Event()
    t = threading.Thread(target=lambda: (gate2.__enter__(), hold.wait(), gate2.__exit__()))
    t.start()
    with pytest.raises(Busy):  # waits, then times out
        with gate2:
            pass
    hold.set(), t.join()


def test_service_polarity_and_generate():
    s = service(t5_generate=fake_t5, char_model=FakeChar())
    assert s.polarity("Great!") == {"polarity": 1, "label": "positive", "confidence": 0.9,
                                    "model": "tfidf_logreg"}
    g = s.generate("this was awful", "t5")
    assert g["polarity"] == 0 and g["target_polarity"] == 1
    assert g["generated_text"] == "it is great" and g["generated_polarity"]["polarity"] == 1
    c = s.generate("great " * 80, "char")
    assert c["generated_text"] == "awful stuff" and c["input_truncated_to"] == 300
    with pytest.raises(InputError):
        s.generate("x", "gpt")
    with pytest.raises(ModelUnavailable):
        service().generate("x", "t5")
    assert service(char_model=FakeChar()).models()["generate"] == ["char"]


def test_manifest_requires_pinned_revisions(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_UNPINNED", raising=False)
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"classifier": {"repo": "a/b", "revision": "main"}}))
    with pytest.raises(ValueError):
        load_manifest(p)
    p.write_text(json.dumps({"classifier": {"repo": "a/b", "revision": "a" * 40},
                             "char": {"path": "x"}, "_comment": "ok"}))
    assert load_manifest(p)["char"] == {"path": "x"}
