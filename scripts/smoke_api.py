"""Smoke test of the public API (REST routes and Gradio API), with latency percentiles.

Usage:
    python scripts/smoke_api.py --base-url https://abelcetina-amazon-review-api.hf.space
    python scripts/smoke_api.py --base-url http://127.0.0.1:7860 --out results/api_smoke_local.json
Checks: /health, polarity on 5 reviews, generate (t5 and char), invalid inputs (422), oversized
body (413), the Gradio API call for both names, and optionally the rate limit (429).
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
REVIEWS = [
    "great blender. it crushes ice in seconds, easy to clean and very quiet. highly recommend.",
    "waste of money. the zipper broke after two days and the seller never answered my emails.",
    "the book arrived on time and the story kept me reading until 3 am. loved every page.",
    "terrible headphones. the left side stopped working after a week and the sound is muddy.",
    "good value for the price. the case fits my phone perfectly and the buttons feel solid.",
]


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(round(q * (len(s) - 1))))], 1)


def timed(client: httpx.Client, method: str, url: str, **kw) -> tuple[httpx.Response, float]:
    start = time.perf_counter()
    r = client.request(method, url, **kw)
    return r, (time.perf_counter() - start) * 1000


def gradio_call(client: httpx.Client, base: str, name: str, data: list) -> tuple[dict, float]:
    start = time.perf_counter()
    r = client.post(f"{base}/gradio_api/call/{name}", json={"data": data})
    r.raise_for_status()
    stream = client.get(f"{base}/gradio_api/call/{name}/{r.json()['event_id']}").text
    payload = [ln[5:].strip() for ln in stream.splitlines() if ln.startswith("data:")]
    return json.loads(payload[-1])[0], (time.perf_counter() - start) * 1000


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True)
    p.add_argument("--out", type=Path, default=ROOT / "results/api_smoke_space.json")
    p.add_argument("--check-rate-limit", action="store_true")
    args = p.parse_args(argv)
    base = args.base_url.rstrip("/")
    checks, lat = {}, {"polarity": [], "generate_t5": [], "generate_char": [],
                       "gradio_polarity": [], "gradio_generate": []}
    samples = []
    with httpx.Client(timeout=120) as c:
        r, ms = timed(c, "GET", f"{base}/health")
        checks["health"] = r.status_code == 200
        health = r.json() if r.status_code == 200 else {}
        for text in REVIEWS:
            r, ms = timed(c, "POST", f"{base}/polarity", json={"text": text})
            ok = r.status_code == 200 and set(r.json()) >= {"polarity", "confidence", "request_id"}
            checks.setdefault("polarity_schema", True)
            checks["polarity_schema"] &= ok
            lat["polarity"].append(ms)
        for model in ["t5", "char"]:
            for text in REVIEWS[:3]:
                r, ms = timed(c, "POST", f"{base}/generate", json={"text": text, "model": model})
                key = f"generate_{model}"
                if r.status_code == 200:
                    lat[key].append(ms)
                    samples.append({"model": model, "input": text, **r.json()})
                checks[f"{key}_status"] = r.status_code
        checks["empty_text_422"] = c.post(f"{base}/polarity", json={"text": ""}).status_code == 422
        checks["too_long_422"] = c.post(f"{base}/polarity",
                                        json={"text": "x" * 2001}).status_code == 422
        big = b'{"text": "' + b"x" * 9000 + b'"}'
        checks["body_over_8kb_413"] = c.post(f"{base}/polarity", content=big, headers={
            "content-type": "application/json"}).status_code == 413
        body, ms = gradio_call(c, base, "polarity", [REVIEWS[0]])
        checks["gradio_polarity"] = body.get("polarity") in (0, 1)
        lat["gradio_polarity"].append(ms)
        body, ms = gradio_call(c, base, "generate", [REVIEWS[1], "t5"])
        checks["gradio_generate"] = "generated_text" in body or body.get("error")
        lat["gradio_generate"].append(ms)
        if args.check_rate_limit:
            codes = [c.post(f"{base}/polarity", json={"text": "ok"}).status_code
                     for _ in range(35)]
            checks["rate_limit_429"] = 429 in codes
    result = {"base_url": base, "date": time.strftime("%Y-%m-%d %H:%M"), "health": health,
              "checks": checks,
              "latency_ms": {k: {"n": len(v), "p50": pct(v, 0.5), "p95": pct(v, 0.95),
                                 "mean": round(statistics.mean(v), 1) if v else None}
                             for k, v in lat.items()},
              "samples": samples}
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"checks": checks, "latency_ms": result["latency_ms"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
