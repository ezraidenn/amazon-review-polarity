"""Rewrite source reviews with an instruct model (one worker per GPU, resumable).

Usage (one process per device; the notebook launches them):
    python -m amazon_reviews.synth --model Qwen/Qwen2.5-1.5B-Instruct \
        --input sources.jsonl --output gen_0.jsonl --shard 0 --num-shards 2

Input JSONL rows need `id` and `source_raw`. Output rows: id, model, output, new_tokens.
Rows already present in the output file are skipped, so a restarted run continues.
"""
import argparse
import json
import time
from pathlib import Path

from .hf_utils import dtype_kwargs
from .pairs import build_messages


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(model_name: str, rows: list[dict], output: Path, batch_size: int = 48,
        max_new_tokens: int = 160, temperature: float = 0.7, top_p: float = 0.9,
        seed: int = 42, log_every: int = 10) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    done = {r["id"] for r in read_jsonl(output)}
    todo = [r for r in rows if r["id"] not in done]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32  # T4 has no bfloat16
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, **dtype_kwargs(dtype)).to(device).eval()
    torch.manual_seed(seed)

    prompts = [tok.apply_chat_template(build_messages(r["source_raw"]), tokenize=False,
                                       add_generation_prompt=True) for r in todo]
    order = sorted(range(len(todo)), key=lambda i: len(prompts[i]))  # less padding
    start, new_tokens, batches = time.perf_counter(), 0, 0
    with output.open("a", encoding="utf-8") as f:
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                     temperature=temperature, top_p=top_p,
                                     repetition_penalty=1.05, pad_token_id=tok.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for i, g, text in zip(idx, gen, texts):
                n = int((g != tok.pad_token_id).sum())
                new_tokens += n
                f.write(json.dumps({"id": todo[i]["id"], "model": model_name, "output": text,
                                    "new_tokens": n}, ensure_ascii=False) + "\n")
            f.flush()
            batches += 1
            if batches % log_every == 0:
                el = time.perf_counter() - start
                print(f"[{model_name}] {b + len(idx)}/{len(order)} rows, "
                      f"{new_tokens / el:.0f} new tokens/s", flush=True)
    seconds = time.perf_counter() - start
    return {"model": model_name, "device": device, "rows": len(todo),
            "skipped_done": len(done), "seconds": seconds, "new_tokens": new_tokens,
            "tokens_per_second": new_tokens / seconds if seconds else 0.0,
            "rows_per_second": len(todo) / seconds if seconds else 0.0}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--limit", type=int, default=0, help="0 = all rows of the shard")
    args = p.parse_args(argv)
    rows = [r for k, r in enumerate(read_jsonl(args.input)) if k % args.num_shards == args.shard]
    if args.limit:
        rows = rows[:args.limit]
    stats = run(args.model, rows, args.output, args.batch_size, args.max_new_tokens)
    stats_path = args.output.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
