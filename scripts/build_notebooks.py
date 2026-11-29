"""Generate the three Kaggle notebooks in notebooks/ from the cell sources below.

Run: python scripts/build_notebooks.py
Each notebook runs unattended on Kaggle ("Save & Run All", GPU T4 x2, internet on, secret
HF_TOKEN attached) and also as a tiny local smoke run with NB_SMOKE=1.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

SETUP = r'''
import json, os, subprocess, sys, time
from pathlib import Path

def _find_src():
    roots = [Path("/kaggle/input")] if Path("/kaggle/working").exists() else \
            [Path(os.environ.get("NB_PROJECT", ".")).resolve()]
    for root in roots:
        hits = sorted(root.glob("**/amazon_reviews/notebook_env.py"))
        if hits:
            return hits[0].parent.parent
    raise FileNotFoundError("Attach the 'amazon-review-bundle' dataset as an input")

SRC = _find_src()
sys.path.insert(0, str(SRC))
from amazon_reviews import notebook_env as env

SMOKE, WORK, TOKEN = env.smoke(), env.work_dir(), env.hf_token()
MODELS_DIR = SRC.parent / "models"  # bundle layout: src/ and models/ side by side
if not (MODELS_DIR / "tfidf_portable").exists():
    raise FileNotFoundError(f"portable classifiers not found in {MODELS_DIR}")
print("source:", SRC, "| models:", MODELS_DIR, "| work:", WORK, "| smoke:", SMOKE,
      "| hub token:", "yes" if TOKEN else "no")
'''

GPU_INFO = r'''
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (4, 46):
    raise RuntimeError("transformers >= 4.46 is required")
'''

# ----------------------------------------------------------------------------- notebook 01
NB1 = [
    ("md", """# 01 - Synthetic parallel pairs for polarity transfer

Rewrites real Amazon reviews with the opposite sentiment using a small open instruct model,
filters the rewrites with the two project classifiers and publishes the pairs.

**Kaggle settings**: Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached,
inputs `kritanjalijain/amazon-reviews` and the project bundle `amazon-review-bundle`.
Run with *Save Version -> Save & Run All (Commit)*.

Steps: (1) publish the classifiers, (2) spike: 300 reviews with Qwen2.5-1.5B-Instruct and
Phi-3.5-mini-instruct, pick the generator, (3) full run on both GPUs, (4) filters and splits,
(5) publish the private pair dataset."""),
    ("code", SETUP),
    ("code", GPU_INFO),
    ("code", r'''
N_SOURCES = 30_000          # rewrites in the full run (about 2/3 are expected to pass the filters)
SPIKE_N = 300               # reviews per model in the spike
CANDIDATES = {"qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
              "phi-3.5-mini": "microsoft/Phi-3.5-mini-instruct"}
BATCH = {"qwen2.5-1.5b": 64, "phi-3.5-mini": 24}
SEED = 42
if SMOKE:
    N_SOURCES, SPIKE_N = 16, 6
    CANDIDATES = {"qwen2.5-1.5b": "Qwen/Qwen2.5-0.5B-Instruct",
                  "phi-3.5-mini": "Qwen/Qwen2.5-0.5B-Instruct"}
    BATCH = {k: 8 for k in CANDIDATES}
'''),
    ("md", "## 1. Publish the classifiers (portable files, no pickle)"),
    ("code", r'''
import shutil
pub = WORK / "classifiers_repo"
shutil.rmtree(pub, ignore_errors=True)
shutil.copytree(MODELS_DIR / "tfidf_portable", pub / "tfidf_portable")
(pub / "review_dnn").mkdir(parents=True)
for f in ["config.json", "vocab.json", "model.weights.h5"]:
    shutil.copy(MODELS_DIR / "review_dnn" / f, pub / "review_dnn" / f)
for f in ["classifiers.json", "export_check.json"]:
    p = SRC.parent / "results" / f
    if p.exists():
        shutil.copy(p, pub / f)
(pub / "README.md").write_text("""---
license: apache-2.0
language: en
tags: [text-classification, sentiment-analysis, amazon-reviews]
---
# Amazon review polarity classifiers

Two classifiers trained on the Amazon Review Polarity dataset (Zhang et al., 2015), labels
0 = negative, 1 = positive. Input: cleaned "title. text" (lowercase, HTML and URLs removed).

- `tfidf_portable/`: TF-IDF (word 1-2-grams, sublinear TF) + logistic regression as plain files
  (term list JSON, NumPy weights). Test accuracy 0.9380 on the 400,000-review test split.
- `review_dnn/`: Keras CNN (embedding + Conv1D kernels 3 and 5) weights, vocabulary and config.
  Test accuracy 0.9342.

Metrics, 5-fold cross-validation and timings: `classifiers.json`.
""", encoding="utf-8")
env.push_folder(pub, env.REPOS["classifiers"], TOKEN, message="Portable classifiers")
'''),
    ("md", "## 2. Source reviews (clean train split, 15-80 words, at most 300 characters)"),
    ("code", r'''
import pandas as pd
from amazon_reviews.data import read_raw_csv
from amazon_reviews.pairs import sample_sources, source_pool
train_csv = env.find_one("**/train.csv", env.input_roots())
raw = read_raw_csv(train_csv, nrows=200_000 if SMOKE else None)
pool = source_pool(raw)
print(f"{len(raw):,} training reviews, {len(pool):,} eligible sources")
sources = sample_sources(pool, N_SOURCES + SPIKE_N, seed=SEED)
spike_src, main_src = sources.iloc[:SPIKE_N], sources.iloc[SPIKE_N:]
for name, df in [("spike_sources", spike_src), ("sources", main_src)]:
    df.to_json(WORK / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
print(main_src["label"].value_counts().to_dict())
del raw
'''),
    ("code", r'''
from amazon_reviews.judges import load_judges
from amazon_reviews.pairs import FilterConfig, filter_pairs
tfidf_proba, dnn_proba = load_judges(MODELS_DIR)
FILTERS = FilterConfig()
if SMOKE:  # tiny models write poor rewrites; open the filters so the pipeline runs end to end
    FILTERS, dnn_proba = FilterConfig(length_ratio=(0, 99), jaccard=(0, 1), flip_conf=0.0), None

def run_workers(model_id, src_file, out_prefix, shards, batch):
    """One generation process per GPU (resumable), each on its own shard."""
    import torch
    n_gpu = max(torch.cuda.device_count(), 1)
    procs = []
    for shard in range(shards):
        envv = {**os.environ, "PYTHONPATH": str(SRC)}
        if torch.cuda.is_available():
            envv["CUDA_VISIBLE_DEVICES"] = str(shard % n_gpu)
        log = open(WORK / f"{out_prefix}_{shard}.log", "a")
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "amazon_reviews.synth", "--model", model_id,
             "--input", str(src_file), "--output", str(WORK / f"{out_prefix}_{shard}.jsonl"),
             "--shard", str(shard), "--num-shards", str(shards), "--batch-size", str(batch)],
            env=envv, stdout=log, stderr=subprocess.STDOUT))
    last = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        if time.time() - last > 600:
            last = time.time()
            for shard in range(shards):
                lines = (WORK / f"{out_prefix}_{shard}.log").read_text().splitlines()
                print(time.strftime("%H:%M"), f"shard {shard}:", lines[-1] if lines else "")
    for shard, p in enumerate(procs):
        if p.returncode != 0:
            print((WORK / f"{out_prefix}_{shard}.log").read_text()[-3000:])
            raise RuntimeError(f"generation worker {shard} failed")
    stats = [json.loads((WORK / f"{out_prefix}_{s}.stats.json").read_text()) for s in range(shards)]
    rows = pd.concat([pd.read_json(WORK / f"{out_prefix}_{s}.jsonl", lines=True, dtype=False)
                      for s in range(shards)], ignore_index=True)
    return rows, stats
'''),
    ("md", "## 3. Spike S1: Qwen2.5-1.5B-Instruct vs Phi-3.5-mini-instruct"),
    ("code", r'''
spike = {}
for key, model_id in CANDIDATES.items():
    rows, stats = run_workers(model_id, WORK / "spike_sources.jsonl", f"spike_{key}", 1, BATCH[key])
    merged = spike_src.merge(rows[["id", "output"]], on="id")
    kept, fstats = filter_pairs(merged, tfidf_proba, dnn_proba, FILTERS)
    rps = stats[0]["rows_per_second"]
    spike[key] = {"model": model_id, "rows": len(merged), "keep_rate": fstats["keep_rate"],
                  "filters": fstats, "rows_per_second_one_gpu": rps,
                  "tokens_per_second_one_gpu": stats[0]["tokens_per_second"],
                  "projected_full_run_hours_two_gpus": N_SOURCES / max(rps * 2, 1e-9) / 3600,
                  "samples": merged.head(10)[["label", "source", "output"]].to_dict("records")}
    print(key, {k: round(v, 3) for k, v in spike[key].items() if isinstance(v, float)})
q, p = spike["qwen2.5-1.5b"], spike["phi-3.5-mini"]
# Phi only if it keeps clearly more pairs (+10 points) and the full run still fits in 5 hours
CHOSEN = "phi-3.5-mini" if (p["keep_rate"] >= q["keep_rate"] + 0.10 and
                            p["projected_full_run_hours_two_gpus"] <= 5) else "qwen2.5-1.5b"
spike["chosen"] = CHOSEN
spike["rule"] = "phi-3.5-mini if keep_rate >= qwen + 0.10 and projected time <= 5 h, else qwen"
(WORK / "spike_s1.json").write_text(json.dumps(spike, indent=2, ensure_ascii=False))
print("chosen generator:", CHOSEN)
'''),
    ("md", "## 4. Full run on both GPUs"),
    ("code", r'''
import torch
shards = 2 if torch.cuda.device_count() >= 2 else 1
gen_rows, gen_stats = run_workers(CANDIDATES[CHOSEN], WORK / "sources.jsonl", "gen", shards,
                                  BATCH[CHOSEN])
print(f"{len(gen_rows):,} rewrites;",
      {s['device']: round(s['rows_per_second'], 2) for s in gen_stats}, "rows/s per worker")
'''),
    ("md", "## 5. Filters and splits"),
    ("code", r'''
from amazon_reviews.pairs import assign_split
merged = main_src.merge(gen_rows[["id", "output"]], on="id")
pairs, fstats = filter_pairs(merged, tfidf_proba, dnn_proba, FILTERS)
pairs["split"] = assign_split(pairs["id"], seed=SEED)
if SMOKE:  # a handful of pairs: make sure every split has some rows
    pairs["split"] = (["validation", "test"] * 2 + ["train"] * len(pairs))[:len(pairs)]
out = WORK / "pairs_repo"
out.mkdir(exist_ok=True)
for split in ["train", "validation", "test"]:
    part = pairs[pairs["split"] == split].drop(columns="split")
    part.to_json(out / f"{split}.jsonl", orient="records", lines=True, force_ascii=False)
merged.to_json(out / "raw_generations.jsonl", orient="records", lines=True, force_ascii=False)
report = {"generator": CANDIDATES[CHOSEN], "n_sources": int(len(main_src)),
          "filters": fstats, "splits": pairs["split"].value_counts().to_dict(),
          "generation": gen_stats, "smoke": SMOKE}
(out / "pairs.json").write_text(json.dumps(report, indent=2))
(out / "spike_s1.json").write_text((WORK / "spike_s1.json").read_text())
print(json.dumps({k: v for k, v in fstats.items() if k != "config"}, indent=1))
print(report["splits"])
'''),
    ("code", r'''
(out / "README.md").write_text(f"""---
license: other
language: en
task_categories: [text2text-generation]
tags: [sentiment-transfer, amazon-reviews, synthetic]
---
# Amazon review polarity pairs (synthetic)

Real reviews from the Amazon Review Polarity training split, each rewritten with the opposite
sentiment by {CANDIDATES[CHOSEN]} and kept only if it passed the quality filters (format,
length ratio 0.6-1.6, word Jaccard 0.2-0.9, target polarity by the TF-IDF classifier with
confidence >= 0.8 and DNN agreement, no duplicates). Split 90/5/5 by source review.
Columns: id, label (source polarity), target_label, source, target, filter scores.
Counts and keep rate per filter: `pairs.json`. Spike results: `spike_s1.json`.
""", encoding="utf-8")
env.push_folder(out, env.REPOS["pairs"], TOKEN, repo_type="dataset", private=True,
                message="Synthetic polarity pairs")
print(pairs.sample(min(5, len(pairs)), random_state=1)[["source", "target"]].to_string())
'''),
]

# ----------------------------------------------------------------------------- notebook 02
LOAD_PAIRS = r'''
import pandas as pd
def load_pairs():
    local = WORK / "pairs_repo"
    if SMOKE or TOKEN is None:
        if not (local / "train.jsonl").exists():
            raise FileNotFoundError("pairs not found: run notebook 01 first (or attach HF_TOKEN)")
        folder = local
    else:
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(env.REPOS["pairs"], repo_type="dataset", token=TOKEN,
                                        allow_patterns=["*.jsonl", "*.json"]))
    return folder, {s: pd.read_json(folder / f"{s}.jsonl", lines=True, dtype=False)
                    for s in ["train", "validation", "test"]}
PAIRS_DIR, pairs = load_pairs()
print({k: len(v) for k, v in pairs.items()})
'''

NB2 = [
    ("md", """# 02 - Character-level sequence-to-sequence model (polarity inversion)

Encoder-decoder LSTM over characters as in the course slides: the encoder states initialise the
decoder, teacher forcing in training, greedy argmax decoding up to the character limit. One
model serves both directions (a direction symbol starts the input).

**Kaggle settings**: Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached,
input `amazon-review-bundle`. Needs the pair dataset from notebook 01 on the Hub.
Run with *Save Version -> Save & Run All (Commit)*."""),
    ("code", SETUP),
    ("code", r'''
MAX_LEN, LATENT, BATCH, EPOCHS, PATIENCE, LR, MIN_COUNT = 300, 512, 128, 40, 3, 1e-3, 5
if SMOKE:
    LATENT, BATCH, EPOCHS, MIN_COUNT = 32, 8, 2, 1
'''),
    ("code", LOAD_PAIRS),
    ("code", r'''
import numpy as np
from amazon_reviews.pairs import to_examples
from amazon_reviews.seq2seq import CharVocab, encode_inputs, encode_targets

def examples(split, both=True):
    ex = to_examples(pairs[split], both_directions=both)
    fits = (ex["input"].str.len() <= MAX_LEN) & (ex["output"].str.len() <= MAX_LEN)
    return ex[fits].reset_index(drop=True), int((~fits).sum())

train_ex, dropped = examples("train")
val_ex, _ = examples("validation")
test_ex, _ = examples("test")
vocab = CharVocab.build(pd.concat([train_ex["input"], train_ex["output"]]), MIN_COUNT)
print(f"train {len(train_ex):,} (dropped {dropped} over {MAX_LEN} chars), val {len(val_ex):,}, "
      f"test {len(test_ex):,}, vocabulary {len(vocab)} symbols")

def arrays(ex):
    enc = encode_inputs(vocab, ex["input"].tolist(), ex["target_label"], MAX_LEN)
    dec_in, dec_out, mask = encode_targets(vocab, ex["output"].tolist(), MAX_LEN)
    return enc, dec_in, dec_out, mask
tr, va, te = arrays(train_ex), arrays(val_ex), arrays(test_ex)
'''),
    ("code", r'''
import keras
from amazon_reviews.seq2seq import build_model
keras.utils.set_random_seed(42)
model = build_model(len(vocab), latent=LATENT, lr=LR)
model.summary()
start = time.time()
hist = model.fit([tr[0], tr[1]], tr[2], sample_weight=tr[3], batch_size=BATCH, epochs=EPOCHS,
                 validation_data=([va[0], va[1]], va[2], va[3]),
                 callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                                          restore_best_weights=True)],
                 verbose=2)
train_minutes = (time.time() - start) / 60
history = {k: [float(x) for x in v] for k, v in hist.history.items()}
best_epoch = int(np.argmin(history["val_loss"])) + 1
print(f"{train_minutes:.1f} min, best epoch {best_epoch}")
'''),
    ("md", "## Perplexity on held-out targets (teacher forcing, per character incl. end symbol)"),
    ("code", r'''
from amazon_reviews.perplexity import summary
def char_nll(arr, batch=256):
    enc, dec_in, dec_out, mask = arr
    total, units = 0.0, 0
    for b in range(0, len(enc), batch):
        probs = model.predict([enc[b:b + batch], dec_in[b:b + batch]], verbose=0)
        p = np.take_along_axis(probs, dec_out[b:b + batch][..., None], axis=-1)[..., 0]
        m = mask[b:b + batch] > 0
        total += float(-np.log(np.clip(p[m], 1e-12, 1.0)).sum())
        units += int(m.sum())
    return total, units
results = {}
for name, ex, arr in [("test_all", test_ex, te)]:
    total, units = char_nll(arr)
    results[name] = summary(total, units, units, "character")
fwd = test_ex["direction"] == "forward"
fwd_arr = tuple(a[fwd.to_numpy()] for a in te)
total, units = char_nll(fwd_arr)
results["test_forward"] = summary(total, units, units, "character")
print(json.dumps(results, indent=1))
'''),
    ("md", "## Greedy generations on the held-out real reviews"),
    ("code", r'''
from amazon_reviews.seq2seq import NumpyCharSeq2Seq, save_artifacts
config = {"max_len": MAX_LEN, "latent": LATENT, "batch": BATCH, "lr": LR, "min_count": MIN_COUNT,
          "epochs_max": EPOCHS, "patience": PATIENCE}
art = save_artifacts(model, vocab, config, WORK / "char_repo")
import shutil
(art / "data_report").mkdir(exist_ok=True)  # public copy of the pair statistics
for f in ["pairs.json", "spike_s1.json"]:
    if (PAIRS_DIR / f).exists():
        shutil.copy(PAIRS_DIR / f, art / "data_report" / f)
np_model = NumpyCharSeq2Seq.load(art)
src = test_ex[fwd].reset_index(drop=True)
start = time.time()
gens = []
for b in range(0, len(src), 256):
    part = src.iloc[b:b + 256]
    gens += np_model.generate(part["input"].tolist(), part["target_label"].tolist())
gen_seconds = time.time() - start
generations = pd.DataFrame({"id": src["id"], "source": src["input"], "reference": src["output"],
                            "target_label": src["target_label"], "generated": gens})
generations.to_json(art / "generations_test.jsonl", orient="records", lines=True,
                    force_ascii=False)
print(generations.head(6)[["source", "generated"]].to_string())
'''),
    ("code", r'''
report = {"model": "char-seq2seq (LSTM encoder-decoder)", "config": config,
          "vocabulary_size": len(vocab), "parameters": int(model.count_params()),
          "train_examples": len(train_ex), "validation_examples": len(val_ex),
          "test_examples": len(test_ex), "dropped_over_max_len": dropped,
          "epochs_run": len(history["loss"]), "best_epoch": best_epoch,
          "best_val_loss": float(min(history["val_loss"])), "train_minutes": train_minutes,
          "history": history, "perplexity": results,
          "generation_seconds": gen_seconds, "generated_test": len(generations), "smoke": SMOKE}
(art / "char_seq2seq.json").write_text(json.dumps(report, indent=2))
(art / "README.md").write_text("""---
license: apache-2.0
language: en
tags: [text2text-generation, sentiment-transfer, seq2seq, character-level]
---
# Character-level seq2seq for review polarity inversion

LSTM encoder-decoder over one-hot characters (latent 512, max 300 characters), trained with
teacher forcing on synthetic Amazon review pairs in both directions. The first input symbol
selects the direction (to negative / to positive). Greedy argmax decoding.

Files: `model.weights.h5` (Keras), `weights.npz` (NumPy inference), `vocab.json`, `config.json`,
metrics in `char_seq2seq.json`, test generations in `generations_test.jsonl`.
""", encoding="utf-8")
env.push_folder(art, env.REPOS["char"], TOKEN, message="Character seq2seq")
print(json.dumps({k: v for k, v in report.items() if k not in ("history", "config")}, indent=1))
'''),
]

# ----------------------------------------------------------------------------- notebook 03
NB3 = [
    ("md", """# 03 - Fine-tuned flan-t5 (polarity inversion) and evaluation of both generators

Fine-tunes `google/flan-t5-base` (248 M parameters) on the synthetic pairs in both directions
(`to_positive:` / `to_negative:` prefixes), measures its perplexity on held-out targets, and
evaluates both generators and a copy baseline: transfer accuracy (two judges), BLEU against the
source and the reference, and GPT-2 perplexity of the outputs.

**Kaggle settings**: Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached,
input `amazon-review-bundle`. Run notebooks 01 and 02 first.
Run with *Save Version -> Save & Run All (Commit)*."""),
    ("code", SETUP),
    ("code", GPU_INFO),
    ("code", r'''
env.pip_if_missing("sacrebleu", "sacrebleu>=2.3")
env.pip_if_missing("accelerate", "accelerate>=1.1")
BASE_MODEL, MAX_LEN, LR, BATCH_PER_DEVICE, EPOCHS, PATIENCE = "google/flan-t5-base", 192, 3e-4, 16, 4, 2
NUM_BEAMS, GPT2 = 4, "gpt2"
if SMOKE:
    BASE_MODEL, BATCH_PER_DEVICE, EPOCHS, GPT2 = "google/flan-t5-small", 4, 1, "distilgpt2"
REPO = env.t5_repo(BASE_MODEL)
print("fine-tuned model repo:", REPO)
'''),
    ("code", LOAD_PAIRS),
    ("code", r'''
import torch
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments)
from amazon_reviews.pairs import to_examples, with_prefix
torch.manual_seed(42)
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)  # fp32: T5 overflows in fp16

class PairData(torch.utils.data.Dataset):
    def __init__(self, ex):
        self.x = [with_prefix(t, y) for t, y in zip(ex["input"], ex["target_label"])]
        self.y = ex["output"].tolist()
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        item = tok(self.x[i], max_length=MAX_LEN, truncation=True)
        item["labels"] = tok(text_target=self.y[i], max_length=MAX_LEN, truncation=True)["input_ids"]
        return item

train_ex, val_ex = to_examples(pairs["train"]), to_examples(pairs["validation"])
test_all = to_examples(pairs["test"])
print(f"train {len(train_ex):,} | validation {len(val_ex):,} | test {len(test_all):,}")
'''),
    ("code", r'''
import math
n_dev = max(torch.cuda.device_count(), 1)
total_steps = math.ceil(len(train_ex) / (BATCH_PER_DEVICE * n_dev)) * EPOCHS
WARMUP_STEPS = int(0.03 * total_steps)  # 3 % warm-up (integer steps work in every version)
args = Seq2SeqTrainingArguments(
    output_dir=str(WORK / "t5_runs"), per_device_train_batch_size=BATCH_PER_DEVICE,
    per_device_eval_batch_size=BATCH_PER_DEVICE * 2, learning_rate=LR, num_train_epochs=EPOCHS,
    weight_decay=0.01, warmup_steps=WARMUP_STEPS, lr_scheduler_type="linear", eval_strategy="epoch",
    save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
    metric_for_best_model="eval_loss", greater_is_better=False, logging_steps=50,
    report_to="none", seed=42, fp16=False,
    dataloader_num_workers=0 if os.name == "nt" else 2,  # Windows cannot fork notebook classes
    max_steps=6 if SMOKE else -1)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=PairData(train_ex),
                         eval_dataset=PairData(val_ex), processing_class=tok,
                         data_collator=DataCollatorForSeq2Seq(tok, model=model),
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE)])
start = time.time()
train_out = trainer.train()
train_minutes = (time.time() - start) / 60
log = [r for r in trainer.state.log_history if "eval_loss" in r]
print(f"{train_minutes:.1f} min;", [(round(r["epoch"], 2), round(r["eval_loss"], 4)) for r in log])
model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
out_dir = WORK / "t5_repo"
model.save_pretrained(out_dir, safe_serialization=True)
tok.save_pretrained(out_dir)
'''),
    ("md", "## Perplexity of the fine-tuned model on held-out targets (teacher forcing)"),
    ("code", r'''
from amazon_reviews.perplexity import seq2seq_target_nll
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()
ppl = {}
for name, ex in [("test_all", test_all), ("test_forward", test_all[test_all["direction"] == "forward"])]:
    ppl[name] = seq2seq_target_nll([with_prefix(t, y) for t, y in zip(ex["input"], ex["target_label"])],
                                   ex["output"].tolist(), model, tok, device, 32, MAX_LEN)
print(json.dumps(ppl, indent=1))
'''),
    ("md", "## Generations on the held-out real reviews (beam search)"),
    ("code", r'''
src = test_all[test_all["direction"] == "forward"].reset_index(drop=True)
gens, start = [], time.time()
for b in range(0, len(src), 32):
    part = src.iloc[b:b + 32]
    enc = tok([with_prefix(t, y) for t, y in zip(part["input"], part["target_label"])],
              return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_LEN, num_beams=NUM_BEAMS,
                             no_repeat_ngram_size=3, early_stopping=True)
    gens += tok.batch_decode(out, skip_special_tokens=True)
gen_seconds = time.time() - start
t5_gens = pd.DataFrame({"id": src["id"], "source": src["input"], "reference": src["output"],
                        "target_label": src["target_label"], "generated": [g.strip() for g in gens]})
t5_gens.to_json(out_dir / "generations_test.jsonl", orient="records", lines=True, force_ascii=False)
print(t5_gens.head(6)[["source", "generated"]].to_string())
'''),
    ("md", "## Evaluation of both generators and the copy baseline"),
    ("code", r'''
import numpy as np
from amazon_reviews.judges import load_judges
from amazon_reviews.perplexity import bleu, causal_lm_nll, transfer_accuracy
tfidf_proba, dnn_proba = load_judges(MODELS_DIR)

def char_generations():
    local = WORK / "char_repo" / "generations_test.jsonl"
    if local.exists():
        return pd.read_json(local, lines=True, dtype=False)
    try:
        from huggingface_hub import hf_hub_download
        return pd.read_json(hf_hub_download(env.REPOS["char"], "generations_test.jsonl",
                                            token=TOKEN), lines=True, dtype=False)
    except Exception as exc:
        print("character model generations not available:", type(exc).__name__)
        return None

systems = {"copy_baseline": t5_gens.assign(generated=t5_gens["source"]), "flan_t5": t5_gens}
char = char_generations()
if char is not None:
    systems["char_seq2seq"] = char
gpt2_tok = AutoTokenizer.from_pretrained(GPT2)
from transformers import AutoModelForCausalLM
gpt2 = AutoModelForCausalLM.from_pretrained(GPT2).to(device)
evaluation = {"n_test_sources": len(t5_gens), "judges": ["tfidf_logreg", "review_dnn"],
              "gpt2_model": GPT2, "systems": {}}
for name, g in systems.items():
    outs = [o if o else " " for o in g["generated"].tolist()]
    row = {"n": len(g),
           "transfer_accuracy_tfidf": transfer_accuracy(tfidf_proba, outs, g["target_label"]),
           "bleu_vs_source": bleu(outs, g["source"].tolist()),
           "bleu_vs_reference": bleu(outs, g["reference"].tolist()),
           "gpt2": causal_lm_nll(outs, gpt2, gpt2_tok, device),
           "empty_outputs": int((g["generated"].str.len() == 0).sum())}
    if dnn_proba is not None:
        row["transfer_accuracy_dnn"] = transfer_accuracy(dnn_proba, outs, g["target_label"])
    for y, direction in [(1, "to_positive"), (0, "to_negative")]:
        sel = g["target_label"] == y
        row[f"transfer_accuracy_tfidf_{direction}"] = transfer_accuracy(
            tfidf_proba, [outs[i] for i in np.flatnonzero(sel)], g.loc[sel, "target_label"])
    evaluation["systems"][name] = row
evaluation["references"] = {
    "human_sources_gpt2": causal_lm_nll(t5_gens["source"].tolist(), gpt2, gpt2_tok, device),
    "synthetic_references_gpt2": causal_lm_nll(t5_gens["reference"].tolist(), gpt2, gpt2_tok, device)}
examples = {}
for name in [n for n in ("flan_t5", "char_seq2seq") if n in systems]:
    g = systems[name]
    examples[name] = {d: g[g["target_label"] == y].head(5)[["source", "generated", "reference"]]
                      .to_dict("records") for y, d in [(1, "to_positive"), (0, "to_negative")]}
evaluation["examples"] = examples
print(json.dumps({n: {k: (round(v, 4) if isinstance(v, float) else v.get("perplexity") if isinstance(v, dict) else v)
                      for k, v in r.items()} for n, r in evaluation["systems"].items()}, indent=1))
'''),
    ("code", r'''
import numpy as np
report = {"base_model": BASE_MODEL, "max_len": MAX_LEN, "lr": LR,
          "batch_per_device": BATCH_PER_DEVICE, "gpus": torch.cuda.device_count(),
          "epochs_max": EPOCHS, "patience": PATIENCE, "num_beams": NUM_BEAMS,
          "train_examples": len(train_ex), "validation_examples": len(val_ex),
          "eval_history": log, "best_eval_loss": min(r["eval_loss"] for r in log) if log else None,
          "epochs_run": log[-1]["epoch"] if log else None, "train_minutes": train_minutes,
          "parameters": int(sum(p.numel() for p in model.parameters())),
          "perplexity": ppl, "generation_seconds": gen_seconds, "smoke": SMOKE}
(out_dir / "flan_t5.json").write_text(json.dumps(report, indent=2))
(out_dir / "generators_eval.json").write_text(json.dumps(evaluation, indent=2, ensure_ascii=False))
(out_dir / "README.md").write_text(f"""---
license: apache-2.0
language: en
base_model: {BASE_MODEL}
tags: [text2text-generation, sentiment-transfer, amazon-reviews]
---
# {BASE_MODEL.split('/')[-1]} fine-tuned to invert Amazon review polarity

Input: `to_positive: <review>` or `to_negative: <review>` (cleaned, lowercase text). Output: the
review rewritten with the requested polarity. Trained on synthetic parallel pairs built from
the Amazon Review Polarity training split, in both directions.

Metrics: `flan_t5.json` (training, perplexity) and `generators_eval.json` (transfer accuracy
with two classifiers, BLEU, GPT-2 perplexity, examples, comparison with the character model).
""", encoding="utf-8")
env.push_folder(out_dir, REPO, TOKEN, message="Fine-tuned model and evaluation")
'''),
]


def build(cells, path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                  "language": "python"},
                   "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(src.strip()) if kind == "md"
                else nbf.v4.new_code_cell(src.strip()) for kind, src in cells]
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    build(NB1, ROOT / "notebooks/01_synthetic_pairs.ipynb")
    build(NB2, ROOT / "notebooks/02_char_seq2seq.ipynb")
    build(NB3, ROOT / "notebooks/03_flan_t5_finetune.ipynb")
