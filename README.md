# Amazon Review System and Generator

Integrative project for **Natural Language Processing (Unit III)**, Data Engineering, 9th Quarter,
Group B, Universidad Politécnica de Yucatán. Professor: Msc. Mario A. Campos S.

The project classifies the polarity of Amazon product reviews and rewrites a review with the
opposite polarity (positive to negative and negative to positive):

| Component | Approach |
|---|---|
| Classifier 1 | TF-IDF (word 1-2-grams) + Logistic Regression, `TfidfLogRegClassifier` |
| Classifier 2 | Keras deep neural network built by the `ReviewDNN` model class |
| Generator 1 | Character-level encoder-decoder (sequence to sequence, Keras LSTM) |
| Generator 2 | Fine-tuned pretrained sequence-to-sequence model (< 1 B parameters) |
| API | `polarity` and `generate` endpoints |

Dataset: [Amazon Review Polarity](https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews)
(Zhang, Zhao and LeCun, 2015): 3.6 million training and 400 thousand test reviews with a title,
a body and a label (1 = negative, 2 = positive in the original files; 0 = negative and 1 = positive
in this project and in the API).

## Links

| What | Where |
|---|---|
| API base URL | https://abelcetina-amazon-review-api.hf.space |
| Space page (demo) | https://huggingface.co/spaces/abelcetina/amazon-review-api |
| Source code | https://github.com/ezraidenn/amazon-review-polarity |
| Classifiers | https://huggingface.co/abelcetina/amazon-review-classifiers |
| Character seq2seq | https://huggingface.co/abelcetina/amazon-review-char-seq2seq |
| Fine-tuned flan-t5-base | https://huggingface.co/abelcetina/flan-t5-base-amazon-polarity-flip |
| Synthetic pairs (private) | https://huggingface.co/datasets/abelcetina/amazon-review-polarity-pairs |

## Status

- [x] Data download and profile (`results/data_profile.json`)
- [x] Both classifiers with 5-fold stratified cross-validation and test reports
  (`results/classifiers.json`), exported as portable files (`results/export_check.json`)
- [x] Kaggle GPU runs: synthetic pairs, character seq2seq, flan-t5 fine-tune and evaluation
  (`results/pairs.json`, `spike_s1.json`, `char_seq2seq.json`, `flan_t5.json`,
  `generators_eval.json`); models on the Hub, pinned in `space/models.json`
- [x] Space app smoke-tested locally against the published models (`results/api_smoke_local.json`)
- [x] Report (`report/main.pdf`)
- [x] Space `abelcetina/amazon-review-api` deployed and smoke-tested online (`results/api_smoke_space.json`)

## Results

| Model | Metric | Value |
|---|---|---|
| TF-IDF + LogReg | 5-fold CV accuracy (200 k) / test accuracy (400 k) | 0.9272 ± 0.0026 / 0.9380 |
| DNN (CNN) | 5-fold CV accuracy (200 k) / test accuracy (400 k) | 0.9116 ± 0.0013 / 0.9342 |
| Synthetic pairs | kept / generated (keep rate); pos→neg / neg→pos | 8,492 / 30,000 (28.3 %); 6,010 / 2,482 |
| Char seq2seq | test perplexity per char (bits per char) | 3.55 (1.83) |
| Char seq2seq | transfer accuracy TF-IDF / DNN; BLEU vs source | 72.8 % / 71.2 %; 1.9 (collapses to 9 generic outputs) |
| flan-t5-base | test perplexity per token (bits per char) | 4.51 (0.55) |
| flan-t5-base | transfer accuracy TF-IDF / DNN; BLEU vs source | 92.5 % / 95.1 %; 57.1 |
| flan-t5-base | transfer accuracy neg→pos / pos→neg (TF-IDF) | 80.8 % / 97.4 % |
| Copy baseline | transfer accuracy TF-IDF / DNN | 3.3 % / 2.6 % |

Generator metrics are on 428 held-out real reviews (368 for the character model, 300-character
limit). The flan-t5 validation loss logged by the trainer (best 3.091) is twice the true
per-token NLL because of how the Transformers trainer rescales the loss on two GPUs
(`DataParallel`); the report explains the check. All perplexities above come from
`amazon_reviews.perplexity`.

The notebooks in `notebooks/` are the generated, unexecuted versions; the executed versions
with their outputs are the Kaggle runs, and their metrics are in `results/`.

## How it works

| Step | Where | Output |
|---|---|---|
| Classifiers (CV on 200 k, final fit on 1 M, test on 400 k) | local CPU | `results/classifiers.json` |
| Synthetic pairs: 30 k real reviews rewritten with the opposite sentiment by Qwen2.5-1.5B-Instruct (300-review comparison with Phi-3.5-mini-instruct), filtered by format, length ratio, word overlap and both classifiers | `notebooks/01_synthetic_pairs.ipynb` on Kaggle (2 x T4) | `abelcetina/amazon-review-polarity-pairs` (private), `abelcetina/amazon-review-classifiers` |
| Character-level LSTM encoder-decoder (one-hot, latent 512, 300 characters, greedy decoding) | `notebooks/02_char_seq2seq.ipynb` | `abelcetina/amazon-review-char-seq2seq` |
| flan-t5-base fine-tune (`to_positive:` / `to_negative:`), perplexities, evaluation of both generators | `notebooks/03_flan_t5_finetune.ipynb` | `abelcetina/flan-t5-base-amazon-polarity-flip` |
| Public API | Hugging Face Space, Gradio SDK on ZeroGPU (`space/`) | `abelcetina/amazon-review-api` |

## How to run

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/) (or pip).

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements.txt   # Linux/macOS: .venv/bin/python

# 1. download the dataset (no Kaggle credentials needed for this public dataset)
.venv/Scripts/python.exe -c "import kagglehub; kagglehub.dataset_download('kritanjalijain/amazon-reviews', output_dir='data/raw/kaggle')"

# 2. profile the data and cache cleaned parquet files
.venv/Scripts/python.exe scripts/profile_data.py

# 3. cross-validate, train and evaluate both classifiers
.venv/Scripts/python.exe scripts/train_classifiers.py

# 4. export the classifiers as portable files and build the Kaggle input bundle
.venv/Scripts/python.exe scripts/export_classifiers.py
.venv/Scripts/python.exe scripts/make_kaggle_bundle.py        # dist/amazon-review-bundle.zip

# 5. notebooks (regenerate, then a tiny local CPU run without Hub pushes)
.venv/Scripts/python.exe scripts/build_notebooks.py
.venv/Scripts/python.exe scripts/smoke_notebooks.py

# tests
.venv/Scripts/python.exe -m pytest -q
```

`train_classifiers.py` options: `--cv-n` (stratified sample used for 5-fold cross-validation),
`--final-n` (training sample for the final models, `0` = all clean training rows), `--test-n`
(`0` = full official test split), `--encoder cnn|bigru`.

Before training, training reviews that also appear verbatim in the test split are removed, and
exact duplicates inside the training split are dropped.

### Kaggle runs

Upload `dist/amazon-review-bundle.zip` as a private Kaggle dataset named `amazon-review-bundle`.
Import each notebook, set *GPU T4 x2* and *Internet on*, add the secret `HF_TOKEN` (a Hugging Face
write token; it stays in Kaggle's secret store) and attach it, add the inputs
(`kritanjalijain/amazon-reviews` for notebook 01, `amazon-review-bundle` for all three) and run
*Save & Run All*, in order 01, 02, 03. Expected session times: about 1.5-2.5 h, 1 h and 2 h.
Afterwards:

```bash
.venv/Scripts/python.exe scripts/fetch_results.py     # metrics JSONs into results/
.venv/Scripts/python.exe scripts/pin_revisions.py     # commit hashes into space/models.json
.venv/Scripts/python.exe scripts/build_space.py       # copies the serving modules into space/
```

### API

The Space `abelcetina/amazon-review-api` (Gradio SDK, ZeroGPU hardware) serves:

- Gradio API endpoints `polarity` and `generate` (with `gradio_client` or
  `POST /gradio_api/call/<name>` followed by `GET /gradio_api/call/<name>/<event_id>`);
- REST routes `POST /polarity` (`{"text": "..."}`), `POST /generate`
  (`{"text": "...", "model": "t5" | "char"}`) and `GET /health`.

`polarity` returns `{"polarity": 0|1, "label", "confidence", "model", "request_id"}`;
`generate` returns the detected polarity and confidence, the `target_polarity`, the
`generated_text`, the polarity of the generated text and the `request_id`. Inputs are limited to
1-2,000 characters and 8 KB bodies; rate limits are 30 `polarity` and 10 `generate` calls per
minute per client, with a short generation queue (busy error when full). Models are downloaded
from the commit hashes in `space/models.json`. flan-t5 runs on a ZeroGPU slice; when ZeroGPU
refuses the call (for example, an anonymous caller's daily GPU quota is used up), the same
weights run on the Space CPU, so `generate` keeps answering (under 1 s per review in the
deployed smoke test).

REST:

```bash
curl -X POST https://abelcetina-amazon-review-api.hf.space/polarity \
     -H "Content-Type: application/json" -d '{"text": "waste of money. the zipper broke after two days."}'

curl -X POST https://abelcetina-amazon-review-api.hf.space/generate \
     -H "Content-Type: application/json" \
     -d '{"text": "great blender. it crushes ice in seconds, easy to clean.", "model": "t5"}'

curl https://abelcetina-amazon-review-api.hf.space/health
```

Gradio API (two steps: the POST returns an `event_id`, the GET streams the result):

```bash
curl -X POST https://abelcetina-amazon-review-api.hf.space/gradio_api/call/generate \
     -H "Content-Type: application/json" -d '{"data": ["great blender. it crushes ice in seconds.", "t5"]}'
curl https://abelcetina-amazon-review-api.hf.space/gradio_api/call/generate/<event_id>
```

```python
from gradio_client import Client
client = Client("abelcetina/amazon-review-api")
print(client.predict("waste of money. the zipper broke.", api_name="/polarity"))
print(client.predict("waste of money. the zipper broke.", "t5", api_name="/generate"))
```

Smoke test (online, and locally with the real models: `cd space && python app.py`, port 7860):

```bash
.venv/Scripts/python.exe scripts/smoke_api.py --base-url https://abelcetina-amazon-review-api.hf.space --check-rate-limit
.venv/Scripts/python.exe scripts/smoke_api.py --base-url http://127.0.0.1:7860 --out results/api_smoke_local.json --check-rate-limit
```

Local run on CPU with the published models: all checks pass (health, schema, 422, 413, 429,
both Gradio API names); p50 latency 1.2 ms for `/polarity`, 1.5 s for `/generate` with flan-t5
on CPU and 82 ms with the character model.

## Repository layout

```text
src/amazon_reviews/   cleaning, classifiers, pairs, seq2seq, perplexity, serving
scripts/              command-line entry points that regenerate every result
notebooks/            Kaggle notebooks (GPU runs)
space/                Hugging Face Space (app.py, requirements.txt, README.md, models.json)
report/               LaTeX report
tests/                pytest suite
results/              metrics as JSON (versioned)
data/, models/, dist/ downloaded data, trained artifacts and build outputs (not versioned)
```

## Team

| Member | Role |
|---|---|
| Raúl Cetina | Coordination, Kaggle GPU runs, Hugging Face Hub publishing, API deployment |
| Christopher Quiñones | Classifiers and K-fold evaluation |
| Christian Carreño Carranza | Synthetic parallel pairs and character-level seq2seq |
| Daniel Gómez | flan-t5 fine-tuning and perplexity |
| Eliana Osorio | LaTeX report, experiments and conclusions |
