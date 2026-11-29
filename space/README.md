---
title: Amazon Review Polarity API
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Review polarity and polarity-inverted rewriting
---

# Amazon Review Polarity API

Natural Language Processing, Unit III integrative project (Universidad Politécnica de Yucatán,
Data Engineering, 9th Quarter, Group B).

Polarity: `0` = negative, `1` = positive. Input text: 1 to 2,000 characters.

## Gradio API (always available)

```bash
# polarity
curl -s -X POST https://abelcetina-amazon-review-api.hf.space/gradio_api/call/polarity \
  -H "Content-Type: application/json" -d '{"data": ["great product, works perfectly"]}'
# -> {"event_id": "..."}; then read the result:
curl -s https://abelcetina-amazon-review-api.hf.space/gradio_api/call/polarity/<event_id>

# generate (second value: "t5" = fine-tuned model, "char" = character seq2seq)
curl -s -X POST https://abelcetina-amazon-review-api.hf.space/gradio_api/call/generate \
  -H "Content-Type: application/json" -d '{"data": ["the zipper broke after two days", "t5"]}'
```

```python
from gradio_client import Client
client = Client("abelcetina/amazon-review-api")
client.predict("great product, works perfectly", api_name="/polarity")
client.predict("the zipper broke after two days", "t5", api_name="/generate")
```

## REST routes

```bash
curl -s -X POST https://abelcetina-amazon-review-api.hf.space/polarity \
  -H "Content-Type: application/json" -d '{"text": "great product, works perfectly"}'
curl -s -X POST https://abelcetina-amazon-review-api.hf.space/generate \
  -H "Content-Type: application/json" -d '{"text": "the zipper broke after two days", "model": "t5"}'
curl -s https://abelcetina-amazon-review-api.hf.space/health
```

`polarity` returns `{"polarity", "label", "confidence", "model", "request_id"}`. `generate`
returns the detected `polarity`, `label` and `confidence`, the `target_polarity`, the
`generated_text`, the polarity of the generated text and the `request_id`.

Limits: 30 `polarity` and 10 `generate` calls per minute per client, one generation at a time
with a short queue (busy error when full), 8 KB request bodies. GPU time on ZeroGPU counts
against the caller's daily Hugging Face quota; when the quota is used up, flan-t5 runs on the
Space CPU instead of failing.

## Models and code

Models (loaded from pinned revisions in `models.json`):
[classifiers](https://huggingface.co/abelcetina/amazon-review-classifiers),
[character seq2seq](https://huggingface.co/abelcetina/amazon-review-char-seq2seq),
[fine-tuned flan-t5-base](https://huggingface.co/abelcetina/flan-t5-base-amazon-polarity-flip).
Source code: https://github.com/ezraidenn/amazon-review-polarity
