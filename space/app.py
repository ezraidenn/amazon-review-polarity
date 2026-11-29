"""Amazon Review Polarity API - Hugging Face Space (Gradio SDK on ZeroGPU hardware).

Gradio API endpoints `polarity` and `generate` (UI at `/`, clients via gradio_client or
`/gradio_api/call/<name>`), plus REST routes `POST /polarity`, `POST /generate`, `GET /health`.
Models are downloaded from pinned Hub revisions listed in models.json.
"""
import logging
import os
import sys
from pathlib import Path

import spaces  # imported before torch so ZeroGPU can manage CUDA

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from amazon_reviews.portable import PortableTfidfLogReg  # noqa: E402
from amazon_reviews.seq2seq import NumpyCharSeq2Seq  # noqa: E402
from amazon_reviews.serving import ReviewService, load_manifest, resolve  # noqa: E402
from amazon_reviews.webapp import create_app  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
MAX_NEW_TOKENS = 192
NUM_BEAMS = int(os.environ.get("NUM_BEAMS", "4"))

manifest = load_manifest(os.environ.get("MODELS_MANIFEST", HERE / "models.json"))
classifier = PortableTfidfLogReg.load(resolve(manifest["classifier"]))
char_model = NumpyCharSeq2Seq.load(resolve(manifest["char"])) if "char" in manifest else None

tokenizer = t5 = None
if "t5" in manifest:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    t5_dir = resolve(manifest["t5"])
    tokenizer = AutoTokenizer.from_pretrained(t5_dir)
    t5 = AutoModelForSeq2SeqLM.from_pretrained(t5_dir).eval()
    t5.to("cuda" if torch.cuda.is_available() else "cpu")  # ZeroGPU: placed at start-up


def _beam_search(model, inputs: list[str]) -> list[str]:
    enc = tokenizer(inputs, return_tensors="pt", padding=True, truncation=True,
                    max_length=MAX_NEW_TOKENS).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, num_beams=NUM_BEAMS,
                             no_repeat_ngram_size=3, early_stopping=True)
    return tokenizer.batch_decode(out, skip_special_tokens=True)


@spaces.GPU(duration=20)
def t5_generate_gpu(inputs: list[str]) -> list[str]:
    """Beam-search generation with the fine-tuned model (runs on a ZeroGPU slice)."""
    return _beam_search(t5, inputs)


_t5_cpu = None


def t5_generate(inputs: list[str]) -> list[str]:
    """GPU first; when ZeroGPU refuses the call (visitor quota exhausted or no GPU free),
    the same weights run on the Space CPU (about 1.5 s per review) instead of failing."""
    global _t5_cpu
    try:
        return t5_generate_gpu(inputs)
    except Exception as exc:  # spaces raises its own quota / scheduling errors
        logging.warning("ZeroGPU unavailable (%s); generating on CPU", type(exc).__name__)
        if _t5_cpu is None:
            _t5_cpu = AutoModelForSeq2SeqLM.from_pretrained(t5_dir).eval().to("cpu")
        return _beam_search(_t5_cpu, inputs)


service = ReviewService(classifier=classifier, t5_generate=t5_generate if t5 is not None else None,
                        char_model=char_model,
                        t5_name=manifest.get("t5", {}).get("name", "flan-t5"))
info = {"revisions": {k: v.get("revision", "local") for k, v in manifest.items()
                      if isinstance(v, dict)}}
app = create_app(service, info=info)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
