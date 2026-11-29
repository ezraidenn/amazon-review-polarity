"""Perplexity, bits per character, transfer accuracy and BLEU for the polarity generators.

Perplexity is exp(mean negative log-likelihood) over the predicted units (characters for the
character model, subword tokens for the fine-tuned model and GPT-2). Bits per character divide
the total NLL in bits by the number of characters of the scored texts, so models with different
units can be compared.
"""
import math
from collections.abc import Callable
from typing import Iterable

import numpy as np


def perplexity(total_nll: float, n_units: int) -> float:
    """exp(mean NLL in nats per unit)."""
    return float(math.exp(total_nll / max(n_units, 1)))


def bits_per_char(total_nll: float, n_chars: int) -> float:
    """Total NLL (nats) converted to bits and divided by the number of characters."""
    return float(total_nll / math.log(2) / max(n_chars, 1))


def summary(total_nll: float, n_units: int, n_chars: int, unit: str) -> dict:
    return {"unit": unit, "n_units": int(n_units), "n_chars": int(n_chars),
            "total_nll_nats": float(total_nll),
            "mean_nll_nats": float(total_nll / max(n_units, 1)),
            "perplexity": perplexity(total_nll, n_units),
            "bits_per_char": bits_per_char(total_nll, n_chars)}


def causal_lm_nll(texts: list[str], model, tokenizer, device: str = "cpu",
                  batch_size: int = 16, max_length: int = 256) -> dict:
    """Corpus perplexity of `texts` under a causal LM (e.g. GPT-2). The BOS/EOS token is
    prepended so the first word is scored too."""
    import torch
    bos = tokenizer.bos_token or tokenizer.eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    total, units, chars = 0.0, 0, 0
    model.eval()
    for b in range(0, len(texts), batch_size):
        batch = [t for t in texts[b:b + batch_size]]
        enc = tokenizer([bos + t for t in batch], return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length).to(device)
        with torch.no_grad():
            logits = model(**enc).logits[:, :-1].float()
        target = enc["input_ids"][:, 1:]
        mask = enc["attention_mask"][:, 1:].bool()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), target,
                                                reduction="none")
        total += float(nll[mask].sum())
        units += int(mask.sum())
        chars += sum(len(t) for t in batch)
    return summary(total, units, chars, "gpt2_token")


def seq2seq_target_nll(inputs: list[str], targets: list[str], model, tokenizer,
                       device: str = "cpu", batch_size: int = 16,
                       max_length: int = 192) -> dict:
    """Teacher-forced NLL of the reference targets under an encoder-decoder model (T5/BART)."""
    import torch
    total, units, chars = 0.0, 0, 0
    model.eval()
    for b in range(0, len(inputs), batch_size):
        x = tokenizer(inputs[b:b + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_length).to(device)
        y = tokenizer(text_target=targets[b:b + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_length)["input_ids"].to(device)
        labels = y.masked_fill(y == tokenizer.pad_token_id, -100)
        with torch.no_grad():
            logits = model(**x, labels=labels).logits.float()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels,
                                                ignore_index=-100, reduction="sum")
        total += float(nll)
        units += int((labels != -100).sum())
        chars += sum(len(t) for t in targets[b:b + batch_size])
    return summary(total, units, chars, "subword_token")


def transfer_accuracy(proba: Callable[[list[str]], np.ndarray], texts: list[str],
                      target_labels: Iterable[int]) -> float:
    """Share of texts that the judge classifies as the target polarity."""
    y = np.asarray(list(target_labels))
    pred = (np.asarray(proba(texts)) >= 0.5).astype(int)
    return float((pred == y).mean()) if len(y) else float("nan")


def bleu(hypotheses: list[str], references: list[str]) -> float:
    """Corpus BLEU (sacreBLEU, default 13a tokenisation)."""
    import sacrebleu
    return float(sacrebleu.corpus_bleu(hypotheses, [references]).score)
