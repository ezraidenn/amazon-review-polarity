import math

import numpy as np

from amazon_reviews.perplexity import bits_per_char, bleu, perplexity, summary, transfer_accuracy


def test_perplexity_and_bits():
    assert math.isclose(perplexity(10 * math.log(4), 10), 4.0)
    assert math.isclose(bits_per_char(8 * math.log(2), 4), 2.0)
    s = summary(6 * math.log(2), 3, 6, "char")
    assert math.isclose(s["perplexity"], 4.0) and math.isclose(s["bits_per_char"], 1.0)


def test_transfer_accuracy_and_bleu():
    proba = lambda texts: np.array([0.9 if "good" in t else 0.1 for t in texts])  # noqa: E731
    assert transfer_accuracy(proba, ["good", "bad", "good"], [1, 1, 1]) == 2 / 3
    assert bleu(["the cat sat on the mat"], ["the cat sat on the mat"]) > 99
