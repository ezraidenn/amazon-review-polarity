import numpy as np

from amazon_reviews.seq2seq import (END, PAD, START, TO_POS, CharVocab, NumpyCharSeq2Seq,
                                    build_model, encode_inputs, encode_targets, save_artifacts)


def test_vocab_and_encoding():
    vocab = CharVocab.build(["abc", "abd"], min_count=1)
    assert vocab.ids("abz")[-1] == 1  # unknown
    enc = encode_inputs(vocab, ["ab"], [1], max_len=4)
    assert enc.tolist() == [[PAD, PAD, TO_POS] + vocab.ids("ab")]
    dec_in, dec_out, mask = encode_targets(vocab, ["ab"], max_len=4)
    assert dec_in[0, 0] == START and dec_out[0, 2] == END and mask.sum() == 3
    assert vocab.decode(dec_out[0]) == "ab"
    assert CharVocab.from_json(vocab.to_json()).itos == vocab.itos


def test_numpy_inference_matches_keras(tmp_path):
    texts = ["good one", "bad one", "fine"]
    vocab = CharVocab.build(texts, min_count=1)
    model = build_model(len(vocab), latent=16)
    enc = encode_inputs(vocab, texts, [1, 0, 1], max_len=10)
    dec_in, dec_out, mask = encode_targets(vocab, texts[::-1], max_len=10)
    model.fit([enc, dec_in], dec_out, sample_weight=mask, epochs=2, verbose=0)
    keras_probs = np.asarray(model.predict([enc, dec_in], verbose=0))
    d = save_artifacts(model, vocab, {"max_len": 10, "latent": 16}, tmp_path / "char")
    np_model = NumpyCharSeq2Seq.load(d)
    np.testing.assert_allclose(np_model.teacher_forced_probs(enc, dec_in), keras_probs,
                               atol=1e-4)
    outs = np_model.generate(texts, [1, 0, 1])
    assert len(outs) == 3 and all(isinstance(o, str) and len(o) <= 10 for o in outs)
