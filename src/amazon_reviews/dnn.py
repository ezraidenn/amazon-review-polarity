"""Keras deep neural network polarity classifier: a model class that builds the Keras model."""
import json
import time
from pathlib import Path
from typing import Iterable

import keras
import numpy as np
import tensorflow as tf
from keras import layers


class ReviewDNN:
    """Token sequence -> Embedding -> encoder -> Dense -> sigmoid P(positive).

    encoder="cnn"   : parallel Conv1D (kernels 3 and 5) + global max pooling (fast on CPU).
    encoder="bigru" : bidirectional GRU + global max pooling (slower, order-aware).
    The TextVectorization layer is adapted on the training texts only and kept outside the
    trainable graph so tf.data can vectorize in parallel; `export_model` wraps both into a
    single end-to-end model that takes raw strings.
    """

    def __init__(self, vocab_size: int = 30_000, seq_len: int = 200, emb_dim: int = 96,
                 encoder: str = "cnn", filters: int = 128, rnn_units: int = 64,
                 dense_units: int = 64, dropout: float = 0.4, lr: float = 2e-3,
                 seed: int = 42):
        if encoder not in {"cnn", "bigru"}:
            raise ValueError(f"unknown encoder {encoder!r}")
        self.config = {"vocab_size": vocab_size, "seq_len": seq_len, "emb_dim": emb_dim,
                       "encoder": encoder, "filters": filters, "rnn_units": rnn_units,
                       "dense_units": dense_units, "dropout": dropout, "lr": lr, "seed": seed}
        self.vectorizer = layers.TextVectorization(
            max_tokens=vocab_size, output_sequence_length=seq_len, standardize="lower",
            split="whitespace", name="vectorizer")
        self.model: keras.Model | None = None
        self.history: dict[str, list[float]] = {}

    def build(self) -> keras.Model:
        """Build and compile the Keras model on integer token ids."""
        c = self.config
        keras.utils.set_random_seed(c["seed"])
        tokens = keras.Input(shape=(c["seq_len"],), dtype="int64", name="tokens")
        x = layers.Embedding(c["vocab_size"], c["emb_dim"], mask_zero=False,
                             name="embedding")(tokens)
        x = layers.SpatialDropout1D(0.2, name="spatial_dropout")(x)
        if c["encoder"] == "cnn":
            pooled = [layers.GlobalMaxPooling1D(name=f"max_pool_{k}")(
                layers.Conv1D(c["filters"], k, activation="relu", name=f"conv_{k}")(x))
                for k in (3, 5)]
            x = layers.Concatenate(name="concat")(pooled)
        else:
            x = layers.Bidirectional(layers.GRU(c["rnn_units"], return_sequences=True),
                                     name="bigru")(x)
            x = layers.GlobalMaxPooling1D(name="max_pool")(x)
        x = layers.Dropout(c["dropout"], name="dropout")(x)
        x = layers.Dense(c["dense_units"], activation="relu", name="hidden")(x)
        out = layers.Dense(1, activation="sigmoid", name="p_positive")(x)
        model = keras.Model(tokens, out, name=f"review_dnn_{c['encoder']}")
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=c["lr"]),
                      loss="binary_crossentropy",
                      metrics=["accuracy", keras.metrics.AUC(name="auc")])
        self.model = model
        return model

    def _dataset(self, texts, labels=None, batch_size: int = 256, shuffle: bool = False):
        ds = tf.data.Dataset.from_tensor_slices(
            np.asarray(list(texts), dtype=object) if labels is None
            else (np.asarray(list(texts), dtype=object), np.asarray(labels, dtype="float32")))
        if shuffle:
            ds = ds.shuffle(100_000, seed=self.config["seed"], reshuffle_each_iteration=True)
        ds = ds.batch(batch_size)
        if labels is None:
            ds = ds.map(self.vectorizer, num_parallel_calls=tf.data.AUTOTUNE)
        else:
            ds = ds.map(lambda x, y: (self.vectorizer(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)

    def fit(self, texts: Iterable[str], labels: np.ndarray, val_texts=None, val_labels=None,
            epochs: int = 3, batch_size: int = 256, patience: int = 1,
            verbose: int = 0) -> "ReviewDNN":
        """Adapt the vocabulary on `texts`, build, and train (early stopping if validation)."""
        texts = list(texts)
        self.vectorizer.adapt(tf.data.Dataset.from_tensor_slices(
            np.asarray(texts, dtype=object)).batch(2048))
        self.build()
        callbacks, val = [], None
        if val_texts is not None:
            val = self._dataset(val_texts, val_labels, batch_size)
            callbacks.append(keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=patience, restore_best_weights=True))
        start = time.perf_counter()
        hist = self.model.fit(self._dataset(texts, labels, batch_size, shuffle=True),
                              validation_data=val, epochs=epochs, callbacks=callbacks,
                              verbose=verbose)
        self.history = {k: [float(v) for v in vs] for k, vs in hist.history.items()}
        self.history["seconds"] = [time.perf_counter() - start]
        return self

    def predict_proba(self, texts: Iterable[str], batch_size: int = 1024) -> np.ndarray:
        """P(positive) for each text, shape (n,)."""
        if self.model is None:
            raise RuntimeError("ReviewDNN is not fitted; call fit() first")
        return self.model.predict(self._dataset(texts, batch_size=batch_size),
                                  verbose=0).reshape(-1)

    def predict(self, texts: Iterable[str], threshold: float = 0.5) -> np.ndarray:
        """Hard 0/1 labels."""
        return (self.predict_proba(texts) >= threshold).astype(np.int8)

    def export_model(self) -> keras.Model:
        """End-to-end model: raw string -> P(positive) (vectorizer included)."""
        if self.model is None:
            raise RuntimeError("ReviewDNN is not fitted; call fit() first")
        raw = keras.Input(shape=(1,), dtype="string", name="review")
        out = self.model(self.vectorizer(raw))
        return keras.Model(raw, out, name="review_dnn_end_to_end")

    def save(self, directory: str | Path) -> None:
        """Save the token model (.keras and weights-only .h5), the vocabulary and the config."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.model.save(d / "model.keras")
        self.model.save_weights(d / "model.weights.h5")  # portable across Keras versions
        (d / "vocab.json").write_text(json.dumps(self.vectorizer.get_vocabulary()),
                                      encoding="utf-8")
        (d / "config.json").write_text(json.dumps(self.config, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "ReviewDNN":
        """Rebuild a ReviewDNN saved with `save`."""
        d = Path(directory)
        obj = cls(**json.loads((d / "config.json").read_text(encoding="utf-8")))
        obj.vectorizer.set_vocabulary(json.loads((d / "vocab.json").read_text(encoding="utf-8")))
        weights = d / "model.weights.h5"
        if weights.exists():  # rebuild from code + weights: robust to Keras version changes
            obj.build()
            obj.model.load_weights(weights)
        else:
            obj.model = keras.models.load_model(d / "model.keras")
        return obj
