from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence
import warnings

import numpy as np

from .text_utils import tokenize

_WORD2VEC_CLASS: Any | None = None
_WORD2VEC_IMPORT_ERROR: BaseException | None = None


def _load_gensim_word2vec_class() -> Any | None:
    global _WORD2VEC_CLASS, _WORD2VEC_IMPORT_ERROR

    if _WORD2VEC_CLASS is not None:
        return _WORD2VEC_CLASS
    if _WORD2VEC_IMPORT_ERROR is not None:
        return None

    try:
        from gensim.models import Word2Vec as _Word2Vec

        _WORD2VEC_CLASS = _Word2Vec
        return _WORD2VEC_CLASS
    except BaseException as exc:
        _WORD2VEC_IMPORT_ERROR = exc
        return None


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (vectors / norms).astype(np.float32)


@dataclass
class Word2VecConfig:
    vector_size: int = 200
    window: int = 5
    min_count: int = 2
    workers: int = 4
    epochs: int = 8
    seed: int = 42


class Word2VecEmbedder:
    def __init__(self, config: Word2VecConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._fallback_vectors: dict[str, np.ndarray] = {}

    @property
    def vector_size(self) -> int:
        return self.config.vector_size

    def train(self, texts: Sequence[str]) -> None:
        tokenized = [tokenize(text) for text in texts]
        tokenized = [tokens for tokens in tokenized if tokens]
        if not tokenized:
            raise ValueError("No valid tokens found to train Word2Vec.")

        word2vec_class = _load_gensim_word2vec_class()
        if word2vec_class is None:
            warnings.warn(
                "Gensim Word2Vec import unavailable/interrupted; using deterministic fallback vectors. "
                f"Reason: {_WORD2VEC_IMPORT_ERROR}",
                RuntimeWarning,
            )
            self._train_fallback_vectors(tokenized)
            return

        try:
            self._model = word2vec_class(
                sentences=tokenized,
                vector_size=self.config.vector_size,
                window=self.config.window,
                min_count=self.config.min_count,
                workers=self.config.workers,
                sg=1,
                epochs=self.config.epochs,
                seed=self.config.seed,
            )
            self._fallback_vectors = {}
        except KeyboardInterrupt as exc:
            warnings.warn(
                "Word2Vec training was interrupted; using deterministic fallback vectors. "
                f"Reason: {exc}",
                RuntimeWarning,
            )
            self._train_fallback_vectors(tokenized)
        except Exception as exc:
            warnings.warn(
                "Word2Vec training failed; using deterministic fallback vectors. "
                f"Reason: {exc}",
                RuntimeWarning,
            )
            self._train_fallback_vectors(tokenized)

    def _train_fallback_vectors(self, tokenized_texts: Sequence[Sequence[str]]) -> None:
        self._model = None
        counts = Counter(token for tokens in tokenized_texts for token in tokens)
        self._fallback_vectors = {}

        for token, count in counts.items():
            if count < self.config.min_count:
                continue

            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            token_seed = int.from_bytes(digest, byteorder="little", signed=False) ^ self.config.seed
            rng = np.random.default_rng(token_seed)
            vector = rng.standard_normal(self.config.vector_size).astype(np.float32)
            self._fallback_vectors[token] = vector

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = [self.encode_text(text) for text in texts]
        return np.vstack(vectors).astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        if self._model is None and not self._fallback_vectors:
            raise RuntimeError("Word2Vec model is not trained.")

        tokens = tokenize(text)
        if self._model is not None:
            token_vectors = [self._model.wv[token] for token in tokens if token in self._model.wv]
        else:
            token_vectors = [self._fallback_vectors[token] for token in tokens if token in self._fallback_vectors]

        if not token_vectors:
            return np.zeros(self.config.vector_size, dtype=np.float32)

        matrix = np.asarray(token_vectors, dtype=np.float32)
        return matrix.mean(axis=0).astype(np.float32)

    def has_token(self, token: str) -> bool:
        if self._model is not None:
            return token in self._model.wv
        return token in self._fallback_vectors

    def token_vector(self, token: str) -> np.ndarray:
        if self._model is not None:
            return np.asarray(self._model.wv[token], dtype=np.float32)
        if token not in self._fallback_vectors:
            raise RuntimeError("Word2Vec fallback vectors are not available for this token.")
        return np.asarray(self._fallback_vectors[token], dtype=np.float32)

    def vocabulary(self) -> list[str]:
        if self._model is not None:
            return list(self._model.wv.key_to_index.keys())
        return list(self._fallback_vectors.keys())


# ---------------------------------------------------------------------------
# TF-IDF Weighted Word2Vec
# ---------------------------------------------------------------------------

class TfIdfWord2VecEmbedder:
    """Word2Vec embedder that weights token vectors by TF-IDF scores.

    Instead of simple mean pooling, each token vector is multiplied by
    its TF-IDF weight before averaging.  This gives more importance to
    discriminative terms and down-weights common stop-word-like tokens.
    """

    def __init__(self, config: Word2VecConfig) -> None:
        self.config = config
        self._w2v = Word2VecEmbedder(config)
        self._idf: dict[str, float] = {}
        self._trained = False

    @property
    def vector_size(self) -> int:
        return self.config.vector_size

    def train(self, texts: Sequence[str]) -> None:
        self._w2v.train(texts)

        num_docs = len(texts)
        doc_freq: dict[str, int] = Counter()
        for text in texts:
            unique_tokens = set(tokenize(text))
            for token in unique_tokens:
                doc_freq[token] += 1

        import math as _math
        self._idf = {
            token: _math.log((1 + num_docs) / (1 + df)) + 1.0
            for token, df in doc_freq.items()
        }
        self._trained = True

    def _tf(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = len(tokens) or 1
        return {t: c / total for t, c in counts.items()}

    def encode_text(self, text: str) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("TF-IDF Word2Vec model is not trained.")

        tokens = tokenize(text)
        tf = self._tf(tokens)

        weighted_vecs: list[np.ndarray] = []
        weights: list[float] = []
        for token in tokens:
            if not self._w2v.has_token(token):
                continue
            w = tf.get(token, 0.0) * self._idf.get(token, 1.0)
            weighted_vecs.append(self._w2v.token_vector(token) * w)
            weights.append(w)

        if not weighted_vecs:
            return np.zeros(self.config.vector_size, dtype=np.float32)

        total_weight = sum(weights) or 1.0
        return (np.sum(weighted_vecs, axis=0) / total_weight).astype(np.float32)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self.encode_text(t) for t in texts]).astype(np.float32)

    # Delegate word-level access to the underlying Word2Vec embedder
    def has_token(self, token: str) -> bool:
        return self._w2v.has_token(token)

    def token_vector(self, token: str) -> np.ndarray:
        return self._w2v.token_vector(token)

    def vocabulary(self) -> list[str]:
        return self._w2v.vocabulary()


# ---------------------------------------------------------------------------
# FastText
# ---------------------------------------------------------------------------

_FASTTEXT_CLASS: Any | None = None
_FASTTEXT_IMPORT_ERROR: BaseException | None = None


def _load_gensim_fasttext_class() -> Any | None:
    global _FASTTEXT_CLASS, _FASTTEXT_IMPORT_ERROR

    if _FASTTEXT_CLASS is not None:
        return _FASTTEXT_CLASS
    if _FASTTEXT_IMPORT_ERROR is not None:
        return None

    try:
        from gensim.models import FastText as _FastText
        _FASTTEXT_CLASS = _FastText
        return _FASTTEXT_CLASS
    except BaseException as exc:
        _FASTTEXT_IMPORT_ERROR = exc
        return None


@dataclass
class FastTextConfig:
    vector_size: int = 200
    window: int = 5
    min_count: int = 2
    workers: int = 4
    epochs: int = 8
    seed: int = 42
    min_n: int = 3
    max_n: int = 6


class FastTextEmbedder:
    """FastText embedder with sub-word (character n-gram) support.

    Unlike plain Word2Vec, FastText can produce vectors for
    out-of-vocabulary words by composing character n-gram vectors.
    """

    def __init__(self, config: FastTextConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._fallback_vectors: dict[str, np.ndarray] = {}

    @property
    def vector_size(self) -> int:
        return self.config.vector_size

    def train(self, texts: Sequence[str]) -> None:
        tokenized = [tokenize(text) for text in texts]
        tokenized = [tokens for tokens in tokenized if tokens]
        if not tokenized:
            raise ValueError("No valid tokens found to train FastText.")

        fasttext_class = _load_gensim_fasttext_class()
        if fasttext_class is None:
            warnings.warn(
                "Gensim FastText import unavailable; using deterministic fallback vectors. "
                f"Reason: {_FASTTEXT_IMPORT_ERROR}",
                RuntimeWarning,
            )
            self._train_fallback(tokenized)
            return

        try:
            self._model = fasttext_class(
                sentences=tokenized,
                vector_size=self.config.vector_size,
                window=self.config.window,
                min_count=self.config.min_count,
                workers=self.config.workers,
                sg=1,
                epochs=self.config.epochs,
                seed=self.config.seed,
                min_n=self.config.min_n,
                max_n=self.config.max_n,
            )
            self._fallback_vectors = {}
        except BaseException as exc:
            warnings.warn(
                f"FastText training failed; using deterministic fallback vectors. Reason: {exc}",
                RuntimeWarning,
            )
            self._train_fallback(tokenized)

    def _train_fallback(self, tokenized_texts: Sequence[Sequence[str]]) -> None:
        self._model = None
        counts = Counter(token for tokens in tokenized_texts for token in tokens)
        self._fallback_vectors = {}
        for token, count in counts.items():
            if count < self.config.min_count:
                continue
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            token_seed = int.from_bytes(digest, byteorder="little", signed=False) ^ self.config.seed
            rng = np.random.default_rng(token_seed)
            self._fallback_vectors[token] = rng.standard_normal(self.config.vector_size).astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        if self._model is None and not self._fallback_vectors:
            raise RuntimeError("FastText model is not trained.")

        tokens = tokenize(text)

        if self._model is not None:
            # FastText can generate vectors for OOV words via sub-word n-grams
            token_vectors = [self._model.wv[token] for token in tokens]
        else:
            token_vectors = [self._fallback_vectors[t] for t in tokens if t in self._fallback_vectors]

        if not token_vectors:
            return np.zeros(self.config.vector_size, dtype=np.float32)
        return np.asarray(token_vectors, dtype=np.float32).mean(axis=0).astype(np.float32)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self.encode_text(t) for t in texts]).astype(np.float32)

    def has_token(self, token: str) -> bool:
        if self._model is not None:
            return token in self._model.wv
        return token in self._fallback_vectors

    def token_vector(self, token: str) -> np.ndarray:
        if self._model is not None:
            return np.asarray(self._model.wv[token], dtype=np.float32)
        if token not in self._fallback_vectors:
            raise RuntimeError("FastText fallback vectors are not available for this token.")
        return np.asarray(self._fallback_vectors[token], dtype=np.float32)

    def vocabulary(self) -> list[str]:
        if self._model is not None:
            return list(self._model.wv.key_to_index.keys())
        return list(self._fallback_vectors.keys())


# ---------------------------------------------------------------------------
# BERT Sentence Embedder
# ---------------------------------------------------------------------------

class BertSentenceEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for embedding_backend='bert'. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        self.model = SentenceTransformer(model_name)
        if hasattr(self.model, "get_embedding_dimension"):
            self.vector_size = int(self.model.get_embedding_dimension())
        else:
            self.vector_size = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return vectors.astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        return self.encode([text], batch_size=1)[0]
