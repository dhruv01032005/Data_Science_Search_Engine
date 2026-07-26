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

        self.model_name = model_name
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


# ---------------------------------------------------------------------------
# Fine-Tuned BERT Sentence Embedder
# ---------------------------------------------------------------------------

class FineTunedBertEmbedder:
    """Fine-tunes a sentence-transformer on labeled data using contrastive learning.

    Uses same-label pairs as positives and different-label pairs as negatives
    to adapt the embedding space to the task's notion of relevance.
    Designed to work within 16 GB RAM using small batches.
    """

    def __init__(
        self,
        base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        finetune_epochs: int = 1,
        finetune_batch_size: int = 32,
        finetune_pairs_per_label: int = 500,
        finetune_lr: float = 2e-5,
        finetune_warmup_ratio: float = 0.1,
        seed: int = 42,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for finetuned_bert. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        self.base_model_name = base_model_name
        self.finetune_epochs = finetune_epochs
        self.finetune_batch_size = finetune_batch_size
        self.finetune_pairs_per_label = finetune_pairs_per_label
        self.finetune_lr = finetune_lr
        self.finetune_warmup_ratio = finetune_warmup_ratio
        self.seed = seed
        self.model = SentenceTransformer(base_model_name)

        if hasattr(self.model, "get_embedding_dimension"):
            self.vector_size = int(self.model.get_embedding_dimension())
        else:
            self.vector_size = int(self.model.get_sentence_embedding_dimension())

        self._is_finetuned = False

    def finetune(self, texts: Sequence[str], labels: Sequence[int]) -> None:
        """Fine-tune the model on labeled data using contrastive pairs."""
        import random as _random
        from collections import defaultdict as _defaultdict

        from sentence_transformers import InputExample, losses
        from torch.utils.data import DataLoader

        _random.seed(self.seed)

        label_to_texts: dict[int, list[str]] = _defaultdict(list)
        for text, label in zip(texts, labels):
            label_to_texts[label].append(text)

        train_examples: list[InputExample] = []
        unique_labels = sorted(label_to_texts.keys())

        for label in unique_labels:
            group = label_to_texts[label]
            if len(group) < 2:
                continue

            for _ in range(min(self.finetune_pairs_per_label, len(group) * (len(group) - 1) // 2)):
                a, b = _random.sample(group, 2)
                train_examples.append(InputExample(texts=[a, b], label=1.0))

            for other_label in unique_labels:
                if other_label == label:
                    continue
                other_group = label_to_texts[other_label]
                n_neg = min(self.finetune_pairs_per_label // max(len(unique_labels) - 1, 1), len(group) * len(other_group))
                for _ in range(n_neg):
                    a = _random.choice(group)
                    b = _random.choice(other_group)
                    train_examples.append(InputExample(texts=[a, b], label=0.0))

        _random.shuffle(train_examples)

        dataloader = DataLoader(
            train_examples,
            shuffle=True,
            batch_size=self.finetune_batch_size,
        )
        loss = losses.CosineSimilarityLoss(self.model)

        warmup_steps = int(len(dataloader) * self.finetune_epochs * self.finetune_warmup_ratio)
        self.model.fit(
            train_objectives=[(dataloader, loss)],
            epochs=self.finetune_epochs,
            warmup_steps=warmup_steps,
            optimizer_params={"lr": self.finetune_lr},
            show_progress_bar=True,
        )
        self._is_finetuned = True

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

    @property
    def is_finetuned(self) -> bool:
        return self._is_finetuned


# ---------------------------------------------------------------------------
# Cross-Encoder Re-ranker
# ---------------------------------------------------------------------------

class CrossEncoderReranker:
    """Re-ranks candidate documents using a cross-encoder model.

    Cross-encoders jointly encode (query, document) pairs and produce
    a relevance score, giving much better accuracy than bi-encoder cosine
    similarity at the cost of being O(k) per query instead of O(1).
    Used as a second stage after initial bi-encoder retrieval.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for cross-encoder re-ranking. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        texts: Sequence[str],
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        """Re-rank texts by cross-encoder relevance score.

        Returns a list of (original_index, score) sorted descending by score.
        If top_k is given, only the top_k results are returned.
        """
        if not texts:
            return []

        pairs = [[query, text] for text in texts]
        scores = self.model.predict(pairs, show_progress_bar=False)

        indexed_scores = list(enumerate(float(s) for s in scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        if top_k is not None:
            indexed_scores = indexed_scores[:top_k]

        return indexed_scores
