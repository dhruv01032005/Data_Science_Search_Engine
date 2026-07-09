"""Shared fixtures for the search-engine test suite."""

from __future__ import annotations

import numpy as np
import pytest

from src.search_engine.embeddings import (
    FastTextConfig,
    FastTextEmbedder,
    TfIdfWord2VecEmbedder,
    Word2VecConfig,
    Word2VecEmbedder,
)
from src.search_engine.ann import ANNConfig, ANNVectorIndex


SAMPLE_TEXTS = [
    "Oil prices surge amid global tensions",
    "Stock market reaches all-time high",
    "New smartphone released with advanced features",
    "Scientists discover high-temperature superconductor",
    "Football team wins national championship",
    "Tennis player breaks world record",
    "Government announces new economic policy",
    "International trade agreement signed today",
    "AI startup raises billion-dollar funding round",
    "Basketball league opens exciting new season",
]

SAMPLE_LABELS = [2, 2, 3, 3, 1, 1, 0, 0, 3, 1]

LABEL_NAMES = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


@pytest.fixture()
def sample_texts() -> list[str]:
    return list(SAMPLE_TEXTS)


@pytest.fixture()
def sample_labels() -> list[int]:
    return list(SAMPLE_LABELS)


@pytest.fixture()
def label_names() -> dict[int, str]:
    return dict(LABEL_NAMES)


@pytest.fixture()
def trained_w2v_embedder() -> Word2VecEmbedder:
    """A lightweight Word2Vec embedder trained on sample texts (fallback vectors)."""
    config = Word2VecConfig(vector_size=32, epochs=1, min_count=1, seed=42)
    embedder = Word2VecEmbedder(config)
    embedder.train(SAMPLE_TEXTS)
    return embedder


@pytest.fixture()
def trained_tfidf_w2v_embedder() -> TfIdfWord2VecEmbedder:
    config = Word2VecConfig(vector_size=32, epochs=1, min_count=1, seed=42)
    embedder = TfIdfWord2VecEmbedder(config)
    embedder.train(SAMPLE_TEXTS)
    return embedder


@pytest.fixture()
def trained_fasttext_embedder() -> FastTextEmbedder:
    config = FastTextConfig(vector_size=32, epochs=1, min_count=1, seed=42)
    embedder = FastTextEmbedder(config)
    embedder.train(SAMPLE_TEXTS)
    return embedder


@pytest.fixture()
def random_vectors() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal((20, 16)).astype(np.float32)


@pytest.fixture()
def built_exact_index(random_vectors: np.ndarray) -> ANNVectorIndex:
    index = ANNVectorIndex(vector_size=16, config=ANNConfig(enabled=False))
    index.build(random_vectors)
    return index
