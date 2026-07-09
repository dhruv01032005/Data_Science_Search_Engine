"""Tests for src.search_engine.ann."""

from __future__ import annotations

import numpy as np
import pytest

from src.search_engine.ann import ANNConfig, ANNVectorIndex


# ---------------------------------------------------------------------------
# ANNConfig
# ---------------------------------------------------------------------------

class TestANNConfig:
    def test_defaults(self):
        cfg = ANNConfig()
        assert cfg.enabled is False
        assert cfg.n_neighbors == 30
        assert cfg.metric == "cosine"
        assert cfg.random_state == 42

    def test_custom(self):
        cfg = ANNConfig(enabled=True, n_neighbors=10, metric="euclidean")
        assert cfg.enabled is True
        assert cfg.n_neighbors == 10
        assert cfg.metric == "euclidean"


# ---------------------------------------------------------------------------
# ANNVectorIndex — exact search path
# ---------------------------------------------------------------------------

class TestANNVectorIndexExact:
    def test_build_and_query(self, built_exact_index: ANNVectorIndex, random_vectors: np.ndarray):
        query = random_vectors[0]
        ids, dists = built_exact_index.query(query, k=5)
        assert len(ids) == 5
        assert len(dists) == 5
        assert ids[0] == 0, "nearest neighbor of a vector should be itself"

    def test_k_exceeds_corpus(self, built_exact_index: ANNVectorIndex, random_vectors: np.ndarray):
        ids, dists = built_exact_index.query(random_vectors[0], k=100)
        assert len(ids) == len(random_vectors)

    def test_k_zero_returns_empty(self, built_exact_index: ANNVectorIndex, random_vectors: np.ndarray):
        ids, dists = built_exact_index.query(random_vectors[0], k=0)
        assert ids == []
        assert dists == []

    def test_query_before_build_raises(self):
        index = ANNVectorIndex(vector_size=8)
        with pytest.raises(RuntimeError, match="not been built"):
            index.query(np.zeros(8, dtype=np.float32), k=5)

    def test_wrong_vector_size_on_build_raises(self):
        index = ANNVectorIndex(vector_size=8)
        bad_vectors = np.zeros((5, 16), dtype=np.float32)
        with pytest.raises(ValueError, match="Expected vectors"):
            index.build(bad_vectors)

    def test_wrong_query_size_raises(self, built_exact_index: ANNVectorIndex):
        with pytest.raises(ValueError, match="Expected query vector"):
            built_exact_index.query(np.zeros(999, dtype=np.float32), k=3)

    def test_distances_are_non_negative_cosine(self, built_exact_index, random_vectors):
        from src.search_engine.embeddings import l2_normalize
        normed = l2_normalize(random_vectors)
        index = ANNVectorIndex(vector_size=16, config=ANNConfig(enabled=False))
        index.build(normed)
        ids, dists = index.query(normed[0], k=5)
        assert all(d >= -1e-6 for d in dists), "cosine distances should be >= 0 for normalized vectors"

    def test_single_vector_corpus(self):
        vec = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        index = ANNVectorIndex(vector_size=3, config=ANNConfig(enabled=False))
        index.build(vec)
        ids, dists = index.query(vec[0], k=1)
        assert ids == [0]

    def test_ids_and_distances_are_python_types(self, built_exact_index, random_vectors):
        ids, dists = built_exact_index.query(random_vectors[0], k=3)
        assert all(isinstance(i, int) for i in ids)
        assert all(isinstance(d, float) for d in dists)

    def test_euclidean_metric(self):
        vecs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 10.0]], dtype=np.float32)
        index = ANNVectorIndex(vector_size=2, config=ANNConfig(enabled=False, metric="euclidean"))
        index.build(vecs)
        ids, dists = index.query(np.array([0.0, 0.0], dtype=np.float32), k=3)
        assert ids[0] == 0
        assert ids[1] == 1, "second closest should be (1,0)"
