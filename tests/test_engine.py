"""Tests for src.search_engine.engine — WordEmbeddingSearchEngine."""

from __future__ import annotations

import numpy as np
import pytest

from src.search_engine.engine import (
    SearchEngineConfig,
    SearchResult,
    SearchResultWithDescription,
    WordEmbeddingSearchEngine,
)


# ---------------------------------------------------------------------------
# SearchEngineConfig
# ---------------------------------------------------------------------------

class TestSearchEngineConfig:
    def test_defaults(self):
        cfg = SearchEngineConfig()
        assert cfg.embedding_backend == "word2vec"
        assert cfg.use_ann is False
        assert cfg.w2v_vector_size == 200

    def test_bert_backend(self):
        cfg = SearchEngineConfig(embedding_backend="bert")
        assert cfg.embedding_backend == "bert"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_engine(
    texts: list[str],
    labels: list[int],
    *,
    backend: str = "word2vec",
    vector_size: int = 32,
) -> WordEmbeddingSearchEngine:
    """Build a small Word2Vec engine for testing."""
    config = SearchEngineConfig(
        embedding_backend=backend,
        w2v_vector_size=vector_size,
        w2v_min_count=1,
        w2v_epochs=1,
        w2v_seed=42,
    )
    engine = WordEmbeddingSearchEngine(config)
    engine.fit(texts, labels)
    return engine


# ---------------------------------------------------------------------------
# WordEmbeddingSearchEngine
# ---------------------------------------------------------------------------

class TestWordEmbeddingSearchEngine:
    def test_fit_populates_state(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        assert len(engine.train_texts) == len(sample_texts)
        assert len(engine.train_labels) == len(sample_labels)
        assert engine.doc_index is not None

    def test_fit_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="same length"):
            _build_engine(["a", "b"], [0])

    def test_fit_empty_raises(self):
        with pytest.raises(ValueError, match="At least one"):
            _build_engine([], [])

    def test_fit_invalid_backend_raises(self):
        config = SearchEngineConfig(embedding_backend="unknown")
        engine = WordEmbeddingSearchEngine(config)
        with pytest.raises(ValueError, match="embedding_backend must be one of"):
            engine.fit(["hello"], [0])

    def test_search_returns_results(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        results = engine.search("Oil prices", k=3)
        assert len(results) == 3
        assert all(isinstance(r, SearchResult) for r in results)

    def test_search_k_zero_returns_empty(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        assert engine.search("test", k=0) == []

    def test_search_before_fit_raises(self):
        engine = WordEmbeddingSearchEngine(SearchEngineConfig())
        with pytest.raises(RuntimeError, match="not built"):
            engine.search("test", k=5)

    def test_search_result_fields(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        results = engine.search("Football championship", k=1)
        r = results[0]
        assert isinstance(r.doc_id, int)
        assert isinstance(r.label, int)
        assert isinstance(r.score, float)
        assert isinstance(r.text, str)
        assert r.text in sample_texts

    def test_scores_are_bounded(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        results = engine.search("Oil prices", k=5)
        for r in results:
            assert -1.0 <= r.score <= 1.0

    def test_results_sorted_by_similarity(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        results = engine.search("Football championship", k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_relevant_doc_ids(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        sports_ids = engine.relevant_doc_ids(1)
        assert isinstance(sports_ids, set)
        expected = {i for i, l in enumerate(sample_labels) if l == 1}
        assert sports_ids == expected

    def test_relevant_doc_ids_unknown_label(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        assert engine.relevant_doc_ids(999) == set()

    def test_label_to_doc_ids_coverage(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        all_ids = set()
        for label in set(sample_labels):
            all_ids |= engine.relevant_doc_ids(label)
        assert all_ids == set(range(len(sample_texts)))


# ---------------------------------------------------------------------------
# Query expansion (Word2Vec only)
# ---------------------------------------------------------------------------

class TestQueryExpansion:
    def test_supports_expansion_word2vec(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        assert engine.supports_query_expansion()

    def test_expand_returns_list_of_strings(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        expanded = engine.expand_query_terms("Oil prices")
        assert isinstance(expanded, list)
        assert all(isinstance(t, str) for t in expanded)

    def test_expansion_disabled_with_zero_per_term(self, sample_texts, sample_labels):
        config = SearchEngineConfig(
            w2v_vector_size=32, w2v_min_count=1, w2v_epochs=1,
            expansion_per_term=0,
        )
        engine = WordEmbeddingSearchEngine(config)
        engine.fit(sample_texts, sample_labels)
        assert engine.expand_query_terms("test") == []

    def test_expanded_terms_not_in_original_query(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        expanded = engine.expand_query_terms("Oil")
        assert "oil" not in expanded


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------

class TestDescriptions:
    def test_set_doc_descriptions(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        descs = [f"desc-{i}" for i in range(len(sample_texts))]
        engine.set_doc_descriptions(descs)
        assert engine.doc_descriptions == descs

    def test_set_doc_descriptions_none(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        engine.set_doc_descriptions(None)
        assert all(d == "" for d in engine.doc_descriptions)

    def test_set_doc_descriptions_wrong_length_raises(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        with pytest.raises(ValueError, match="descriptions length"):
            engine.set_doc_descriptions(["only one"])

    def test_search_with_description(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        descs = [f"Full article {i}" for i in range(len(sample_texts))]
        engine.set_doc_descriptions(descs)
        results = engine.search_with_description("Oil", k=3)
        assert len(results) == 3
        assert all(isinstance(r, SearchResultWithDescription) for r in results)
        for r in results:
            assert r.rank >= 1
            assert isinstance(r.description, str)

    def test_search_with_description_fallback(self, sample_texts, sample_labels):
        engine = _build_engine(sample_texts, sample_labels)
        results = engine.search_with_description("Oil", k=2)
        for r in results:
            assert r.description == "Description not available in dataset."


# ---------------------------------------------------------------------------
# Advanced backends: TF-IDF Word2Vec, FastText, Doc2Vec
# ---------------------------------------------------------------------------

class TestTfIdfWord2VecBackend:
    def _build(self, texts, labels):
        return _build_engine(texts, labels, backend="tfidf_word2vec")

    def test_fit_and_search(self, sample_texts, sample_labels):
        engine = self._build(sample_texts, sample_labels)
        results = engine.search("Oil prices", k=3)
        assert len(results) == 3
        assert all(isinstance(r, SearchResult) for r in results)

    def test_supports_expansion(self, sample_texts, sample_labels):
        engine = self._build(sample_texts, sample_labels)
        assert engine.supports_query_expansion()

    def test_expand_returns_strings(self, sample_texts, sample_labels):
        engine = self._build(sample_texts, sample_labels)
        expanded = engine.expand_query_terms("Oil prices")
        assert isinstance(expanded, list)
        assert all(isinstance(t, str) for t in expanded)

    def test_scores_bounded(self, sample_texts, sample_labels):
        engine = self._build(sample_texts, sample_labels)
        for r in engine.search("test query", k=5):
            assert -1.0 <= r.score <= 1.0


class TestFastTextBackend:
    def _build(self, texts, labels):
        config = SearchEngineConfig(
            embedding_backend="fasttext",
            ft_vector_size=32,
            ft_min_count=1,
            ft_epochs=1,
            ft_seed=42,
        )
        engine = WordEmbeddingSearchEngine(config)
        engine.fit(texts, labels)
        return engine

    def test_fit_and_search(self, sample_texts, sample_labels):
        engine = self._build(sample_texts, sample_labels)
        results = engine.search("Oil prices", k=3)
        assert len(results) == 3

    def test_supports_expansion(self, sample_texts, sample_labels):
        engine = self._build(sample_texts, sample_labels)
        assert engine.supports_query_expansion()

    def test_scores_bounded(self, sample_texts, sample_labels):
        engine = self._build(sample_texts, sample_labels)
        for r in engine.search("test query", k=5):
            assert -1.0 <= r.score <= 1.0


