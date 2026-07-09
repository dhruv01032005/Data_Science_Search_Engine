"""Tests for src.search_engine.embeddings."""

from __future__ import annotations

import numpy as np
import pytest

from src.search_engine.embeddings import (
    FastTextConfig,
    FastTextEmbedder,
    TfIdfWord2VecEmbedder,
    Word2VecConfig,
    Word2VecEmbedder,
    l2_normalize,
)


# ---------------------------------------------------------------------------
# l2_normalize
# ---------------------------------------------------------------------------

class TestL2Normalize:
    def test_unit_vectors(self):
        vecs = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
        normed = l2_normalize(vecs)
        norms = np.linalg.norm(normed, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_zero_vector_unchanged(self):
        vecs = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        normed = l2_normalize(vecs)
        np.testing.assert_array_equal(normed, vecs)

    def test_preserves_direction(self):
        vecs = np.array([[2.0, 0.0]], dtype=np.float32)
        normed = l2_normalize(vecs)
        np.testing.assert_allclose(normed, [[1.0, 0.0]], atol=1e-6)

    def test_output_dtype_float32(self):
        vecs = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
        assert l2_normalize(vecs).dtype == np.float32

    def test_batch_independence(self):
        vecs = np.array([[1.0, 0.0], [0.0, 1.0], [3.0, 4.0]], dtype=np.float32)
        normed = l2_normalize(vecs)
        for i in range(len(vecs)):
            single = l2_normalize(vecs[i : i + 1])
            np.testing.assert_allclose(normed[i], single[0], atol=1e-6)


# ---------------------------------------------------------------------------
# Word2VecConfig
# ---------------------------------------------------------------------------

class TestWord2VecConfig:
    def test_defaults(self):
        cfg = Word2VecConfig()
        assert cfg.vector_size == 200
        assert cfg.window == 5
        assert cfg.min_count == 2
        assert cfg.workers == 4
        assert cfg.epochs == 8
        assert cfg.seed == 42

    def test_custom_values(self):
        cfg = Word2VecConfig(vector_size=64, epochs=3)
        assert cfg.vector_size == 64
        assert cfg.epochs == 3


# ---------------------------------------------------------------------------
# Word2VecEmbedder
# ---------------------------------------------------------------------------

class TestWord2VecEmbedder:
    def test_vector_size_property(self):
        emb = Word2VecEmbedder(Word2VecConfig(vector_size=50))
        assert emb.vector_size == 50

    def test_encode_before_train_raises(self):
        emb = Word2VecEmbedder(Word2VecConfig(vector_size=16))
        with pytest.raises(RuntimeError, match="not trained"):
            emb.encode_text("hello")

    def test_train_produces_vocabulary(self, trained_w2v_embedder):
        vocab = trained_w2v_embedder.vocabulary()
        assert isinstance(vocab, list)
        assert len(vocab) > 0

    def test_encode_text_shape(self, trained_w2v_embedder):
        vec = trained_w2v_embedder.encode_text("Oil prices surge")
        assert vec.shape == (32,)
        assert vec.dtype == np.float32

    def test_encode_batch_shape(self, trained_w2v_embedder):
        texts = ["Oil prices surge", "Football wins"]
        vecs = trained_w2v_embedder.encode(texts)
        assert vecs.shape == (2, 32)

    def test_unknown_tokens_return_zero(self, trained_w2v_embedder):
        vec = trained_w2v_embedder.encode_text("xyzxyzxyz")
        np.testing.assert_array_equal(vec, np.zeros(32, dtype=np.float32))

    def test_has_token(self, trained_w2v_embedder):
        vocab = trained_w2v_embedder.vocabulary()
        if vocab:
            assert trained_w2v_embedder.has_token(vocab[0])
        assert not trained_w2v_embedder.has_token("nonexistenttoken12345")

    def test_token_vector_shape(self, trained_w2v_embedder):
        vocab = trained_w2v_embedder.vocabulary()
        if vocab:
            vec = trained_w2v_embedder.token_vector(vocab[0])
            assert vec.shape == (32,)
            assert vec.dtype == np.float32

    def test_deterministic_fallback(self):
        """Two embedders with same config produce identical fallback vectors."""
        texts = ["hello world", "foo bar baz"]
        e1 = Word2VecEmbedder(Word2VecConfig(vector_size=16, min_count=1, seed=7))
        e2 = Word2VecEmbedder(Word2VecConfig(vector_size=16, min_count=1, seed=7))
        e1._train_fallback_vectors([["hello", "world"], ["foo", "bar"]])
        e2._train_fallback_vectors([["hello", "world"], ["foo", "bar"]])
        np.testing.assert_array_equal(
            e1.encode_text("hello world"),
            e2.encode_text("hello world"),
        )

    def test_min_count_filters_rare_tokens(self):
        emb = Word2VecEmbedder(Word2VecConfig(vector_size=16, min_count=3, seed=42))
        emb._train_fallback_vectors([["rare"], ["common", "common", "common"]])
        assert not emb.has_token("rare")
        assert emb.has_token("common")

    def test_train_empty_corpus_raises(self):
        emb = Word2VecEmbedder(Word2VecConfig(vector_size=16))
        with pytest.raises(ValueError, match="No valid tokens"):
            emb.train([])


# ---------------------------------------------------------------------------
# TfIdfWord2VecEmbedder
# ---------------------------------------------------------------------------

class TestTfIdfWord2VecEmbedder:
    def test_vector_size(self, trained_tfidf_w2v_embedder):
        assert trained_tfidf_w2v_embedder.vector_size == 32

    def test_encode_text_shape(self, trained_tfidf_w2v_embedder):
        vec = trained_tfidf_w2v_embedder.encode_text("Oil prices surge")
        assert vec.shape == (32,)
        assert vec.dtype == np.float32

    def test_encode_batch_shape(self, trained_tfidf_w2v_embedder):
        vecs = trained_tfidf_w2v_embedder.encode(["Oil prices", "Football wins"])
        assert vecs.shape == (2, 32)

    def test_unknown_tokens_return_zero(self, trained_tfidf_w2v_embedder):
        vec = trained_tfidf_w2v_embedder.encode_text("xyzxyzxyz")
        np.testing.assert_array_equal(vec, np.zeros(32, dtype=np.float32))

    def test_differs_from_plain_word2vec(self):
        """TF-IDF weighting should produce different vectors when term frequencies vary."""
        corpus = [
            "oil oil oil prices",
            "stock market reaches high",
            "football team wins championship",
            "oil prices surge globally",
        ]
        cfg = Word2VecConfig(vector_size=32, epochs=1, min_count=1, seed=42)

        plain = Word2VecEmbedder(cfg)
        plain.train(corpus)

        tfidf = TfIdfWord2VecEmbedder(cfg)
        tfidf.train(corpus)

        # "oil" is repeated 4 times across docs but 3 times in doc 0 — TF-IDF
        # weights differ from uniform mean only when TF varies within a doc.
        text = "oil oil oil prices"
        v_tfidf = tfidf.encode_text(text)
        v_plain = plain.encode_text(text)
        # With repeated tokens the TF component diverges from simple mean
        assert not np.allclose(v_tfidf, v_plain, atol=1e-4)

    def test_has_token_delegates(self, trained_tfidf_w2v_embedder):
        vocab = trained_tfidf_w2v_embedder.vocabulary()
        if vocab:
            assert trained_tfidf_w2v_embedder.has_token(vocab[0])
        assert not trained_tfidf_w2v_embedder.has_token("nonexistenttoken12345")

    def test_vocabulary_nonempty(self, trained_tfidf_w2v_embedder):
        assert len(trained_tfidf_w2v_embedder.vocabulary()) > 0

    def test_encode_before_train_raises(self):
        emb = TfIdfWord2VecEmbedder(Word2VecConfig(vector_size=16))
        with pytest.raises(RuntimeError, match="not trained"):
            emb.encode_text("hello")


# ---------------------------------------------------------------------------
# FastTextEmbedder
# ---------------------------------------------------------------------------

class TestFastTextEmbedder:
    def test_vector_size(self, trained_fasttext_embedder):
        assert trained_fasttext_embedder.vector_size == 32

    def test_encode_text_shape(self, trained_fasttext_embedder):
        vec = trained_fasttext_embedder.encode_text("Oil prices surge")
        assert vec.shape == (32,)
        assert vec.dtype == np.float32

    def test_encode_batch_shape(self, trained_fasttext_embedder):
        vecs = trained_fasttext_embedder.encode(["Oil prices", "Football wins"])
        assert vecs.shape == (2, 32)

    def test_unknown_tokens_return_zero(self, trained_fasttext_embedder):
        vec = trained_fasttext_embedder.encode_text("xyzxyzxyz")
        # Fallback mode won't have this token, should return zeros
        np.testing.assert_array_equal(vec, np.zeros(32, dtype=np.float32))

    def test_has_token(self, trained_fasttext_embedder):
        vocab = trained_fasttext_embedder.vocabulary()
        if vocab:
            assert trained_fasttext_embedder.has_token(vocab[0])
        assert not trained_fasttext_embedder.has_token("nonexistenttoken12345")

    def test_vocabulary_nonempty(self, trained_fasttext_embedder):
        assert len(trained_fasttext_embedder.vocabulary()) > 0

    def test_token_vector_shape(self, trained_fasttext_embedder):
        vocab = trained_fasttext_embedder.vocabulary()
        if vocab:
            vec = trained_fasttext_embedder.token_vector(vocab[0])
            assert vec.shape == (32,)
            assert vec.dtype == np.float32

    def test_encode_before_train_raises(self):
        emb = FastTextEmbedder(FastTextConfig(vector_size=16))
        with pytest.raises(RuntimeError, match="not trained"):
            emb.encode_text("hello")

    def test_train_empty_corpus_raises(self):
        emb = FastTextEmbedder(FastTextConfig(vector_size=16))
        with pytest.raises(ValueError, match="No valid tokens"):
            emb.train([])

    def test_config_defaults(self):
        cfg = FastTextConfig()
        assert cfg.vector_size == 200
        assert cfg.min_n == 3
        assert cfg.max_n == 6
