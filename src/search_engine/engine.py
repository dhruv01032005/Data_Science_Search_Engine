from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .ann import ANNConfig, ANNVectorIndex
from .embeddings import (
    BertSentenceEmbedder,
    CrossEncoderReranker,
    FastTextConfig,
    FastTextEmbedder,
    FineTunedBertEmbedder,
    TfIdfWord2VecEmbedder,
    Word2VecConfig,
    Word2VecEmbedder,
    l2_normalize,
)
from .text_utils import tokenize


SUPPORTED_BACKENDS = {
    "word2vec", "tfidf_word2vec", "fasttext", "bert",
    "mpnet", "distilroberta", "finetuned_bert",
}


@dataclass
class SearchEngineConfig:
    embedding_backend: str = "word2vec"
    use_ann: bool = False
    ann_n_neighbors: int = 30
    ann_random_state: int = 42
    expansion_per_term: int = 3
    # Word2Vec / TF-IDF Word2Vec shared settings
    w2v_vector_size: int = 200
    w2v_window: int = 5
    w2v_min_count: int = 2
    w2v_workers: int = 4
    w2v_epochs: int = 8
    w2v_seed: int = 42
    # FastText settings
    ft_vector_size: int = 200
    ft_window: int = 5
    ft_min_count: int = 2
    ft_workers: int = 4
    ft_epochs: int = 8
    ft_seed: int = 42
    ft_min_n: int = 3
    ft_max_n: int = 6
    # BERT settings
    bert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Fine-tuned BERT settings
    finetuned_bert_base_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    finetuned_bert_epochs: int = 1
    finetuned_bert_batch_size: int = 32
    finetuned_bert_pairs_per_label: int = 500
    finetuned_bert_lr: float = 2e-5
    finetuned_bert_warmup_ratio: float = 0.1
    # Cross-encoder re-ranking
    use_cross_encoder: bool = False
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    cross_encoder_top_k: int | None = None


@dataclass
class SearchResult:
    doc_id: int
    label: int
    score: float
    text: str


@dataclass
class SearchResultWithDescription:
    rank: int
    item: SearchResult
    description: str


class WordEmbeddingSearchEngine:
    def __init__(self, config: SearchEngineConfig) -> None:
        self.config = config

        self.train_texts: list[str] = []
        self.train_labels: list[int] = []
        self.label_to_doc_ids: dict[int, set[int]] = defaultdict(set)

        self.word_embedder: Word2VecEmbedder | None = None
        self.tfidf_w2v_embedder: TfIdfWord2VecEmbedder | None = None
        self.fasttext_embedder: FastTextEmbedder | None = None
        self.bert_embedder: BertSentenceEmbedder | None = None
        self.finetuned_bert_embedder: FineTunedBertEmbedder | None = None
        self.cross_encoder: CrossEncoderReranker | None = None

        self.doc_index: ANNVectorIndex | None = None
        self.term_index: ANNVectorIndex | None = None
        self.vocab_terms: list[str] = []
        self.doc_descriptions: list[str] = []

    def _clear_embedders(self) -> None:
        self.word_embedder = None
        self.tfidf_w2v_embedder = None
        self.fasttext_embedder = None
        self.bert_embedder = None
        self.finetuned_bert_embedder = None
        self.cross_encoder = None
        self.term_index = None
        self.vocab_terms = []

    def fit(self, texts: list[str], labels: list[int]) -> None:
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")
        if not texts:
            raise ValueError("At least one training document is required.")

        self.train_texts = list(texts)
        self.train_labels = list(labels)
        self.doc_descriptions = ["" for _ in self.train_texts]

        self.label_to_doc_ids = defaultdict(set)
        for doc_id, label in enumerate(self.train_labels):
            self.label_to_doc_ids[label].add(doc_id)

        backend = self.config.embedding_backend.lower()
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"embedding_backend must be one of: {', '.join(sorted(SUPPORTED_BACKENDS))}"
            )

        self._clear_embedders()

        if backend == "word2vec":
            self.word_embedder = Word2VecEmbedder(
                Word2VecConfig(
                    vector_size=self.config.w2v_vector_size,
                    window=self.config.w2v_window,
                    min_count=self.config.w2v_min_count,
                    workers=self.config.w2v_workers,
                    epochs=self.config.w2v_epochs,
                    seed=self.config.w2v_seed,
                )
            )
            self.word_embedder.train(self.train_texts)
            doc_vectors = self.word_embedder.encode(self.train_texts)
            self._build_term_index()

        elif backend == "tfidf_word2vec":
            self.tfidf_w2v_embedder = TfIdfWord2VecEmbedder(
                Word2VecConfig(
                    vector_size=self.config.w2v_vector_size,
                    window=self.config.w2v_window,
                    min_count=self.config.w2v_min_count,
                    workers=self.config.w2v_workers,
                    epochs=self.config.w2v_epochs,
                    seed=self.config.w2v_seed,
                )
            )
            self.tfidf_w2v_embedder.train(self.train_texts)
            doc_vectors = self.tfidf_w2v_embedder.encode(self.train_texts)
            self._build_term_index_from(self.tfidf_w2v_embedder)

        elif backend == "fasttext":
            self.fasttext_embedder = FastTextEmbedder(
                FastTextConfig(
                    vector_size=self.config.ft_vector_size,
                    window=self.config.ft_window,
                    min_count=self.config.ft_min_count,
                    workers=self.config.ft_workers,
                    epochs=self.config.ft_epochs,
                    seed=self.config.ft_seed,
                    min_n=self.config.ft_min_n,
                    max_n=self.config.ft_max_n,
                )
            )
            self.fasttext_embedder.train(self.train_texts)
            doc_vectors = self.fasttext_embedder.encode(self.train_texts)
            self._build_term_index_from(self.fasttext_embedder)

        elif backend == "mpnet":
            self.bert_embedder = BertSentenceEmbedder("sentence-transformers/all-mpnet-base-v2")
            doc_vectors = self.bert_embedder.encode(self.train_texts)

        elif backend == "distilroberta":
            self.bert_embedder = BertSentenceEmbedder("sentence-transformers/all-distilroberta-v1")
            doc_vectors = self.bert_embedder.encode(self.train_texts)

        elif backend == "finetuned_bert":
            self.finetuned_bert_embedder = FineTunedBertEmbedder(
                base_model_name=self.config.finetuned_bert_base_model,
                finetune_epochs=self.config.finetuned_bert_epochs,
                finetune_batch_size=self.config.finetuned_bert_batch_size,
                finetune_pairs_per_label=self.config.finetuned_bert_pairs_per_label,
                finetune_lr=self.config.finetuned_bert_lr,
                finetune_warmup_ratio=self.config.finetuned_bert_warmup_ratio,
                seed=self.config.w2v_seed,
            )
            self.finetuned_bert_embedder.finetune(self.train_texts, self.train_labels)
            doc_vectors = self.finetuned_bert_embedder.encode(self.train_texts)

        else:  # bert
            self.bert_embedder = BertSentenceEmbedder(self.config.bert_model_name)
            doc_vectors = self.bert_embedder.encode(self.train_texts)

        if self.config.use_cross_encoder:
            self.cross_encoder = CrossEncoderReranker(self.config.cross_encoder_model)

        normalized_doc_vectors = l2_normalize(doc_vectors)
        self.doc_index = ANNVectorIndex(
            vector_size=normalized_doc_vectors.shape[1],
            config=ANNConfig(
                enabled=self.config.use_ann,
                n_neighbors=self.config.ann_n_neighbors,
                metric="cosine",
                random_state=self.config.ann_random_state,
            ),
        )
        self.doc_index.build(normalized_doc_vectors)

    def _build_term_index(self) -> None:
        if self.word_embedder is None:
            self.term_index = None
            self.vocab_terms = []
            return
        self._build_term_index_from(self.word_embedder)

    def _build_term_index_from(self, embedder) -> None:
        """Build a term-level ANN index from any word-level embedder.

        The embedder must expose ``vocabulary()`` and ``token_vector(token)``.
        """
        self.vocab_terms = embedder.vocabulary()
        if not self.vocab_terms:
            self.term_index = None
            return

        term_vectors = np.vstack(
            [embedder.token_vector(token) for token in self.vocab_terms]
        ).astype(np.float32)
        term_vectors = l2_normalize(term_vectors)

        term_neighbors = max(10, self.config.ann_n_neighbors // 2)
        self.term_index = ANNVectorIndex(
            vector_size=term_vectors.shape[1],
            config=ANNConfig(
                enabled=self.config.use_ann,
                n_neighbors=term_neighbors,
                metric="cosine",
                random_state=self.config.ann_random_state,
            ),
        )
        self.term_index.build(term_vectors)

    def _active_word_embedder(self):
        """Return the currently active word-level embedder, or None."""
        return (
            self.word_embedder
            or self.tfidf_w2v_embedder
            or self.fasttext_embedder
        )

    def supports_query_expansion(self) -> bool:
        backend = self.config.embedding_backend.lower()
        return (
            backend in {"word2vec", "tfidf_word2vec", "fasttext"}
            and self.term_index is not None
            and self._active_word_embedder() is not None
        )

    def expand_query_terms(self, query: str) -> list[str]:
        if not self.supports_query_expansion():
            return []
        if self.config.expansion_per_term <= 0:
            return []

        embedder = self._active_word_embedder()
        assert embedder is not None
        assert self.term_index is not None

        tokens = tokenize(query)
        seen_terms = set(tokens)
        expanded_terms: list[str] = []

        for token in tokens:
            if not embedder.has_token(token):
                continue

            token_vec = embedder.token_vector(token)
            token_vec = l2_normalize(token_vec.reshape(1, -1))[0]

            neighbor_ids, _ = self.term_index.query(token_vec, self.config.expansion_per_term + 3)

            added_for_token = 0
            for idx in neighbor_ids:
                candidate = self.vocab_terms[idx]
                if candidate in seen_terms:
                    continue

                expanded_terms.append(candidate)
                seen_terms.add(candidate)
                added_for_token += 1

                if added_for_token >= self.config.expansion_per_term:
                    break

        return expanded_terms

    def _active_sentence_embedder(self):
        """Return the currently active sentence-level embedder (BERT variants), or None."""
        return self.bert_embedder or self.finetuned_bert_embedder

    def _query_vector(self, query: str, use_query_expansion: bool) -> np.ndarray:
        backend = self.config.embedding_backend.lower()

        if backend in {"word2vec", "tfidf_word2vec", "fasttext"}:
            embedder = self._active_word_embedder()
            if embedder is None:
                raise RuntimeError(f"{backend} embedder is not initialized. Call fit() first.")

            if use_query_expansion and self.supports_query_expansion():
                expanded_terms = self.expand_query_terms(query)
                merged_query = " ".join([query] + expanded_terms)
            else:
                merged_query = query

            query_vector = embedder.encode_text(merged_query)

        elif backend == "finetuned_bert":
            if self.finetuned_bert_embedder is None:
                raise RuntimeError("Fine-tuned BERT embedder is not initialized. Call fit() first.")
            query_vector = self.finetuned_bert_embedder.encode_text(query)

        else:  # bert, mpnet, distilroberta
            if self.bert_embedder is None:
                raise RuntimeError("Sentence embedder is not initialized. Call fit() first.")
            query_vector = self.bert_embedder.encode_text(query)

        return l2_normalize(query_vector.reshape(1, -1))[0]

    def search(
        self,
        query: str,
        k: int = 10,
        use_query_expansion: bool = True,
        use_cross_encoder: bool | None = None,
    ) -> list[SearchResult]:
        if self.doc_index is None:
            raise RuntimeError("Document index not built. Call fit() first.")
        if k <= 0:
            return []

        do_rerank = use_cross_encoder if use_cross_encoder is not None else (self.cross_encoder is not None)
        retrieval_k = min(k * 3, len(self.train_texts)) if do_rerank else k
        retrieval_k = min(retrieval_k, len(self.train_texts))

        query_vector = self._query_vector(query, use_query_expansion=use_query_expansion)
        doc_ids, distances = self.doc_index.query(query_vector, k=retrieval_k)

        results: list[SearchResult] = []
        for doc_id, distance in zip(doc_ids, distances):
            cosine_similarity = 1.0 - distance
            cosine_similarity = float(np.clip(cosine_similarity, -1.0, 1.0))
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    label=self.train_labels[doc_id],
                    score=cosine_similarity,
                    text=self.train_texts[doc_id],
                )
            )

        if do_rerank and self.cross_encoder is not None and results:
            candidate_texts = [r.text for r in results]
            reranked = self.cross_encoder.rerank(query, candidate_texts, top_k=k)
            results = [
                SearchResult(
                    doc_id=results[orig_idx].doc_id,
                    label=results[orig_idx].label,
                    score=score,
                    text=results[orig_idx].text,
                )
                for orig_idx, score in reranked
            ]
        else:
            results = results[:k]

        return results

    def set_doc_descriptions(self, descriptions: list[str] | None) -> None:
        if descriptions is None:
            self.doc_descriptions = ["" for _ in self.train_texts]
            return

        if len(descriptions) != len(self.train_texts):
            raise ValueError(
                "descriptions length must match number of training texts. "
                f"Got {len(descriptions)} descriptions for {len(self.train_texts)} texts."
            )

        self.doc_descriptions = [
            "" if description is None else str(description)
            for description in descriptions
        ]

    def search_with_description(
        self,
        query: str,
        k: int = 10,
        use_query_expansion: bool = True,
        use_cross_encoder: bool | None = None,
    ) -> list[SearchResultWithDescription]:
        ranked_results = self.search(
            query=query,
            k=k,
            use_query_expansion=use_query_expansion,
            use_cross_encoder=use_cross_encoder,
        )

        detailed_results: list[SearchResultWithDescription] = []
        descriptions = getattr(self, "doc_descriptions", None)
        if not isinstance(descriptions, list) or len(descriptions) != len(self.train_texts):
            descriptions = ["" for _ in self.train_texts]

        for rank, item in enumerate(ranked_results, start=1):
            description = descriptions[item.doc_id] if 0 <= item.doc_id < len(descriptions) else ""
            if not description.strip():
                description = "Description not available in dataset."

            detailed_results.append(
                SearchResultWithDescription(
                    rank=rank,
                    item=item,
                    description=description,
                )
            )

        return detailed_results

    def relevant_doc_ids(self, label: int) -> set[int]:
        return set(self.label_to_doc_ids.get(label, set()))
