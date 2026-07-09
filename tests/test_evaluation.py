"""Tests for src.search_engine.evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from src.search_engine.evaluation import (
    DetailedEvaluationResult,
    EvaluationResult,
    PerClassMetrics,
    average_precision_at_k,
    evaluate_engine,
    evaluate_engine_per_class,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


# ---------------------------------------------------------------------------
# precision_at_k
# ---------------------------------------------------------------------------

class TestPrecisionAtK:
    def test_all_relevant(self):
        assert precision_at_k({0, 1, 2}, [0, 1, 2], k=3) == pytest.approx(1.0)

    def test_none_relevant(self):
        assert precision_at_k({10, 11}, [0, 1, 2], k=3) == pytest.approx(0.0)

    def test_partial(self):
        assert precision_at_k({0, 1}, [0, 5, 1], k=3) == pytest.approx(2 / 3)

    def test_k_larger_than_retrieved(self):
        assert precision_at_k({0}, [0], k=10) == pytest.approx(1.0)

    def test_empty_retrieved(self):
        assert precision_at_k({0, 1}, [], k=5) == pytest.approx(0.0)

    def test_k_clips_retrieved(self):
        assert precision_at_k({0}, [0, 1, 2, 3], k=2) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# recall_at_k
# ---------------------------------------------------------------------------

class TestRecallAtK:
    def test_all_retrieved(self):
        assert recall_at_k({0, 1}, [0, 1, 2], k=3) == pytest.approx(1.0)

    def test_none_retrieved(self):
        assert recall_at_k({10, 11}, [0, 1], k=2) == pytest.approx(0.0)

    def test_partial_recall(self):
        assert recall_at_k({0, 1, 2}, [0, 5], k=2) == pytest.approx(1 / 3)

    def test_empty_relevant_set(self):
        assert recall_at_k(set(), [0, 1], k=2) == pytest.approx(0.0)

    def test_empty_retrieved(self):
        assert recall_at_k({0}, [], k=5) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# average_precision_at_k
# ---------------------------------------------------------------------------

class TestAveragePrecisionAtK:
    def test_perfect_ranking(self):
        ap = average_precision_at_k({0, 1, 2}, [0, 1, 2, 3, 4], k=5)
        expected = (1/1 + 2/2 + 3/3) / 3
        assert ap == pytest.approx(expected)

    def test_no_hits(self):
        assert average_precision_at_k({10}, [0, 1, 2], k=3) == pytest.approx(0.0)

    def test_single_hit_at_rank_2(self):
        ap = average_precision_at_k({5}, [0, 5], k=2)
        expected = (1 / 2) / 1
        assert ap == pytest.approx(expected)

    def test_empty_relevant(self):
        assert average_precision_at_k(set(), [0, 1], k=2) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# ndcg_at_k
# ---------------------------------------------------------------------------

class TestNdcgAtK:
    def test_perfect_ranking(self):
        assert ndcg_at_k({0, 1, 2}, [0, 1, 2], k=3) == pytest.approx(1.0)

    def test_no_relevant(self):
        assert ndcg_at_k({10}, [0, 1, 2], k=3) == pytest.approx(0.0)

    def test_empty_relevant_set(self):
        assert ndcg_at_k(set(), [0, 1], k=2) == pytest.approx(0.0)

    def test_partial_ranking(self):
        relevant = {0, 1}
        retrieved = [5, 0, 1]
        dcg = 0.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4)
        idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
        expected = dcg / idcg
        assert ndcg_at_k(relevant, retrieved, k=3) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# evaluate_engine (integration with a mock engine)
# ---------------------------------------------------------------------------

@dataclass
class _FakeResult:
    doc_id: int


class _FakeEngine:
    """Minimal engine-like object for testing evaluate_engine."""

    def __init__(self, train_labels: list[int]):
        self._label_to_ids: dict[int, set[int]] = {}
        for idx, lab in enumerate(train_labels):
            self._label_to_ids.setdefault(lab, set()).add(idx)

    def relevant_doc_ids(self, label: int) -> set[int]:
        return self._label_to_ids.get(label, set())

    def search(self, query: str, k: int = 10, use_query_expansion: bool = True):
        return [_FakeResult(doc_id=i) for i in range(k)]


class TestEvaluateEngine:
    def test_basic_run(self):
        engine = _FakeEngine([0, 0, 1, 1])
        result = evaluate_engine(
            engine,
            query_texts=["q1", "q2"],
            query_labels=[0, 1],
            k_values=[2],
        )
        assert isinstance(result, EvaluationResult)
        assert result.queries_requested == 2
        assert result.queries_evaluated == 2
        assert result.queries_skipped == 0

    def test_skips_queries_with_no_relevant_docs(self):
        engine = _FakeEngine([0, 0])
        result = evaluate_engine(
            engine,
            query_texts=["q1"],
            query_labels=[99],
            k_values=[2],
        )
        assert result.queries_evaluated == 0
        assert result.queries_skipped == 1

    def test_mismatched_lengths_raises(self):
        engine = _FakeEngine([0])
        with pytest.raises(ValueError, match="same length"):
            evaluate_engine(engine, query_texts=["a", "b"], query_labels=[0], k_values=[1])

    def test_no_positive_k_raises(self):
        engine = _FakeEngine([0])
        with pytest.raises(ValueError, match="positive k"):
            evaluate_engine(engine, query_texts=["a"], query_labels=[0], k_values=[0, -1])

    def test_metric_keys_match_k_values(self):
        engine = _FakeEngine([0, 1, 0, 1])
        result = evaluate_engine(
            engine,
            query_texts=["q"],
            query_labels=[0],
            k_values=[5, 10],
        )
        assert set(result.precision_at_k.keys()) == {5, 10}
        assert set(result.recall_at_k.keys()) == {5, 10}
        assert set(result.ndcg_at_k.keys()) == {5, 10}

    def test_all_queries_skipped_returns_zeros(self):
        engine = _FakeEngine([0])
        result = evaluate_engine(
            engine,
            query_texts=["q1", "q2"],
            query_labels=[99, 99],
            k_values=[5],
        )
        assert result.map_score == 0.0
        assert result.precision_at_k[5] == 0.0


# ---------------------------------------------------------------------------
# evaluate_engine_per_class
# ---------------------------------------------------------------------------

class TestEvaluateEnginePerClass:
    def test_returns_detailed_result(self):
        engine = _FakeEngine([0, 0, 1, 1])
        result = evaluate_engine_per_class(
            engine,
            query_texts=["q1", "q2"],
            query_labels=[0, 1],
            k_values=[2],
            label_names={0: "World", 1: "Sports"},
        )
        assert isinstance(result, DetailedEvaluationResult)
        assert isinstance(result.overall, EvaluationResult)
        assert result.overall.queries_evaluated == 2

    def test_per_class_breakdown_count(self):
        engine = _FakeEngine([0, 0, 1, 1, 2, 2])
        result = evaluate_engine_per_class(
            engine,
            query_texts=["a", "b", "c", "d"],
            query_labels=[0, 0, 1, 2],
            k_values=[2],
            label_names={0: "World", 1: "Sports", 2: "Business"},
        )
        assert len(result.per_class) == 3
        labels_in_result = {pc.label for pc in result.per_class}
        assert labels_in_result == {0, 1, 2}

    def test_per_class_counts_correct(self):
        engine = _FakeEngine([0, 0, 1, 1])
        result = evaluate_engine_per_class(
            engine,
            query_texts=["a", "b", "c"],
            query_labels=[0, 0, 1],
            k_values=[2],
        )
        counts = {pc.label: pc.count for pc in result.per_class}
        assert counts[0] == 2
        assert counts[1] == 1

    def test_per_class_label_names(self):
        engine = _FakeEngine([0, 1])
        result = evaluate_engine_per_class(
            engine,
            query_texts=["a"],
            query_labels=[0],
            k_values=[1],
            label_names={0: "World", 1: "Sports"},
        )
        pc0 = [pc for pc in result.per_class if pc.label == 0][0]
        assert pc0.label_name == "World"

    def test_per_class_has_metric_keys(self):
        engine = _FakeEngine([0, 0, 1, 1])
        result = evaluate_engine_per_class(
            engine,
            query_texts=["a", "b"],
            query_labels=[0, 1],
            k_values=[3, 5],
        )
        for pc in result.per_class:
            assert set(pc.precision_at_k.keys()) == {3, 5}
            assert set(pc.ndcg_at_k.keys()) == {3, 5}
            assert isinstance(pc.map_score, float)

    def test_skipped_queries_produce_empty_per_class(self):
        engine = _FakeEngine([0])
        result = evaluate_engine_per_class(
            engine,
            query_texts=["a"],
            query_labels=[99],
            k_values=[2],
        )
        assert result.per_class == []
        assert result.overall.queries_skipped == 1

    def test_timing_fields_default_zero(self):
        engine = _FakeEngine([0, 1])
        result = evaluate_engine_per_class(
            engine,
            query_texts=["a"],
            query_labels=[0],
            k_values=[1],
        )
        assert result.fit_time_seconds == 0.0
        assert result.eval_time_seconds == 0.0

    def test_overall_matches_evaluate_engine(self):
        """Per-class overall should match the standard evaluate_engine result."""
        engine = _FakeEngine([0, 0, 1, 1, 2, 2])
        queries = ["a", "b", "c"]
        labels = [0, 1, 2]

        standard = evaluate_engine(engine, queries, labels, k_values=[2, 4])
        detailed = evaluate_engine_per_class(engine, queries, labels, k_values=[2, 4])

        assert standard.map_score == pytest.approx(detailed.overall.map_score)
        for k in [2, 4]:
            assert standard.precision_at_k[k] == pytest.approx(detailed.overall.precision_at_k[k])
            assert standard.ndcg_at_k[k] == pytest.approx(detailed.overall.ndcg_at_k[k])
