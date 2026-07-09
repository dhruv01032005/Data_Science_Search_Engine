from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Iterable, Sequence


@dataclass(frozen=True)
class EvaluationResult:
    precision_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    map_score: float
    queries_requested: int
    queries_evaluated: int
    queries_skipped: int


@dataclass(frozen=True)
class PerClassMetrics:
    """Per-class breakdown of IR metrics."""
    label: int
    label_name: str
    count: int
    precision_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    map_score: float


@dataclass(frozen=True)
class DetailedEvaluationResult:
    """Extended evaluation with per-class breakdown and timing."""
    overall: EvaluationResult
    per_class: list[PerClassMetrics]
    fit_time_seconds: float = 0.0
    eval_time_seconds: float = 0.0


def precision_at_k(relevant_ids: set[int], retrieved_ids: Sequence[int], k: int) -> float:
    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0

    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(top_k)


def recall_at_k(relevant_ids: set[int], retrieved_ids: Sequence[int], k: int) -> float:
    if not relevant_ids:
        return 0.0

    top_k = set(retrieved_ids[:k])
    hits = len(top_k.intersection(relevant_ids))
    return hits / len(relevant_ids)


def average_precision_at_k(relevant_ids: set[int], retrieved_ids: Sequence[int], k: int) -> float:
    if not relevant_ids:
        return 0.0

    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0

    hit_count = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id not in relevant_ids:
            continue

        hit_count += 1
        precision_sum += hit_count / rank

    if hit_count == 0:
        return 0.0

    normalizer = min(len(relevant_ids), len(top_k))
    if normalizer == 0:
        return 0.0
    return precision_sum / normalizer


def ndcg_at_k(relevant_ids: set[int], retrieved_ids: Sequence[int], k: int) -> float:
    if not relevant_ids:
        return 0.0

    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_ids), len(top_k))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0

    return dcg / idcg


def evaluate_engine(
    engine,
    query_texts: Sequence[str],
    query_labels: Sequence[int],
    k_values: Iterable[int],
    use_query_expansion: bool = True,
) -> EvaluationResult:
    if len(query_texts) != len(query_labels):
        raise ValueError("query_texts and query_labels must have same length.")

    cleaned_k_values = sorted({int(k) for k in k_values if int(k) > 0})
    if not cleaned_k_values:
        raise ValueError("At least one positive k value is required.")

    max_k = cleaned_k_values[-1]
    precision_sums = {k: 0.0 for k in cleaned_k_values}
    recall_sums = {k: 0.0 for k in cleaned_k_values}
    ndcg_sums = {k: 0.0 for k in cleaned_k_values}
    map_sum = 0.0
    queries_requested = len(query_texts)

    evaluated_queries = 0
    skipped_queries = 0
    for query, label in zip(query_texts, query_labels):
        relevant = engine.relevant_doc_ids(label)
        if not relevant:
            skipped_queries += 1
            continue

        retrieved = engine.search(
            query,
            k=max_k,
            use_query_expansion=use_query_expansion,
        )
        retrieved_ids = [item.doc_id for item in retrieved]

        for k in cleaned_k_values:
            precision_sums[k] += precision_at_k(relevant, retrieved_ids, k)
            recall_sums[k] += recall_at_k(relevant, retrieved_ids, k)
            ndcg_sums[k] += ndcg_at_k(relevant, retrieved_ids, k)
        map_sum += average_precision_at_k(relevant, retrieved_ids, max_k)

        evaluated_queries += 1

    if evaluated_queries == 0:
        return EvaluationResult(
            precision_at_k={k: 0.0 for k in cleaned_k_values},
            recall_at_k={k: 0.0 for k in cleaned_k_values},
            ndcg_at_k={k: 0.0 for k in cleaned_k_values},
            map_score=0.0,
            queries_requested=queries_requested,
            queries_evaluated=0,
            queries_skipped=skipped_queries,
        )

    return EvaluationResult(
        precision_at_k={k: precision_sums[k] / evaluated_queries for k in cleaned_k_values},
        recall_at_k={k: recall_sums[k] / evaluated_queries for k in cleaned_k_values},
        ndcg_at_k={k: ndcg_sums[k] / evaluated_queries for k in cleaned_k_values},
        map_score=map_sum / evaluated_queries,
        queries_requested=queries_requested,
        queries_evaluated=evaluated_queries,
        queries_skipped=skipped_queries,
    )


def evaluate_engine_per_class(
    engine,
    query_texts: Sequence[str],
    query_labels: Sequence[int],
    k_values: Iterable[int],
    label_names: dict[int, str] | None = None,
    use_query_expansion: bool = True,
) -> DetailedEvaluationResult:
    """Run evaluation with per-class metric breakdown.

    Returns a DetailedEvaluationResult containing the overall metrics
    plus a list of PerClassMetrics (one per label present in query_labels).
    """
    if len(query_texts) != len(query_labels):
        raise ValueError("query_texts and query_labels must have same length.")

    cleaned_k_values = sorted({int(k) for k in k_values if int(k) > 0})
    if not cleaned_k_values:
        raise ValueError("At least one positive k value is required.")

    if label_names is None:
        label_names = {}

    max_k = cleaned_k_values[-1]

    class_accum: dict[int, dict] = defaultdict(lambda: {
        "p": {k: 0.0 for k in cleaned_k_values},
        "r": {k: 0.0 for k in cleaned_k_values},
        "n": {k: 0.0 for k in cleaned_k_values},
        "map": 0.0,
        "count": 0,
    })

    precision_sums = {k: 0.0 for k in cleaned_k_values}
    recall_sums = {k: 0.0 for k in cleaned_k_values}
    ndcg_sums = {k: 0.0 for k in cleaned_k_values}
    map_sum = 0.0
    queries_requested = len(query_texts)
    evaluated_queries = 0
    skipped_queries = 0

    for query, label in zip(query_texts, query_labels):
        relevant = engine.relevant_doc_ids(label)
        if not relevant:
            skipped_queries += 1
            continue

        retrieved = engine.search(query, k=max_k, use_query_expansion=use_query_expansion)
        retrieved_ids = [item.doc_id for item in retrieved]

        acc = class_accum[label]
        acc["count"] += 1

        for k in cleaned_k_values:
            p = precision_at_k(relevant, retrieved_ids, k)
            r = recall_at_k(relevant, retrieved_ids, k)
            n = ndcg_at_k(relevant, retrieved_ids, k)
            precision_sums[k] += p
            recall_sums[k] += r
            ndcg_sums[k] += n
            acc["p"][k] += p
            acc["r"][k] += r
            acc["n"][k] += n

        ap = average_precision_at_k(relevant, retrieved_ids, max_k)
        map_sum += ap
        acc["map"] += ap
        evaluated_queries += 1

    if evaluated_queries == 0:
        overall = EvaluationResult(
            precision_at_k={k: 0.0 for k in cleaned_k_values},
            recall_at_k={k: 0.0 for k in cleaned_k_values},
            ndcg_at_k={k: 0.0 for k in cleaned_k_values},
            map_score=0.0,
            queries_requested=queries_requested,
            queries_evaluated=0,
            queries_skipped=skipped_queries,
        )
        return DetailedEvaluationResult(overall=overall, per_class=[])

    overall = EvaluationResult(
        precision_at_k={k: precision_sums[k] / evaluated_queries for k in cleaned_k_values},
        recall_at_k={k: recall_sums[k] / evaluated_queries for k in cleaned_k_values},
        ndcg_at_k={k: ndcg_sums[k] / evaluated_queries for k in cleaned_k_values},
        map_score=map_sum / evaluated_queries,
        queries_requested=queries_requested,
        queries_evaluated=evaluated_queries,
        queries_skipped=skipped_queries,
    )

    per_class: list[PerClassMetrics] = []
    for label in sorted(class_accum):
        acc = class_accum[label]
        c = acc["count"]
        if c == 0:
            continue
        per_class.append(
            PerClassMetrics(
                label=label,
                label_name=label_names.get(label, str(label)),
                count=c,
                precision_at_k={k: acc["p"][k] / c for k in cleaned_k_values},
                recall_at_k={k: acc["r"][k] / c for k in cleaned_k_values},
                ndcg_at_k={k: acc["n"][k] / c for k in cleaned_k_values},
                map_score=acc["map"] / c,
            )
        )

    return DetailedEvaluationResult(overall=overall, per_class=per_class)
