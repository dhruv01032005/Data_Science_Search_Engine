"""Comparative experiment runner.

Runs multiple configurations (Word2Vec / BERT x Exact / ANN x expansion),
benchmarks speed, computes per-class metrics, and writes a formatted
comparison report to ``results/comparison_report.txt``.

Usage:
    python scripts/run_comparison.py                         # defaults
    python scripts/run_comparison.py --max-train 10000       # smaller run
    python scripts/run_comparison.py --skip-bert             # Word2Vec only
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrapping (same pattern as other scripts)
# ---------------------------------------------------------------------------

def _local_venv_site_packages(project_root: Path) -> Path | None:
    if os.name == "nt":
        candidate = project_root / ".venv" / "Lib" / "site-packages"
        return candidate if candidate.exists() else None
    lib_dir = project_root / ".venv" / "lib"
    if not lib_dir.exists():
        return None
    matches = sorted(lib_dir.glob("python*/site-packages"))
    return matches[0] if matches else None


def _prefer_local_venv_packages(project_root: Path) -> None:
    site_packages = _local_venv_site_packages(project_root)
    if site_packages is None:
        return
    sp = str(site_packages)
    if sp not in sys.path:
        sys.path.insert(0, sp)
    if os.name == "nt":
        scripts_dir = project_root / ".venv" / "Scripts"
        if scripts_dir.exists():
            os.environ["PATH"] = f"{scripts_dir}{os.pathsep}{os.environ.get('PATH', '')}"


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_prefer_local_venv_packages(PROJECT_ROOT)
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


if TYPE_CHECKING:
    from search_engine.evaluation import DetailedEvaluationResult, PerClassMetrics

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run comparative experiments across configurations.")
    p.add_argument("--dataset", default="sh0416/ag_news")
    p.add_argument("--max-train", type=int, default=10000)
    p.add_argument("--max-test", type=int, default=None)
    p.add_argument("--eval-queries", type=int, default=1000)
    p.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-bert", action="store_true", help="Skip BERT experiments.")
    p.add_argument("--skip-ann", action="store_true", help="Skip ANN experiments.")
    p.add_argument("--skip-mpnet", action="store_true", help="Skip MPNet experiments.")
    p.add_argument("--skip-distilroberta", action="store_true", help="Skip DistilRoBERTa experiments.")
    p.add_argument("--skip-finetuned-bert", action="store_true", help="Skip fine-tuned BERT experiments.")
    p.add_argument("--skip-cross-encoder", action="store_true", help="Skip cross-encoder re-ranking experiments.")
    p.add_argument("--ann-n-neighbors", type=int, default=30)
    p.add_argument("--w2v-vector-size", type=int, default=200)
    p.add_argument("--w2v-epochs", type=int, default=50)
    p.add_argument("--finetuned-bert-pairs-per-label", type=int, default=500)
    p.add_argument("--output", type=str, default=None,
                   help="Output file path (default: results/comparison_report.txt)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    name: str
    backend: str
    use_ann: bool
    use_expansion: bool


@dataclass
class ExperimentExtra:
    """Optional extra settings for advanced experiment configs."""
    use_cross_encoder: bool = False
    finetuned_bert_pairs_per_label: int = 500


def build_experiment_configs(
    skip_bert: bool,
    skip_ann: bool,
    skip_mpnet: bool = False,
    skip_distilroberta: bool = False,
    skip_finetuned_bert: bool = False,
    skip_cross_encoder: bool = False,
) -> list[tuple[ExperimentConfig, ExperimentExtra]]:
    configs: list[tuple[ExperimentConfig, ExperimentExtra]] = []
    default_extra = ExperimentExtra()

    configs += [
        (ExperimentConfig("W2V-Exact", "word2vec", False, False), default_extra),
        (ExperimentConfig("W2V-Exact-Expand", "word2vec", False, True), default_extra),
    ]
    if not skip_ann:
        configs += [
            (ExperimentConfig("W2V-ANN", "word2vec", True, False), default_extra),
            (ExperimentConfig("W2V-ANN-Expand", "word2vec", True, True), default_extra),
        ]

    configs += [
        (ExperimentConfig("TFIDF-W2V-Exact", "tfidf_word2vec", False, False), default_extra),
        (ExperimentConfig("TFIDF-W2V-Expand", "tfidf_word2vec", False, True), default_extra),
        (ExperimentConfig("FastText-Exact", "fasttext", False, False), default_extra),
        (ExperimentConfig("FastText-Expand", "fasttext", False, True), default_extra),
    ]
    if not skip_ann:
        configs += [
            (ExperimentConfig("TFIDF-W2V-ANN", "tfidf_word2vec", True, False), default_extra),
            (ExperimentConfig("TFIDF-W2V-ANN-Expand", "tfidf_word2vec", True, True), default_extra),
            (ExperimentConfig("FastText-ANN", "fasttext", True, False), default_extra),
            (ExperimentConfig("FastText-ANN-Expand", "fasttext", True, True), default_extra),
        ]

    if not skip_bert:
        configs.append((ExperimentConfig("BERT-Exact", "bert", False, False), default_extra))
        if not skip_ann:
            configs.append((ExperimentConfig("BERT-ANN", "bert", True, False), default_extra))

    if not skip_mpnet:
        configs.append((ExperimentConfig("MPNet-Exact", "mpnet", False, False), default_extra))
        if not skip_ann:
            configs.append((ExperimentConfig("MPNet-ANN", "mpnet", True, False), default_extra))

    if not skip_distilroberta:
        configs.append((ExperimentConfig("DistilRoBERTa-Exact", "distilroberta", False, False), default_extra))
        if not skip_ann:
            configs.append((ExperimentConfig("DistilRoBERTa-ANN", "distilroberta", True, False), default_extra))

    if not skip_finetuned_bert:
        configs.append((ExperimentConfig("FinetunedBERT-Exact", "finetuned_bert", False, False), default_extra))

    if not skip_cross_encoder and not skip_bert:
        configs.append((
            ExperimentConfig("BERT+CrossEncoder", "bert", False, False),
            ExperimentExtra(use_cross_encoder=True),
        ))

    return configs


# ---------------------------------------------------------------------------
# Running a single experiment
# ---------------------------------------------------------------------------

def run_single_experiment(
    exp: ExperimentConfig,
    extra: ExperimentExtra,
    train_texts: list[str],
    train_labels: list[int],
    query_texts: list[str],
    query_labels: list[int],
    k_values: list[int],
    label_names: dict[int, str],
    ann_n_neighbors: int,
    w2v_vector_size: int,
    w2v_epochs: int,
    seed: int,
) -> DetailedEvaluationResult:
    from search_engine.engine import SearchEngineConfig, WordEmbeddingSearchEngine
    from search_engine.evaluation import evaluate_engine_per_class, DetailedEvaluationResult

    config = SearchEngineConfig(
        embedding_backend=exp.backend,
        use_ann=exp.use_ann,
        ann_n_neighbors=ann_n_neighbors,
        w2v_vector_size=w2v_vector_size,
        w2v_epochs=w2v_epochs,
        w2v_seed=seed,
        w2v_min_count=2,
        use_cross_encoder=extra.use_cross_encoder,
        finetuned_bert_pairs_per_label=extra.finetuned_bert_pairs_per_label,
    )

    print(f"  Training {exp.name}...", end=" ", flush=True)
    t0 = time.perf_counter()
    engine = WordEmbeddingSearchEngine(config)
    engine.fit(train_texts, train_labels)
    fit_time = time.perf_counter() - t0
    print(f"fit={fit_time:.2f}s", end=" ", flush=True)

    print("Evaluating...", end=" ", flush=True)
    t1 = time.perf_counter()
    result = evaluate_engine_per_class(
        engine,
        query_texts=query_texts,
        query_labels=query_labels,
        k_values=k_values,
        label_names=label_names,
        use_query_expansion=exp.use_expansion,
    )
    eval_time = time.perf_counter() - t1
    print(f"eval={eval_time:.2f}s")

    return DetailedEvaluationResult(
        overall=result.overall,
        per_class=result.per_class,
        fit_time_seconds=fit_time,
        eval_time_seconds=eval_time,
    )


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def _pad(s: str, width: int) -> str:
    return s.ljust(width)


def format_comparison_table(
    results: dict[str, DetailedEvaluationResult],
    k_values: list[int],
) -> str:
    lines: list[str] = []
    sep = "=" * 120

    lines.append(sep)
    lines.append("COMPARATIVE EXPERIMENT RESULTS")
    lines.append(sep)

    # Header
    metric_headers = []
    for k in k_values:
        metric_headers += [f"P@{k}", f"R@{k}", f"nDCG@{k}"]
    metric_headers += ["MAP", "Fit(s)", "Eval(s)"]

    col_w = 10
    name_w = 22
    header = _pad("Config", name_w) + "".join(_pad(h, col_w) for h in metric_headers)
    lines.append("")
    lines.append("OVERALL METRICS")
    lines.append("-" * len(header))
    lines.append(header)
    lines.append("-" * len(header))

    for name, dr in results.items():
        ov = dr.overall
        vals = []
        for k in k_values:
            vals += [
                f"{ov.precision_at_k.get(k, 0):.4f}",
                f"{ov.recall_at_k.get(k, 0):.6f}",
                f"{ov.ndcg_at_k.get(k, 0):.4f}",
            ]
        vals += [
            f"{ov.map_score:.4f}",
            f"{dr.fit_time_seconds:.2f}",
            f"{dr.eval_time_seconds:.2f}",
        ]
        lines.append(_pad(name, name_w) + "".join(_pad(v, col_w) for v in vals))
    lines.append("-" * len(header))

    # Per-class breakdown
    lines.append("")
    lines.append(sep)
    lines.append("PER-CLASS BREAKDOWN")
    lines.append(sep)

    for name, dr in results.items():
        if not dr.per_class:
            continue
        lines.append(f"\n--- {name} ---")

        cls_headers = ["Class", "Count"]
        for k in k_values:
            cls_headers += [f"P@{k}", f"nDCG@{k}"]
        cls_headers.append("MAP")

        ch_line = _pad(cls_headers[0], 16) + _pad(cls_headers[1], 8)
        for h in cls_headers[2:]:
            ch_line += _pad(h, col_w)
        lines.append(ch_line)
        lines.append("-" * len(ch_line))

        for pc in dr.per_class:
            display = f"{pc.label_name} ({pc.label})"
            vals = [_pad(display, 16), _pad(str(pc.count), 8)]
            for k in k_values:
                vals += [
                    _pad(f"{pc.precision_at_k.get(k, 0):.4f}", col_w),
                    _pad(f"{pc.ndcg_at_k.get(k, 0):.4f}", col_w),
                ]
            vals.append(_pad(f"{pc.map_score:.4f}", col_w))
            lines.append("".join(vals))

    # Speed comparison
    lines.append("")
    lines.append(sep)
    lines.append("SPEED COMPARISON")
    lines.append(sep)
    speed_header = _pad("Config", name_w) + _pad("Fit (s)", 12) + _pad("Eval (s)", 12) + _pad("Total (s)", 12)
    lines.append(speed_header)
    lines.append("-" * len(speed_header))
    for name, dr in results.items():
        total = dr.fit_time_seconds + dr.eval_time_seconds
        row = _pad(name, name_w) + _pad(f"{dr.fit_time_seconds:.2f}", 12) + _pad(f"{dr.eval_time_seconds:.2f}", 12) + _pad(f"{total:.2f}", 12)
        lines.append(row)

    # Pairwise deltas (if we have at least 2 configs)
    names = list(results.keys())
    if len(names) >= 2:
        lines.append("")
        lines.append(sep)
        lines.append("PAIRWISE METRIC DELTAS (row minus column baseline)")
        lines.append(sep)

        baseline_name = names[0]
        baseline = results[baseline_name].overall
        for comp_name in names[1:]:
            comp = results[comp_name].overall
            lines.append(f"\n  {comp_name}  vs  {baseline_name}:")
            for k in k_values:
                dp = comp.precision_at_k.get(k, 0) - baseline.precision_at_k.get(k, 0)
                dn = comp.ndcg_at_k.get(k, 0) - baseline.ndcg_at_k.get(k, 0)
                lines.append(f"    k={k}: delta P@k = {dp:+.4f},  delta nDCG@k = {dn:+.4f}")
            dm = comp.map_score - baseline.map_score
            lines.append(f"    delta MAP = {dm:+.4f}")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    from search_engine.data import load_text_classification_dataset

    print("Loading dataset...")
    dataset = load_text_classification_dataset(
        dataset_name=args.dataset,
        max_train=args.max_train,
        max_test=args.max_test,
    )
    print(f"  Train: {len(dataset.train.texts)} docs")
    print(f"  Test:  {len(dataset.test.texts)} docs")

    # Sample query indices
    n_queries = min(args.eval_queries, len(dataset.test.texts))
    indices = list(range(len(dataset.test.texts)))
    random.Random(args.seed).shuffle(indices)
    query_indices = indices[:n_queries]

    query_texts = [dataset.test.texts[i] for i in query_indices]
    query_labels = [dataset.test.labels[i] for i in query_indices]

    experiments = build_experiment_configs(
        skip_bert=args.skip_bert,
        skip_ann=args.skip_ann,
        skip_mpnet=args.skip_mpnet,
        skip_distilroberta=args.skip_distilroberta,
        skip_finetuned_bert=args.skip_finetuned_bert,
        skip_cross_encoder=args.skip_cross_encoder,
    )

    print(f"\nRunning {len(experiments)} experiment(s)...\n")

    results: dict[str, DetailedEvaluationResult] = {}
    for exp, extra in experiments:
        try:
            result = run_single_experiment(
                exp=exp,
                extra=extra,
                train_texts=dataset.train.texts,
                train_labels=dataset.train.labels,
                query_texts=query_texts,
                query_labels=query_labels,
                k_values=args.k,
                label_names=dataset.label_names,
                ann_n_neighbors=args.ann_n_neighbors,
                w2v_vector_size=args.w2v_vector_size,
                w2v_epochs=args.w2v_epochs,
                seed=args.seed,
            )
            results[exp.name] = result
        except Exception as exc:
            print(f"  SKIPPED {exp.name}: {exc}")

    if not results:
        print("\nNo experiments completed successfully.")
        return

    report = format_comparison_table(results, args.k)
    print("\n" + report)

    output_path = args.output
    if output_path is None:
        results_dir = PROJECT_ROOT / "results"
        results_dir.mkdir(exist_ok=True)
        output_path = str(results_dir / "comparison_report.txt")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except RuntimeError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        raise SystemExit(1)
