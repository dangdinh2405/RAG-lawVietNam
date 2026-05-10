"""A/B testing framework for retrieval configuration comparison.

Compares two retrieval configurations on identical queries
and reports statistical significance.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy import stats

from src.pipeline.retrieval import RetrievalPipeline, build_retrieval_pipeline
from src.pipeline.evaluation import run_full_evaluation, print_evaluation_report
from src.evaluation.ground_truth import load_ground_truth


def run_ab_test(
    pipeline_a: RetrievalPipeline,
    pipeline_b: RetrievalPipeline,
    test_queries: list[dict],
    top_k: int = 10,
) -> dict[str, Any]:
    """Compare two retrieval pipelines on the same test set.

    Computes per-query metrics for each pipeline and runs
    a two-sided paired t-test to check for significant differences.

    Args:
        pipeline_a: Baseline pipeline.
        pipeline_b: Candidate pipeline.
        test_queries: List of query dicts with ground truth.
        top_k: Results per query.

    Returns:
        Dict with comparison results.
    """
    print("\nEvaluating Pipeline A (baseline)...")
    results_a = run_full_evaluation(pipeline_a, test_queries, top_k)

    print("\nEvaluating Pipeline B (candidate)...")
    results_b = run_full_evaluation(pipeline_b, test_queries, top_k)

    # Compare metrics
    comparison = {
        "metrics_a": results_a["metrics"],
        "metrics_b": results_b["metrics"],
        "delta": {},
        "significant": {},
    }

    for metric in results_a["metrics"]:
        delta = results_b["metrics"][metric] - results_a["metrics"][metric]
        comparison["delta"][metric] = delta
        comparison["significant"][metric] = delta > 0

    # Per-query statistical test for MRR/NDCG
    per_query_a = {qid: r for qid, r in results_a.get("per_query", {}).items()}
    per_query_b = {qid: r for qid, r in results_b.get("per_query", {}).items()}

    # Paired t-test on MRR per query
    mrr_a_list = []
    mrr_b_list = []
    for qid in per_query_a:
        if qid in per_query_b:
            hits_a = per_query_a[qid].get("hit_positions", [])
            hits_b = per_query_b[qid].get("hit_positions", [])
            mrr_a = 1.0 / hits_a[0] if hits_a else 0.0
            mrr_b = 1.0 / hits_b[0] if hits_b else 0.0
            mrr_a_list.append(mrr_a)
            mrr_b_list.append(mrr_b)

    if len(mrr_a_list) >= 5:
        t_stat, p_value = stats.ttest_rel(mrr_b_list, mrr_a_list)
        comparison["ttest"] = {
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "significant_at_05": p_value < 0.05,
        }

    return comparison


def print_ab_report(comparison: dict) -> None:
    """Print formatted A/B test report."""
    print("\n" + "=" * 60)
    print("A/B TEST RESULTS")
    print("=" * 60)

    print(f"\n{'Metric':20s} {'Baseline':>10s} {'Candidate':>10s} {'Delta':>10s} {'Winner':>10s}")
    print("-" * 60)
    for metric in comparison["metrics_a"]:
        a = comparison["metrics_a"][metric]
        b = comparison["metrics_b"][metric]
        d = comparison["delta"][metric]
        winner = "B" if d > 0 else ("A" if d < 0 else "TIE")
        print(f"{metric:20s} {a:>10.4f} {b:>10.4f} {d:>+10.4f} {winner:>10s}")

    ttest = comparison.get("ttest")
    if ttest:
        sig = "✓ SIGNIFICANT" if ttest["significant_at_05"] else "✗ not significant"
        print(f"\nPaired t-test: t={ttest['t_statistic']:.3f}, p={ttest['p_value']:.4f} — {sig}")
