"""Evaluation metrics using ranx library.

Computes MRR@10, NDCG@10, Hit Rate@10, Recall@10
with Numba-accelerated computation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ranx import evaluate, Qrels, Run

from src.config import EVAL_METRICS, EVAL_K


def build_run_from_results(
    query_results: dict[str, list[tuple[str, float]]],
    run_name: str = "legal_rag",
) -> Run:
    """Build a ranx Run object from retrieval results.

    Args:
        query_results: Dict mapping query_id → list of (chunk_id, score) tuples.
        run_name: Name for this run configuration.

    Returns:
        ranx.Run object.
    """
    run_dict: dict[str, dict[str, float]] = {}

    for qid, results in query_results.items():
        doc_scores: dict[str, float] = {}
        for rank, (doc_id, score) in enumerate(results):
            # ranx expects scores; use rank-based scoring if scores unavailable
            doc_scores[str(doc_id)] = score if score else 1.0 / (rank + 1)
        run_dict[str(qid)] = doc_scores

    return Run(run_dict, name=run_name)


def build_qrels_from_ground_truth(
    ground_truth: dict[str, list[str]],
) -> Qrels:
    """Build ranx Qrels from ground truth data.

    Args:
        ground_truth: Dict mapping query_id → list of relevant chunk_ids.

    Returns:
        ranx.Qrels object with binary relevance (0/1).
    """
    qrels_dict: dict[str, dict[str, int]] = {}

    for qid, relevant_ids in ground_truth.items():
        doc_rel: dict[str, int] = {}
        for doc_id in relevant_ids:
            doc_rel[str(doc_id)] = 1
        qrels_dict[str(qid)] = doc_rel

    return Qrels(qrels_dict)


def evaluate_retrieval(
    run: Run,
    qrels: Qrels,
    metrics: list[str] | None = None,
) -> dict[str, float]:
    """Evaluate retrieval performance.

    Args:
        run: ranx Run object with retrieval results.
        qrels: ranx Qrels object with ground truth relevance.
        metrics: List of metric strings (e.g., ["mrr@10", "ndcg@10"]).

    Returns:
        Dict mapping metric_name → score.
    """
    if metrics is None:
        metrics = EVAL_METRICS

    results = evaluate(qrels, run, metrics)
    return results


def run_full_evaluation(
    pipeline,
    queries: list[dict],
    top_k: int = EVAL_K,
) -> dict[str, Any]:
    """Run a complete evaluation of the retrieval pipeline.

    Args:
        pipeline: RetrievalPipeline instance.
        queries: List of dicts with keys: query_id, query_text, relevant_chunk_ids.
        top_k: Number of results per query.

    Returns:
        Dict with keys: metrics, run, qrels, per_query_results.
    """
    # Run retrieval for all queries
    query_results: dict[str, list[tuple[str, float]]] = {}
    ground_truth: dict[str, list[str]] = {}

    for q in queries:
        qid = str(q["query_id"])
        qtext = q["query_text"]

        results = pipeline.retrieve(qtext, top_k=top_k)
        query_results[qid] = [
            (r["chunk_id"], 1.0 / (i + 1))  # Rank-based scoring
            for i, r in enumerate(results)
        ]
        ground_truth[qid] = [str(gt) for gt in q.get("relevant_chunk_ids", [])]

    # Build ranx objects
    run = build_run_from_results(query_results)
    qrels = build_qrels_from_ground_truth(ground_truth)

    # Compute metrics
    metrics = evaluate_retrieval(run, qrels)

    # Per-query analysis
    per_query = {}
    for qid in query_results:
        retrieved_ids = [cid for cid, _ in query_results[qid]]
        relevant = set(ground_truth.get(qid, []))
        hits = [cid for cid in retrieved_ids if cid in relevant]
        per_query[qid] = {
            "num_retrieved": len(retrieved_ids),
            "num_relevant_total": len(relevant),
            "num_hits": len(hits),
            "hit_positions": [retrieved_ids.index(h) + 1 for h in hits],
        }

    return {
        "metrics": metrics,
        "run": run,
        "qrels": qrels,
        "per_query": per_query,
    }


def print_evaluation_report(eval_results: dict) -> None:
    """Print a formatted evaluation report."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    metrics = eval_results.get("metrics", {})
    for metric, score in metrics.items():
        bar = "█" * int(score * 40)
        print(f"  {metric:20s}: {score:.4f}  {bar}")

    per_query = eval_results.get("per_query", {})
    if per_query:
        # Aggregate per-query stats
        n_queries = len(per_query)
        total_relevant = sum(p["num_relevant_total"] for p in per_query.values())
        total_hits = sum(p["num_hits"] for p in per_query.values())
        hit_rate = total_hits / max(total_relevant, 1)

        print(f"\n  Queries evaluated: {n_queries}")
        print(f"  Total relevant docs: {total_relevant}")
        print(f"  Total hits (in top-K): {total_hits}")
        print(f"  Aggregate hit rate: {hit_rate:.4f}")
