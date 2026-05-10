"""Thin wrapper around ranx for evaluation metrics.

Provides MRR@10, NDCG@10, Hit Rate@10, Recall@10 calculations.
"""

from ranx import evaluate, Qrels, Run
from src.config import EVAL_METRICS


def compute_metrics(run: Run, qrels: Qrels, metrics: list[str] | None = None) -> dict:
    """Compute IR metrics for a retrieval run.

    Args:
        run: ranx Run object (query_id → {doc_id: score}).
        qrels: ranx Qrels object (query_id → {doc_id: relevance}).
        metrics: List of metric strings.

    Returns:
        Dict mapping metric_name → score.
    """
    if metrics is None:
        metrics = EVAL_METRICS
    return evaluate(qrels, run, metrics)


def compute_per_query_metrics(run: Run, qrels: Qrels) -> list[dict]:
    """Compute per-query metrics for detailed analysis.

    Returns:
        List of dicts with keys: query_id, mrr@10, ndcg@10, hit_rate@10, recall@10.
    """
    results = []
    for qid in run.run:
        single_run = Run({qid: run.run[qid]})
        single_qrels = Qrels({qid: qrels.qrels.get(qid, {})})
        metrics = evaluate(single_qrels, single_run, EVAL_METRICS)
        results.append({"query_id": qid, **metrics})
    return results
