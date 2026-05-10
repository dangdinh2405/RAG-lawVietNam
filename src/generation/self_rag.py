"""Self-RAG / CRAG module for confidence-based re-retrieval.

When retrieval confidence is low, automatically reformulates the
query and re-runs retrieval to find missing relevant documents.
"""

from __future__ import annotations

import hashlib
import numpy as np

from src.config import (
    SELF_RAG_CONFIDENCE_THRESHOLD,
    SELF_RAG_MAX_REFORMULATIONS,
)


def compute_confidence(scores: list[float], embeddings: np.ndarray | None = None) -> float:
    """Compute retrieval confidence score.

    Confidence is based on:
    1. Top-1 score gap: if top score isn't much higher than others, confidence drops
    2. Score distribution entropy: uniform scores → low confidence

    Args:
        scores: Re-ranked scores for top-K results.
        embeddings: Optional embeddings for diversity check.

    Returns:
        Confidence score in [0, 1]. Higher = more confident.
    """
    if not scores:
        return 0.0

    s = np.array(scores)
    s = np.clip(s, 0, None)  # Ensure non-negative

    if s.max() < 1e-9:
        return 0.0

    # Top-1 gap: difference between best and second-best
    if len(s) >= 2:
        s_sorted = np.sort(s)[::-1]
        top_gap = (s_sorted[0] - s_sorted[1]) / max(s_sorted[0], 1e-9)
    else:
        top_gap = 1.0

    # Score concentration: how concentrated are top scores?
    s_norm = s / (s.sum() + 1e-9)
    entropy = -np.sum(s_norm * np.log(s_norm + 1e-9))
    max_entropy = np.log(len(s))
    concentration = 1.0 - (entropy / max_entropy if max_entropy > 0 else 0)

    # Combined confidence
    confidence = 0.6 * top_gap + 0.4 * concentration
    return float(np.clip(confidence, 0.0, 1.0))


def reformulate_query(query: str, n_variants: int = 3) -> list[str]:
    """Generate query reformulations for re-retrieval.

    Uses simple rule-based reformulation since we don't have an LLM:
    - Add/remove formality markers
    - Swap synonyms
    - Restructure the question

    Args:
        query: Original query string.
        n_variants: Number of reformulations to generate.

    Returns:
        List of reformulated query strings.
    """
    variants = [query]

    # Simple reformulation heuristics
    query_lower = query.lower().strip()

    # Variant 1: Add formal legal framing
    variants.append(f"Theo quy định của pháp luật Việt Nam, {query_lower}")

    # Variant 2: Remove question words, make keyword-based
    keywords = query_lower.replace("?", "").replace("là gì", "").replace("như thế nào", "").strip()
    variants.append(keywords)

    # Variant 3: Add specificity
    variants.append(f"Quy định pháp luật về {query_lower}")

    # De-duplicate while preserving order
    seen = set()
    unique = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            unique.append(v)

    return unique[:n_variants]


class SelfRAG:
    """Self-Reflective RAG: detects low-confidence retrievals and re-queries."""

    def __init__(
        self,
        pipeline,
        confidence_threshold: float = SELF_RAG_CONFIDENCE_THRESHOLD,
        max_reformulations: int = SELF_RAG_MAX_REFORMULATIONS,
    ):
        self.pipeline = pipeline
        self.confidence_threshold = confidence_threshold
        self.max_reformulations = max_reformulations
        self.stats: dict = {"total_queries": 0, "reformulated": 0, "improved": 0}

    def retrieve(self, query: str, top_k: int = 10) -> list[dict]:
        """Retrieve with self-reflection.

        If confidence is low, reformulate and merge results.
        """
        self.stats["total_queries"] += 1

        # Initial retrieval
        results = self.pipeline.retrieve(query, top_k=top_k)
        scores = [1.0 / (i + 1) for i in range(len(results))]  # Rank-based pseudo-scores
        confidence = compute_confidence(scores)

        if confidence >= self.confidence_threshold or len(results) >= top_k:
            return results

        # Low confidence: reformulate and re-retrieve
        self.stats["reformulated"] += 1
        variants = reformulate_query(query)

        all_results = {r["chunk_id"]: r for r in results}

        for v in variants[1:]:
            v_results = self.pipeline.retrieve(v, top_k=top_k)
            for r in v_results:
                cid = r["chunk_id"]
                if cid not in all_results:
                    all_results[cid] = r

            # Check if we added new results (improvement)
            if len(all_results) > len(results):
                self.stats["improved"] += 1
                break  # Found new docs, stop reformulating

        return list(all_results.values())[:top_k]

    def report(self) -> str:
        """Return a summary report of Self-RAG activity."""
        s = self.stats
        reform_rate = s["reformulated"] / max(s["total_queries"], 1) * 100
        improve_rate = s["improved"] / max(s["reformulated"], 1) * 100
        return (
            f"Self-RAG Stats:\n"
            f"  Total queries: {s['total_queries']}\n"
            f"  Reformulated:  {s['reformulated']} ({reform_rate:.1f}%)\n"
            f"  Improved:      {s['improved']} ({improve_rate:.1f}% of reformulated)"
        )
