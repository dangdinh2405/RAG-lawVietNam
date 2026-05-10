"""Cross-Encoder re-ranking for Stage 2 retrieval.

Uses BGE-Reranker-v2-m3 to perform fine-grained relevance scoring
between the query and each candidate chunk from Stage 1.
"""

from __future__ import annotations

import torch
import numpy as np
from tqdm import tqdm

from src.config import (
    RERANKER_MODEL,
    RERANK_TOP_K,
    RERANK_BATCH_SIZE,
    RERANK_INPUT_TOP_K,
)


class CrossEncoderReranker:
    """Cross-encoder re-ranker for Stage 2 retrieval refinement.

    Takes top-K candidates from hybrid retrieval and re-ranks them
    using word-level attention between query and document.
    """

    def __init__(
        self,
        model_name: str = RERANKER_MODEL,
        device: str = "mps",
        top_k: int = RERANK_TOP_K,
        batch_size: int = RERANK_BATCH_SIZE,
    ):
        self.model_name = model_name
        self.top_k = top_k
        self.batch_size = batch_size
        self.device = device

        if device == "mps" and not torch.backends.mps.is_available():
            print("MPS not available, falling back to CPU for reranker")
            self.device = "cpu"

        self._model = None

    @property
    def model(self):
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            print(f"Loading reranker {self.model_name} on {self.device}...")
            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=512,  # XLM-RoBERTa native limit
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[str],
        candidate_ids: list[str],
        top_k: int | None = None,
    ) -> tuple[list[str], list[float]]:
        """Re-rank candidate chunks for a single query.

        Args:
            query: The search query.
            candidates: List of chunk texts (with lineage prefixes).
            candidate_ids: Corresponding chunk IDs.
            top_k: Number of results to return (defaults to RERANK_TOP_K).

        Returns:
            (reranked_ids, reranked_scores) — sorted by relevance descending.
        """
        if top_k is None:
            top_k = self.top_k

        if not candidates:
            return [], []

        # Limit input size
        candidates = candidates[:RERANK_INPUT_TOP_K]
        candidate_ids = candidate_ids[:RERANK_INPUT_TOP_K]

        # Create query-document pairs
        pairs = [(query, doc) for doc in candidates]

        # Batch inference
        with torch.no_grad():
            scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )

        # Sort by score descending
        indices = np.argsort(scores)[::-1][:top_k]
        reranked_ids = [candidate_ids[i] for i in indices]
        reranked_scores = [float(scores[i]) for i in indices]

        if self.device == "mps":
            torch.mps.empty_cache()

        return reranked_ids, reranked_scores

    def batch_rerank(
        self,
        queries: list[str],
        candidates_list: list[list[str]],
        candidate_ids_list: list[list[str]],
        top_k: int | None = None,
    ) -> list[tuple[list[str], list[float]]]:
        """Re-rank for multiple queries.

        Args:
            queries: List of query strings.
            candidates_list: List of candidate text lists.
            candidate_ids_list: List of candidate ID lists.
            top_k: Results per query.

        Returns:
            List of (reranked_ids, reranked_scores) tuples.
        """
        results = []
        for q, docs, ids in zip(queries, candidates_list, candidate_ids_list):
            results.append(self.rerank(q, docs, ids, top_k))
        return results
