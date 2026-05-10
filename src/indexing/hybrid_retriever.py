"""Two-stage hybrid retrieval: BM25 + BGE-M3 dense with alpha-fusion.

Stage 1: Parallel BM25 (sparse) and FAISS (dense) retrieval
Stage 2: Candidate fusion via alpha-weighted score normalization
"""

from __future__ import annotations

import numpy as np
import faiss

from src.config import (
    HYBRID_ALPHA,
    HYBRID_TOP_K_RETRIEVE,
    DENSE_TOP_K,
    SPARSE_TOP_K,
)
from src.indexing.embeddings import encode_queries, load_model
from src.indexing.vector_store import search_faiss
from src.indexing.bm25_index import BM25Index


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize scores to [0, 1] range.

    Args:
        scores: Raw scores array. For BM25 (higher=better) and FAISS L2
                distances, we convert distances to similarities first.
    """
    s = np.asarray(scores, dtype=np.float64)
    s_min, s_max = s.min(), s.max()
    if s_max - s_min < 1e-9:
        return np.ones_like(s) * 0.5
    return (s - s_min) / (s_max - s_min)


def l2_to_similarity(distances: np.ndarray) -> np.ndarray:
    """Convert L2 distances to similarity scores [0, 1].

    Uses exponential decay: sim = exp(-dist). Smaller distance → higher similarity.
    """
    return np.exp(-np.asarray(distances, dtype=np.float64))


def alpha_fusion(
    dense_ids: list[str],
    dense_scores: np.ndarray,
    sparse_ids: list[str],
    sparse_scores: np.ndarray,
    alpha: float = HYBRID_ALPHA,
    top_k: int = HYBRID_TOP_K_RETRIEVE,
) -> tuple[list[str], list[float]]:
    """Fuse dense and sparse results using weighted score combination.

    Score_fused = alpha * score_dense_norm + (1-alpha) * score_sparse_norm

    Args:
        dense_ids: Chunk IDs from dense (FAISS) search.
        dense_scores: Similarity scores from dense search (higher=better).
        sparse_ids: Chunk IDs from sparse (BM25) search.
        sparse_scores: BM25 scores (higher=better).
        alpha: Weight for dense scores (0-1).
        top_k: Number of final candidates.

    Returns:
        (merged_ids, merged_scores) sorted by fused score descending.
    """
    # Normalize scores
    dense_norm = normalize_scores(dense_scores)
    sparse_norm = normalize_scores(sparse_scores)

    # Build score maps
    dense_map = {cid: dense_norm[i] for i, cid in enumerate(dense_ids)}
    sparse_map = {cid: sparse_norm[i] for i, cid in enumerate(sparse_ids)}

    # Fuse: combine scores for overlapping IDs
    all_ids = set(dense_ids) | set(sparse_ids)
    fused: dict[str, float] = {}

    for cid in all_ids:
        d_score = dense_map.get(cid, 0.0)
        s_score = sparse_map.get(cid, 0.0)
        fused[cid] = alpha * d_score + (1 - alpha) * s_score

    # Sort and take top-k
    sorted_ids = sorted(fused, key=fused.get, reverse=True)[:top_k]
    sorted_scores = [fused[cid] for cid in sorted_ids]

    return sorted_ids, sorted_scores


class HybridRetriever:
    """Two-stage hybrid retrieval combining BM25 and BGE-M3 dense search."""

    def __init__(
        self,
        bm25: BM25Index,
        faiss_index: faiss.Index | None,
        chunk_ids: np.ndarray,
        alpha: float = HYBRID_ALPHA,
        dense_top_k: int = DENSE_TOP_K,
        sparse_top_k: int = SPARSE_TOP_K,
        fusion_top_k: int = HYBRID_TOP_K_RETRIEVE,
    ):
        self.bm25 = bm25
        self.faiss_index = faiss_index
        self.chunk_ids = chunk_ids
        self.alpha = alpha
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.fusion_top_k = fusion_top_k
        self._model = None
        self._has_dense = faiss_index is not None

    @property
    def model(self):
        """Lazy-load the embedding model."""
        if self._model is None and self._has_dense:
            self._model = load_model()
        return self._model

    def retrieve(self, query: str) -> tuple[list[str], list[float]]:
        """Run hybrid retrieval for a single query."""
        # ── Sparse search ─────────────────────────
        # Always run BM25 first (fast, always available)
        sparse_ids, sparse_scores = self.bm25.search(query, self.sparse_top_k)

        if self._has_dense and self.faiss_index is not None:
            # ── Dense search ──────────────────────
            query_emb = encode_queries([query], self.model)
            distances, faiss_indices = search_faiss(
                query_emb, self.faiss_index, self.dense_top_k
            )
            dense_similarities = l2_to_similarity(distances[0])
            dense_ids = [str(self.chunk_ids[idx]) for idx in faiss_indices[0]]

            # ── Alpha fusion ──────────────────────
            return alpha_fusion(
                dense_ids, dense_similarities,
                sparse_ids, np.array(sparse_scores),
                alpha=self.alpha,
                top_k=self.fusion_top_k,
            )
        else:
            # BM25-only mode
            return sparse_ids[:self.fusion_top_k], sparse_scores[:self.fusion_top_k]

    def batch_retrieve(
        self, queries: list[str]
    ) -> list[tuple[list[str], list[float]]]:
        """Run hybrid retrieval for multiple queries."""
        results = []
        for query in queries:
            results.append(self.retrieve(query))
        return results
