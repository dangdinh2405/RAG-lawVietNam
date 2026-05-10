"""BM25 lexical (sparse) retrieval index.

Uses rank_bm25 for exact keyword matching, critical for legal document
retrieval where precise document numbers and terminology must be matched.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import BM25_K1, BM25_B, INDICES_DIR


def vietnamese_tokenize(text: str) -> list[str]:
    """Simple Vietnamese-aware tokenizer.

    Splits on whitespace and punctuation while preserving Vietnamese
    diacritic characters. Also handles legal document number patterns.

    Args:
        text: Input text to tokenize.

    Returns:
        List of lowercase tokens.
    """
    # Normalize
    text = text.lower().strip()
    # Split on non-Vietnamese-alphanumeric characters
    # but preserve Vietnamese diacritics and numbers
    tokens = re.findall(r"[a-zàáảãạâầấẩẫậăằắẳẵặèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựđ0-9]+", text)
    # Filter out very short tokens (single chars except numbers and 'đ')
    tokens = [t for t in tokens if len(t) > 1 or t.isdigit() or t == "đ"]
    return tokens


class BM25Index:
    """Wrapper around BM25Okapi with save/load and batch search."""

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B):
        self.k1 = k1
        self.b = b
        self.model: BM25Okapi | None = None
        self.corpus: list[str] | None = None
        self.chunk_ids: np.ndarray | None = None

    def build(self, texts: list[str], chunk_ids: np.ndarray) -> "BM25Index":
        """Build the BM25 index from chunk texts.

        Args:
            texts: List of chunk text strings.
            chunk_ids: Corresponding chunk IDs.

        Returns:
            self for chaining.
        """
        print(f"Tokenizing {len(texts):,} documents for BM25...")
        self.corpus = [vietnamese_tokenize(t) for t in texts]
        self.chunk_ids = chunk_ids

        print(f"Building BM25Okapi (k1={self.k1}, b={self.b})...")
        self.model = BM25Okapi(self.corpus, k1=self.k1, b=self.b)

        # Compute average doc length for diagnostics
        avg_len = np.mean([len(doc) for doc in self.corpus])
        print(f"  BM25 built. Avg doc length: {avg_len:.0f} tokens")
        return self

    def search(self, query: str, top_k: int = 200) -> tuple[list[str], list[float]]:
        """Search BM25 for a single query.

        Args:
            query: Search query string.
            top_k: Number of results to return.

        Returns:
            (list of chunk_ids, list of BM25 scores) — higher score = more relevant.
        """
        if self.model is None:
            raise RuntimeError("BM25 index not built. Call build() first.")

        tokenized = vietnamese_tokenize(query)
        scores = self.model.get_scores(tokenized)

        # Get top-k indices
        if len(scores) > top_k:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        else:
            top_indices = np.argsort(scores)[::-1]

        result_ids = [self.chunk_ids[i] for i in top_indices]
        result_scores = [float(scores[i]) for i in top_indices]

        return result_ids, result_scores

    def batch_search(
        self, queries: list[str], top_k: int = 200
    ) -> list[tuple[list[str], list[float]]]:
        """Search BM25 for multiple queries.

        Returns:
            List of (chunk_ids, scores) tuples, one per query.
        """
        return [self.search(q, top_k) for q in queries]

    def save(self, path: str | Path | None = None) -> None:
        """Save BM25 index to disk via pickle."""
        if path is None:
            path = INDICES_DIR / "bm25_index.pkl"
        path = Path(path)
        state = {
            "k1": self.k1,
            "b": self.b,
            "corpus": self.corpus,
            "chunk_ids": self.chunk_ids,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        print(f"BM25 index saved to {path}")

    @classmethod
    def load(cls, path: str | Path | None = None) -> "BM25Index":
        """Load a saved BM25 index."""
        if path is None:
            path = INDICES_DIR / "bm25_index.pkl"
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No BM25 index at {path}")

        with open(path, "rb") as f:
            state = pickle.load(f)

        idx = cls(k1=state["k1"], b=state["b"])
        idx.corpus = state["corpus"]
        idx.chunk_ids = state["chunk_ids"]
        idx.model = BM25Okapi(idx.corpus, k1=idx.k1, b=idx.b)
        print(f"BM25 index loaded from {path}")
        return idx
