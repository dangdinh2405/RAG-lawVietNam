"""LRU prompt cache for query embeddings.

Caches pre-computed query embeddings to avoid re-encoding
frequent queries through BGE-M3.
"""

from __future__ import annotations

import hashlib
import pickle
from collections import OrderedDict
from pathlib import Path

import numpy as np

from src.config import PROMPT_CACHE_MAX_SIZE, PROMPT_CACHE_PATH


class PromptCache:
    """LRU cache for query embeddings backed by disk storage."""

    def __init__(self, max_size: int = PROMPT_CACHE_MAX_SIZE):
        self.max_size = max_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def _key(self, query: str) -> str:
        """Generate a cache key from a query string."""
        return hashlib.sha256(query.encode("utf-8")).hexdigest()

    def get(self, query: str) -> np.ndarray | None:
        """Get cached embedding for a query. Returns None on miss."""
        key = self._key(query)
        if key in self._cache:
            # Move to end (most recently used)
            self._cache.move_to_end(key)
            self._hits += 1
            return self._cache[key]
        self._misses += 1
        return None

    def put(self, query: str, embedding: np.ndarray) -> None:
        """Cache an embedding for a query."""
        key = self._key(query)
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = embedding.copy()

        # Evict oldest if over capacity
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    def save(self, path: str | Path | None = None) -> None:
        """Persist cache to disk."""
        if path is None:
            path = PROMPT_CACHE_PATH
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "cache": {k: v for k, v in self._cache.items()},
            "hits": self._hits,
            "misses": self._misses,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str | Path | None = None) -> None:
        """Load cache from disk."""
        if path is None:
            path = PROMPT_CACHE_PATH
        path = Path(path)
        if not path.exists():
            return

        with open(path, "rb") as f:
            state = pickle.load(f)

        self._cache = OrderedDict(state["cache"])
        self._hits = state.get("hits", 0)
        self._misses = state.get("misses", 0)

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    @property
    def size(self) -> int:
        return len(self._cache)
