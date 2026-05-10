"""FAISS vector store with IVF+SQ8 for memory-efficient similarity search."""

from __future__ import annotations

import numpy as np
import faiss
from pathlib import Path

from src.config import (
    INDICES_DIR,
    FAISS_INDEX_TYPE,
    FAISS_NLIST,
    FAISS_NPROBE,
    EMBEDDING_DIM,
)


def build_faiss_index(
    embeddings: np.ndarray,
    index_type: str = FAISS_INDEX_TYPE,
    nlist: int = FAISS_NLIST,
    save: bool = True,
) -> faiss.Index:
    """Build a FAISS index from chunk embeddings.

    Uses IVF with Scalar Quantization (SQ8) for memory efficiency:
    - IVF100: 100 inverted list centroids for fast search
    - SQ8: 8-bit quantization (1 byte per dimension → ~2.6GB for 2.6M chunks)

    Args:
        embeddings: float16 or float32 array of shape (N, 1024).
        index_type: FAISS index factory string.
        nlist: Number of IVF centroids.
        save: If True, save index to disk.

    Returns:
        Trained FAISS index with all vectors added.
    """
    N, d = embeddings.shape
    assert d == EMBEDDING_DIM, f"Expected {EMBEDDING_DIM} dims, got {d}"

    # Convert to float32 for FAISS (required)
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)

    print(f"Building FAISS index: {index_type}")
    print(f"  Vectors: {N:,} × {d}")
    print(f"  Memory (f32): {N * d * 4 / 1e9:.1f} GB")

    # Create index
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFScalarQuantizer(
        quantizer, d, nlist, faiss.ScalarQuantizer.QT_8bit
    )

    # Train on a subset for efficiency
    train_size = min(N, 500_000)
    print(f"  Training on {train_size:,} vectors...")
    indices = np.random.choice(N, train_size, replace=False)
    index.train(embeddings[indices])

    # Add all vectors in batches
    batch_size = 100_000
    print(f"  Adding {N:,} vectors in batches of {batch_size:,}...")
    for i in range(0, N, batch_size):
        batch = embeddings[i:i + batch_size]
        index.add(batch)
        if i % (batch_size * 10) == 0:
            print(f"    Added {min(i + batch_size, N):,}/{N:,}")

    index.nprobe = FAISS_NPROBE
    print(f"  Index built. nprobe={index.nprobe}")

    if save:
        path = INDICES_DIR / "faiss_legal.index"
        faiss.write_index(index, str(path))
        print(f"  Index saved to {path}")

    return index


def load_faiss_index() -> faiss.Index:
    """Load a saved FAISS index."""
    path = INDICES_DIR / "faiss_legal.index"
    if not path.exists():
        raise FileNotFoundError(f"No FAISS index at {path}. Run build_faiss_index first.")
    index = faiss.read_index(str(path))
    index.nprobe = FAISS_NPROBE
    return index


def search_faiss(
    query_embeddings: np.ndarray,
    index: faiss.Index,
    top_k: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Search the FAISS index for nearest neighbors.

    Args:
        query_embeddings: float32 array of shape (N_queries, d).
        index: Trained FAISS index.
        top_k: Number of results per query.

    Returns:
        (scores array shape [N_queries, top_k], indices array shape [N_queries, top_k])
        Scores are L2 distances (lower = better). Indices are positions in the index.
    """
    if query_embeddings.ndim == 1:
        query_embeddings = query_embeddings.reshape(1, -1)

    if query_embeddings.dtype != np.float32:
        query_embeddings = query_embeddings.astype(np.float32)

    distances, indices = index.search(query_embeddings, top_k)
    return distances, indices
