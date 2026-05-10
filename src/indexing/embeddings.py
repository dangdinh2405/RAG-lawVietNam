"""BGE-M3 embedding generation with MPS support for Apple Silicon.

Generates dense vector embeddings for all chunks using BAAI/bge-m3.
Supports batch processing with memory-efficient float16 storage.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import (
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MAX_LENGTH,
    EMBEDDING_DIM,
    EMBEDDINGS_DIR,
    CHUNKS_PATH,
)
from src.data.chunker import load_chunks

# ── Special tokens for BGE-M3 queries ───────────────────────────────
QUERY_INSTRUCTION = ""  # Not needed for multilingual-MiniLM


def load_model() -> SentenceTransformer:
    """Load BGE-M3 model, preferring MPS on Apple Silicon."""
    device = EMBEDDING_DEVICE
    if device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU")
        device = "cpu"

    print(f"Loading {EMBEDDING_MODEL} on {device}...")
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    # MiniLM native max_position_embeddings is 512; use 256 for safety on MPS
    model.max_seq_length = 256
    print(f"  Model loaded. Dim={model.get_embedding_dimension()}, max_seq_len=256")
    return model


def encode_queries(queries: list[str], model: SentenceTransformer) -> np.ndarray:
    """Encode search queries with BGE-M3 query instruction prefix.

    Args:
        queries: List of query strings.
        model: Loaded SentenceTransformer model.

    Returns:
        numpy array of shape (len(queries), EMBEDDING_DIM) in float32.
    """
    if isinstance(queries, str):
        queries = [queries]

    prefixed = [QUERY_INSTRUCTION + q for q in queries]

    with torch.no_grad():
        embeddings = model.encode(
            prefixed,
            batch_size=EMBEDDING_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    return embeddings.astype(np.float32)


def encode_chunks(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> np.ndarray:
    """Encode chunk texts into dense embeddings.

    Chunks already have lineage prepended, so no additional prefix needed.

    Args:
        texts: List of chunk text strings (with lineage prefix).
        model: Loaded SentenceTransformer model.
        batch_size: Batch size for inference.

    Returns:
        numpy array of shape (len(texts), EMBEDDING_DIM) in float16.
    """
    embeddings_list = []

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding chunks"):
            batch = texts[i:i + batch_size]
            # Truncate long texts to ~1024 chars (~256 tokens for Vietnamese)
            batch = [t[:4096] for t in batch]
            emb = model.encode(
                batch,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            embeddings_list.append(emb.astype(np.float16))

            # Free MPS memory periodically
            if i % (batch_size * 50) == 0 and EMBEDDING_DEVICE == "mps":
                torch.mps.empty_cache()

    return np.concatenate(embeddings_list, axis=0)


def embed_corpus(
    chunks_df=None,
    model: SentenceTransformer | None = None,
    save: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate embeddings for all chunks in the corpus.

    Args:
        chunks_df: DataFrame with chunk records (loads from cache if None).
        model: Pre-loaded model (loads fresh if None).
        save: If True, save embeddings to disk.

    Returns:
        (embeddings array float16, chunk_ids array)
    """
    if chunks_df is None:
        chunks_df = load_chunks()

    if model is None:
        model = load_model()

    texts = chunks_df["text"].tolist()
    chunk_ids = chunks_df["chunk_id"].values

    print(f"Embedding {len(texts):,} chunks...")
    embeddings = encode_chunks(texts, model)

    if save:
        emb_path = EMBEDDINGS_DIR / "chunk_embeddings.npy"
        ids_path = EMBEDDINGS_DIR / "chunk_ids.npy"
        np.save(emb_path, embeddings)
        np.save(ids_path, chunk_ids)
        print(f"Embeddings saved: {emb_path} ({embeddings.nbytes / 1e9:.1f} GB)")
        print(f"Chunk IDs saved: {ids_path}")

    return embeddings, chunk_ids


def load_embeddings() -> tuple[np.ndarray, np.ndarray]:
    """Load pre-computed embeddings from disk."""
    emb_path = EMBEDDINGS_DIR / "chunk_embeddings.npy"
    ids_path = EMBEDDINGS_DIR / "chunk_ids.npy"
    if not emb_path.exists() or not ids_path.exists():
        raise FileNotFoundError("Embeddings not found. Run embed_corpus first.")
    return np.load(emb_path), np.load(ids_path)
