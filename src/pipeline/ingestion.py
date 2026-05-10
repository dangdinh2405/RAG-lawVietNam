"""End-to-end data ingestion pipeline.

Orchestrates: load → preprocess → parse → chunk → embed → index → graph
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))


def run_ingestion(
    active_only: bool = True,
    skip_embeddings: bool = False,
    skip_bm25: bool = False,
    skip_graph: bool = False,
):
    """Run the full data ingestion pipeline.

    Args:
        active_only: Only process documents with 'In effect' status.
        skip_embeddings: Skip BGE-M3 embedding generation (slow).
        skip_bm25: Skip BM25 index building.
        skip_graph: Skip knowledge graph construction.
    """
    from src.data.loader import load_corpus
    from src.data.preprocessor import clean_text
    from src.data.chunker import chunk_corpus
    from src.config import CHUNKS_PATH

    # ── 1. Load & preprocess ──────────────────────
    print("=" * 60)
    print("STEP 1: Loading corpus")
    print("=" * 60)
    corpus = load_corpus(active_only=active_only)

    print("\n" + "=" * 60)
    print("STEP 2: Preprocessing text")
    print("=" * 60)
    corpus["content"] = corpus["content"].apply(clean_text)

    # ── 2. Chunk ───────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: Parsing structure & chunking")
    print("=" * 60)
    all_chunks, chunks_df = chunk_corpus(corpus, save=True)

    # ── 3. Embed ───────────────────────────────────
    if not skip_embeddings:
        print("\n" + "=" * 60)
        print("STEP 4: Generating BGE-M3 embeddings")
        print("=" * 60)
        from src.indexing.embeddings import embed_corpus, load_model

        model = load_model()
        texts = chunks_df["text"].tolist()
        embeddings = []
        from src.indexing.embeddings import encode_chunks
        import numpy as np

        embeddings = encode_chunks(texts, model)

        from src.config import EMBEDDINGS_DIR
        emb_path = EMBEDDINGS_DIR / "chunk_embeddings.npy"
        ids_path = EMBEDDINGS_DIR / "chunk_ids.npy"
        np.save(emb_path, embeddings)
        np.save(ids_path, chunks_df["chunk_id"].values)
        print(f"Embeddings saved: {emb_path} ({embeddings.nbytes / 1e9:.1f} GB)")

        # ── 4. FAISS ───────────────────────────────
        print("\n" + "=" * 60)
        print("STEP 5: Building FAISS index")
        print("=" * 60)
        from src.indexing.vector_store import build_faiss_index
        build_faiss_index(embeddings, save=True)
        del embeddings
        gc.collect()

    # ── 5. BM25 ────────────────────────────────────
    if not skip_bm25:
        print("\n" + "=" * 60)
        print("STEP 6: Building BM25 index")
        print("=" * 60)
        from src.indexing.bm25_index import BM25Index

        bm25 = BM25Index()
        bm25.build(
            chunks_df["text"].tolist(),
            chunks_df["chunk_id"].values,
        )
        bm25.save()
        del bm25
        gc.collect()

    # ── 6. Knowledge Graph ─────────────────────────
    if not skip_graph:
        print("\n" + "=" * 60)
        print("STEP 7: Building Knowledge Graph")
        print("=" * 60)
        from src.graph.knowledge_graph import build_knowledge_graph
        build_knowledge_graph(corpus, chunks_df, save=True)

    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print(f"  Documents: {len(corpus):,}")
    print(f"  Chunks: {len(chunks_df):,}")
    print(f"  Chunks path: {CHUNKS_PATH}")

    return corpus, chunks_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run RAG data ingestion pipeline")
    parser.add_argument("--all-docs", action="store_true", help="Include expired docs")
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--skip-bm25", action="store_true")
    parser.add_argument("--skip-graph", action="store_true")
    args = parser.parse_args()

    run_ingestion(
        active_only=not args.all_docs,
        skip_embeddings=args.skip_embeddings,
        skip_bm25=args.skip_bm25,
        skip_graph=args.skip_graph,
    )
