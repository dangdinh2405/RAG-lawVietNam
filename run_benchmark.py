"""Benchmark script: Run full pipeline and report metrics.

Usage: conda run -n eris python run_benchmark.py [--docs N] [--skip-embeddings]
"""

import sys
import gc
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


def main(n_docs: int = 50_000, skip_embeddings: bool = False):
    print("=" * 60)
    print(f"RAG BENCHMARK — {n_docs:,} documents")
    print("=" * 60)

    # ── 1. Load & ingest ──────────────────────────
    print("\n[1/6] Loading & preprocessing...")
    t0 = time.time()

    from src.data.loader import load_corpus
    from src.data.preprocessor import clean_text
    corpus = load_corpus(active_only=True)
    corpus = corpus.head(n_docs).reset_index(drop=True)
    corpus["content"] = corpus["content"].apply(clean_text)
    print(f"  Loaded {len(corpus):,} documents in {time.time()-t0:.0f}s")

    # ── 2. Chunk ───────────────────────────────────
    print("\n[2/6] Parsing structure & chunking...")
    t0 = time.time()
    from src.data.chunker import chunk_corpus
    all_chunks, chunks_df = chunk_corpus(corpus, save=True)
    print(f"  {len(chunks_df):,} chunks in {time.time()-t0:.0f}s")

    # ── 3. BM25 index ──────────────────────────────
    print("\n[3/6] Building BM25 index...")
    t0 = time.time()
    from src.indexing.bm25_index import BM25Index
    bm25 = BM25Index()
    bm25.build(chunks_df["text"].tolist(), chunks_df["chunk_id"].values)
    bm25.save()
    print(f"  BM25 built in {time.time()-t0:.0f}s")

    # ── 4. Embeddings + FAISS ─────────────────────
    if not skip_embeddings:
        print("\n[4/6] Generating embeddings + FAISS index...")
        t0 = time.time()
        from src.indexing.embeddings import load_model, encode_chunks
        import numpy as np
        from src.config import EMBEDDINGS_DIR

        model = load_model()
        texts = chunks_df["text"].tolist()
        embeddings = encode_chunks(texts, model)

        emb_path = EMBEDDINGS_DIR / "chunk_embeddings.npy"
        ids_path = EMBEDDINGS_DIR / "chunk_ids.npy"
        np.save(emb_path, embeddings)
        np.save(ids_path, chunks_df["chunk_id"].values)

        from src.indexing.vector_store import build_faiss_index
        faiss_idx = build_faiss_index(embeddings, save=True)
        print(f"  Embeddings + FAISS in {time.time()-t0:.0f}s")
        del embeddings, model, faiss_idx
        gc.collect()
    else:
        print("\n[4/6] Skipping embeddings (using pre-computed)")

    # ── 5. Ground truth ────────────────────────────
    print("\n[5/6] Generating ground truth...")
    t0 = time.time()
    from src.generation.synthetic_data import build_ground_truth_dataset
    n_gt = min(5_000, len(chunks_df) // 5)
    train_gt, val_gt, test_gt = build_ground_truth_dataset(n_samples=n_gt, save=True)
    print(f"  Ground truth in {time.time()-t0:.0f}s")

    # ── 6. Evaluate ────────────────────────────────
    print("\n[6/6] Running evaluation...")
    t0 = time.time()

    from src.pipeline.retrieval import build_retrieval_pipeline
    pipeline = build_retrieval_pipeline(chunks_df=chunks_df, load_graph=False)

    from src.pipeline.evaluation import run_full_evaluation, print_evaluation_report
    test_queries = test_gt.to_dict("records")
    eval_results = run_full_evaluation(pipeline, test_queries[:500], top_k=10)

    print_evaluation_report(eval_results)

    print(f"\n  Evaluation in {time.time()-t0:.0f}s")

    # ── Final summary ──────────────────────────────
    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)
    metrics = eval_results["metrics"]
    for m, v in metrics.items():
        print(f"  {m}: {v:.4f}")

    return eval_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=50000)
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()
    main(n_docs=args.docs, skip_embeddings=args.skip_embeddings)
