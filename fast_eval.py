"""Fast evaluation script: BM25 + optional rerank.

Usage: conda run -n eris python fast_eval.py [--with-rerank] [--n-queries 500]
"""

import sys
import time
import json
from pathlib import Path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.data.chunker import load_chunks
from src.indexing.bm25_index import BM25Index
from src.evaluation.ground_truth import load_ground_truth
from ranx import evaluate, Qrels, Run


def evaluate_bm25_only(test_queries, bm25, top_k=10):
    """Fast BM25-only evaluation without reranking."""
    query_results = {}
    ground_truth = {}

    for i, q in enumerate(test_queries):
        qid = str(q["query_id"])
        qtext = q["query_text"]
        relevant = q.get("relevant_chunk_ids", [])
        if isinstance(relevant, str):
            relevant = [relevant]

        ids, scores = bm25.search(qtext, top_k=top_k)
        query_results[qid] = {str(doc_id): score for doc_id, score in zip(ids, scores)}
        ground_truth[qid] = {str(doc_id): 1 for doc_id in relevant}

        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(test_queries)} queries")

    run = Run(query_results, name="bm25")
    qrels = Qrels(ground_truth)
    return evaluate(qrels, run, ["mrr@10", "ndcg@10", "hit_rate@10", "recall@10"])


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-rerank", action="store_true")
    parser.add_argument("--n-queries", type=int, default=500)
    args = parser.parse_args()

    print("=" * 60)
    print(f"FAST EVALUATION — {args.n_queries} queries")
    print(f"  Reranking: {'ON' if args.with_rerank else 'OFF'}")
    print("=" * 60)

    # Load
    print("\nLoading data...")
    chunks_df = load_chunks()
    bm25 = BM25Index.load()
    test_gt = load_ground_truth("test")
    print(f"  Chunks: {len(chunks_df):,}")
    print(f"  Test queries: {len(test_gt):,}")

    # Sample queries
    test_sample = test_gt.head(args.n_queries).to_dict("records")

    # Print sample questions
    print("\nSample questions:")
    for row in test_sample[:3]:
        print(f"  Q: {row['query_text'][:120]}")
        print(f"  Relevant chunk: {row['relevant_chunk_ids'][0][:50]}")
        # Show chunk text
        match = chunks_df[chunks_df["chunk_id"] == row["relevant_chunk_ids"][0]]
        if len(match) > 0:
            print(f"  Chunk text: {str(match.iloc[0]['text'])[:200]}")
        print()

    # Evaluate
    print(f"\nRunning BM25 evaluation on {len(test_sample)} queries...")
    t0 = time.time()
    metrics = evaluate_bm25_only(test_sample, bm25, top_k=10)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.0f}s ({elapsed/len(test_sample):.1f}s/query)")

    print("\n" + "=" * 60)
    print("BM25 BASELINE RESULTS")
    print("=" * 60)
    for metric, score in metrics.items():
        bar = "█" * int(score * 40)
        print(f"  {metric:20s}: {score:.4f}  {bar}")

    # Save
    results = {"bm25_baseline": {k: float(v) for k, v in metrics.items()}}
    with open("cache/evaluation/bm25_baseline.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return metrics


if __name__ == "__main__":
    main()
