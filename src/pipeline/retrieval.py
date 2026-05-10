"""Full retrieval pipeline: hybrid + rerank + graph enhancement."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))


class RetrievalPipeline:
    """Complete retrieval pipeline combining all stages.

    Stage 1: Hybrid retrieval (BGE-M3 + BM25, alpha fusion)
    Stage 2: Cross-encoder re-ranking
    Stage 3 (optional): Graph enhancement via citation traversal
    """

    def __init__(
        self,
        hybrid_retriever,
        reranker,
        graph=None,
        chunks_df=None,
    ):
        self.hybrid = hybrid_retriever
        self.reranker = reranker
        self.graph = graph
        self.chunks_df = chunks_df

        # Build chunk lookup: chunk_id → text
        self._text_lookup: dict[str, str] = {}
        if chunks_df is not None:
            for _, row in chunks_df.iterrows():
                self._text_lookup[str(row["chunk_id"])] = str(row["text"])

    def get_chunk_texts(self, chunk_ids: list[str]) -> list[str]:
        """Get full chunk texts for given IDs."""
        return [self._text_lookup.get(cid, "") for cid in chunk_ids]

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_graph: bool = True,
    ) -> list[dict]:
        """Run the full retrieval pipeline for a single query.

        Args:
            query: Natural language query.
            top_k: Number of final results.
            use_graph: Whether to use graph enhancement.

        Returns:
            List of dicts with keys: chunk_id, text, score, lineage, metadata.
        """
        # Stage 1: Hybrid retrieval
        candidate_ids, candidate_scores = self.hybrid.retrieve(query)

        if not candidate_ids:
            return []

        # Stage 2: Cross-encoder re-ranking
        candidate_texts = self.get_chunk_texts(candidate_ids)
        # Truncate long texts to avoid OOM (XLM-RoBERTa max 512 tokens ≈ ~2000 chars)
        candidate_texts = [t[:2000] if len(t) > 2000 else t for t in candidate_texts]

        try:
            reranked_ids, reranked_scores = self.reranker.rerank(
                query, candidate_texts, candidate_ids, top_k=top_k
            )
        except RuntimeError as e:
            print(f"  Reranker OOM: {e}. Falling back to hybrid-only scores.")
            # Fallback: use hybrid scores directly (no reranking)
            reranked_ids = candidate_ids[:top_k]
            reranked_scores = candidate_scores[:top_k]

        # Stage 3 (optional): Graph enhancement
        if use_graph and self.graph is not None:
            from src.graph.graph_retriever import find_related_chunks, filter_active_chunks
            reranked_ids = filter_active_chunks(self.graph, reranked_ids)
            extra_ids = find_related_chunks(self.graph, reranked_ids)
            if extra_ids:
                # Add graph-found chunks to the end of results
                existing = set(reranked_ids)
                for eid in extra_ids:
                    if eid not in existing and len(reranked_ids) < top_k + 5:
                        reranked_ids.append(eid)

        # Build result dicts
        results = []
        for cid in reranked_ids[:top_k]:
            text = self._text_lookup.get(cid, "")
            lineage = {}
            if self.chunks_df is not None:
                match = self.chunks_df[self.chunks_df["chunk_id"] == cid]
                if len(match) > 0:
                    lineage = match.iloc[0].get("lineage", {})
            results.append({
                "chunk_id": cid,
                "text": text,
                "lineage": lineage,
            })

        return results

    def batch_retrieve(
        self,
        queries: list[str],
        top_k: int = 10,
        use_graph: bool = True,
    ) -> list[list[dict]]:
        """Run retrieval for multiple queries."""
        return [self.retrieve(q, top_k, use_graph) for q in queries]


def build_retrieval_pipeline(
    chunks_df=None,
    load_graph: bool = True,
) -> RetrievalPipeline:
    """Build and return a fully initialized RetrievalPipeline.

    Args:
        chunks_df: DataFrame of chunks (loads from cache if None).
        load_graph: Whether to load the knowledge graph.

    Returns:
        Ready-to-use RetrievalPipeline.
    """
    from src.data.chunker import load_chunks
    from src.indexing.embeddings import load_embeddings, load_model
    from src.indexing.vector_store import load_faiss_index
    from src.indexing.bm25_index import BM25Index
    from src.indexing.hybrid_retriever import HybridRetriever
    from src.reranking.cross_encoder import CrossEncoderReranker

    if chunks_df is None:
        chunks_df = load_chunks()

    # Load/init indices
    bm25 = BM25Index.load()

    try:
        faiss_idx = load_faiss_index()
        _, chunk_ids = load_embeddings()
        has_dense = True
    except FileNotFoundError:
        print("  FAISS/embeddings not found, using BM25-only mode")
        faiss_idx = None
        chunk_ids = bm25.chunk_ids
        has_dense = False

    if has_dense:
        hybrid = HybridRetriever(bm25, faiss_idx, chunk_ids)
    else:
        hybrid = HybridRetriever(bm25, None, chunk_ids)
    reranker = CrossEncoderReranker()

    graph = None
    if load_graph:
        try:
            from src.graph.knowledge_graph import load_knowledge_graph
            graph = load_knowledge_graph()
        except FileNotFoundError:
            print("Knowledge graph not found, continuing without it.")

    return RetrievalPipeline(hybrid, reranker, graph, chunks_df)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run RAG retrieval pipeline")
    parser.add_argument("query", nargs="?", help="Query string")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--no-graph", action="store_true")
    args = parser.parse_args()

    pipeline = build_retrieval_pipeline(load_graph=not args.no_graph)

    if args.query:
        results = pipeline.retrieve(args.query, top_k=args.top_k, use_graph=not args.no_graph)
        for i, r in enumerate(results):
            print(f"\n--- Result {i+1} ---")
            print(f"ID: {r['chunk_id']}")
            print(f"Text: {r['text'][:300]}...")
    else:
        # Interactive mode
        print("RAG Retrieval Pipeline ready. Enter queries (Ctrl+C to exit):")
        try:
            while True:
                q = input("\nQuery> ").strip()
                if not q:
                    continue
                results = pipeline.retrieve(q, top_k=args.top_k, use_graph=not args.no_graph)
                for i, r in enumerate(results):
                    lineage_str = " > ".join(
                        f"{k}={v}" for k, v in r.get("lineage", {}).items()
                        if v and k in ("document_number", "article")
                    )
                    print(f"  {i+1}. [{lineage_str}]")
                    print(f"     {r['text'][:150]}...")
        except (KeyboardInterrupt, EOFError):
            print("\nDone.")
