"""Knowledge graph for Vietnamese legal documents using NetworkX.

Builds a property graph from:
1. Citation edges (document A cites document B in "Căn cứ" section)
2. Hierarchy edges (chunk is PART_OF document)
3. Temporal edges (document A AMENDS/REPEALS document B via effect_status)
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import networkx as nx
import pandas as pd
from tqdm import tqdm

from src.config import GRAPH_PATH, GRAPH_MAX_TRAVERSAL_DEPTH


def extract_cited_doc_numbers(text: str) -> list[str]:
    """Extract document numbers from citation text.

    Matches patterns like:
    - Luật số 85/2015/QH13
    - Nghị định số 100/2019/NĐ-CP
    - Thông tư số 15/2022/TT-BTC
    - Quyết định số 34/2025/QĐ-UBND
    """
    pattern = re.compile(
        r'(?:Luật|Nghị\s*định|Thông\s*tư|Quyết\s*định|Nghị\s*quyết|Pháp\s*lệnh)\s+số\s+([\d]+/[\wĐ\-]+)',
        re.UNICODE | re.IGNORECASE,
    )
    return pattern.findall(text)


def build_knowledge_graph(
    corpus: pd.DataFrame,
    chunks_df: pd.DataFrame | None = None,
    save: bool = True,
) -> nx.DiGraph:
    """Build a directed property graph of legal documents.

    Node types:
      - Document: law/decree/circular node with metadata
      - Chunk: specific article/clause node

    Edge types:
      - PART_OF: chunk → document
      - CITES: document → cited_document
      - HAS_STATUS: document → effect_status

    Args:
        corpus: DataFrame with columns [id, document_number, title, content,
                effect_status, legal_type, issuing_authority, issuance_date, ...]
        chunks_df: DataFrame with chunk records (optional).
        save: If True, save to GRAPH_PATH.

    Returns:
        NetworkX DiGraph.
    """
    G = nx.DiGraph()

    # ── Build doc lookup: document_number → doc_id ──
    print("Building document lookup table...")
    num_to_id: dict[str, int] = {}
    for _, row in corpus.iterrows():
        doc_id = int(row["id"])
        doc_num = str(row.get("document_number", "")).strip()
        if doc_num:
            num_to_id[doc_num] = doc_id

        # Add document node
        G.add_node(f"doc_{doc_id}", **{
            "type": "document",
            "doc_id": doc_id,
            "document_number": doc_num,
            "title": str(row.get("title", ""))[:200],
            "legal_type": str(row.get("legal_type", "")),
            "effect_status": str(row.get("effect_status", "")),
            "issuing_authority": str(row.get("issuing_authority", "")),
            "issuance_date": str(row.get("issuance_date", "")),
            "legal_sectors": str(row.get("legal_sectors", "")),
        })

    print(f"  {len(num_to_id):,} documents with numbers, {G.number_of_nodes():,} total nodes")

    # ── Extract CITES edges ──
    print("Extracting citation edges...")
    cite_edges = 0
    for _, row in tqdm(corpus.iterrows(), total=len(corpus), desc="Parsing citations"):
        doc_id = int(row["id"])
        content = str(row.get("content", ""))
        # Check first 2000 chars (preamble usually contains citations)
        preamble = content[:2000]
        cited_nums = extract_cited_doc_numbers(preamble)
        for cited_num in cited_nums:
            if cited_num in num_to_id:
                target_id = num_to_id[cited_num]
                G.add_edge(f"doc_{doc_id}", f"doc_{target_id}", relation="CITES")
                cite_edges += 1

    print(f"  Citation edges: {cite_edges:,}")

    # ── Add chunk nodes and PART_OF edges ──
    if chunks_df is not None and len(chunks_df) > 0:
        print("Adding chunk nodes...")
        # Sample chunks for memory efficiency
        sample = chunks_df
        if len(chunks_df) > 1_000_000:
            sample = chunks_df.sample(1_000_000, random_state=42)
            print(f"  Sampled 1M chunks from {len(chunks_df):,} total")

        for _, chunk in tqdm(sample.iterrows(), total=len(sample), desc="Adding chunks"):
            cid = chunk["chunk_id"]
            doc_id = chunk["doc_id"]
            G.add_node(cid, **{
                "type": "chunk",
                "chunk_id": cid,
                "doc_id": doc_id,
                "article_number": chunk.get("metadata", {}).get("article_number", None),
            })
            G.add_edge(cid, f"doc_{doc_id}", relation="PART_OF")

    print(f"Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

    if save:
        GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(GRAPH_PATH, "wb") as f:
            pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Graph saved to {GRAPH_PATH}")

    return G


def load_knowledge_graph() -> nx.DiGraph:
    """Load the knowledge graph from disk."""
    if not GRAPH_PATH.exists():
        raise FileNotFoundError(f"No graph at {GRAPH_PATH}. Run build_knowledge_graph first.")

    with open(GRAPH_PATH, "rb") as f:
        G = pickle.load(f)
    print(f"Graph loaded: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G
