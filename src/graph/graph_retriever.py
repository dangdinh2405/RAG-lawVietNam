"""Graph-enhanced retrieval via citation traversal.

Expands hybrid retrieval results by traversing the citation graph
to find related documents not captured by pure semantic search.
"""

from __future__ import annotations

import networkx as nx

from src.config import GRAPH_MAX_TRAVERSAL_DEPTH, GRAPH_EXPAND_CANDIDATES


def find_related_chunks(
    G: nx.DiGraph,
    chunk_ids: list[str],
    max_depth: int = GRAPH_MAX_TRAVERSAL_DEPTH,
    max_new: int = GRAPH_EXPAND_CANDIDATES,
) -> list[str]:
    """Find chunks related to the given ones through graph traversal.

    Uses BFS to find documents that cite or are cited by the documents
    of the given chunks, then returns chunks from those related documents.

    Args:
        G: The knowledge graph.
        chunk_ids: Starting chunk IDs (from hybrid retrieval).
        max_depth: Max BFS depth for graph traversal.
        max_new: Maximum number of new chunk IDs to return.

    Returns:
        List of additional chunk IDs that are graph-related.
    """
    # Get document IDs for the input chunks
    start_docs: set[str] = set()
    for cid in chunk_ids:
        if cid in G:
            # Follow PART_OF edges to find parent document
            for _, neighbor, data in G.out_edges(cid, data=True):
                if data.get("relation") == "PART_OF":
                    start_docs.add(neighbor)

    if not start_docs:
        return []

    # BFS from starting documents
    visited_docs: set[str] = set(start_docs)
    related_docs: set[str] = set()
    frontier = list(start_docs)

    for depth in range(max_depth):
        next_frontier = []
        for doc_node in frontier:
            # Follow outgoing CITES edges (documents this doc cites)
            for _, neighbor, data in G.out_edges(doc_node, data=True):
                if data.get("relation") == "CITES" and neighbor not in visited_docs:
                    visited_docs.add(neighbor)
                    related_docs.add(neighbor)
                    next_frontier.append(neighbor)
            # Follow incoming CITES edges (documents that cite this doc)
            for predecessor, _, data in G.in_edges(doc_node, data=True):
                if data.get("relation") == "CITES" and predecessor not in visited_docs:
                    visited_docs.add(predecessor)
                    related_docs.add(predecessor)
                    next_frontier.append(predecessor)
        frontier = next_frontier
        if not frontier:
            break

    # Get chunks belonging to related documents
    related_chunks = []
    for node, data in G.nodes(data=True):
        if data.get("type") == "chunk":
            doc_node = f"doc_{data.get('doc_id')}"
            if doc_node in related_docs:
                related_chunks.append(node)
                if len(related_chunks) >= max_new:
                    break

    return related_chunks


def filter_active_chunks(
    G: nx.DiGraph,
    chunk_ids: list[str],
) -> list[str]:
    """Remove chunks from expired/non-active documents.

    Args:
        G: The knowledge graph.
        chunk_ids: Candidate chunk IDs.

    Returns:
        Filtered list with only chunks from active documents.
    """
    active_ids = []
    for cid in chunk_ids:
        if cid in G:
            for _, neighbor, data in G.out_edges(cid, data=True):
                if data.get("relation") == "PART_OF":
                    doc_data = G.nodes.get(neighbor, {})
                    if doc_data.get("effect_status") in ("In effect", "Unknown", ""):
                        active_ids.append(cid)
                    break
        else:
            # If chunk not in graph, keep it (graph might be a sample)
            active_ids.append(cid)
    return active_ids
