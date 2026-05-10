"""Temporal action nodes for legal document lifecycle tracking.

Models amendment and repeal events as Action Nodes in the knowledge graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class ActionNode:
    """Represents a legal event that changes a document's validity."""
    action_id: str
    action_type: str           # AMEND, REPEAL, REPLACE, SUPPLEMENT
    source_doc_id: int         # The document performing the action
    target_doc_id: int         # The document being acted upon
    effective_date: str | None = None
    description: str = ""


def build_action_nodes(corpus) -> list[ActionNode]:
    """Build action nodes from the corpus metadata.

    Uses effect_status transitions to model temporal events:
    - 'Expired' documents may have been repealed by later documents
    - 'No longer applicable' suggests replacement exists

    This is a heuristic approach since the dataset doesn't contain
    explicit amendment/repeal records. In production, this would be
    enriched with data from the 'relationships' config of the dataset.

    Args:
        corpus: DataFrame with document metadata.

    Returns:
        List of ActionNode objects.
    """
    actions = []

    # Build lookup: document_number → doc_id
    import pandas as pd
    num_to_id = {}
    for _, row in corpus.iterrows():
        num = str(row.get("document_number", "")).strip()
        if num:
            num_to_id[num] = int(row["id"])

    # Find expired docs and try to identify their successors
    expired = corpus[corpus["effect_status"].isin(["Expired", "No longer applicable"])]

    for _, row in expired.iterrows():
        doc_id = int(row["id"])
        title = str(row.get("title", ""))
        doc_num = str(row.get("document_number", ""))

        # Simple heuristic: if title mentions being replaced or amended
        if "sửa đổi" in title.lower() or "bổ sung" in title.lower():
            actions.append(ActionNode(
                action_id=f"amend_{doc_id}",
                action_type="AMEND",
                source_doc_id=doc_id,
                target_doc_id=doc_id,  # self-reference as placeholder
                effective_date=str(row.get("effect_date", "")),
                description=title[:200],
            ))
        else:
            actions.append(ActionNode(
                action_id=f"expire_{doc_id}",
                action_type="REPEAL",
                source_doc_id=doc_id,
                target_doc_id=doc_id,
                effective_date=str(row.get("effectless_date", "")),
                description=title[:200],
            ))

    print(f"Built {len(actions)} action nodes")
    return actions
