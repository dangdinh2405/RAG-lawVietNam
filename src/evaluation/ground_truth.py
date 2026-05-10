"""Ground truth management for retrieval evaluation.

Handles loading/saving QREL-format ground truth data.
"""

from __future__ import annotations

import pandas as pd
from ranx import Qrels

from src.config import EVAL_DIR


def load_ground_truth(split: str = "test") -> pd.DataFrame:
    """Load a ground truth split from disk."""
    path = EVAL_DIR / f"{split}_gt.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No ground truth at {path}")
    return pd.read_parquet(path)


def df_to_qrels(df: pd.DataFrame) -> Qrels:
    """Convert ground truth DataFrame to ranx Qrels format.

    Args:
        df: DataFrame with columns: query_id, relevant_chunk_ids (list).

    Returns:
        ranx.Qrels object.
    """
    qrels_dict: dict[str, dict[str, int]] = {}

    for _, row in df.iterrows():
        qid = str(row["query_id"])
        relevant = row.get("relevant_chunk_ids", [])
        if isinstance(relevant, str):
            relevant = [relevant]
        qrels_dict[qid] = {str(doc_id): 1 for doc_id in relevant}

    return Qrels(qrels_dict)
