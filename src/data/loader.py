"""Load and merge metadata + content parquet files."""

import pandas as pd
from pathlib import Path
from tqdm import tqdm

from src.config import METADATA_PATH, CONTENT_PATH


def load_metadata() -> pd.DataFrame:
    """Load the metadata parquet file."""
    print(f"Loading metadata from {METADATA_PATH}...")
    df = pd.read_parquet(METADATA_PATH)
    print(f"  Metadata: {len(df):,} rows, {len(df.columns)} columns")
    return df


def load_content() -> pd.DataFrame:
    """Load the content parquet file."""
    print(f"Loading content from {CONTENT_PATH}...")
    df = pd.read_parquet(CONTENT_PATH)
    print(f"  Content: {len(df):,} rows, {len(df.columns)} columns")
    return df


def merge_datasets(
    metadata: pd.DataFrame | None = None,
    content: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load and merge metadata with content on 'id' column.

    Returns a DataFrame with all metadata columns + 'content' (the plain-text legal document).
    Only documents with effect_status 'In effect' are kept by default to reduce corpus size.
    """
    if metadata is None:
        metadata = load_metadata()
    if content is None:
        content = load_content()

    print("Merging metadata + content on 'id'...")
    merged = metadata.merge(content, on="id", how="inner")
    print(f"  Merged: {len(merged):,} documents")
    print(f"  Effect status distribution:")
    for status, count in merged["effect_status"].value_counts().items():
        print(f"    {status}: {count:,}")

    return merged


def filter_active(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only documents with 'In effect' status for retrieval corpus."""
    active = df[df["effect_status"] == "In effect"].copy()
    print(f"  Active documents: {len(active):,}")
    return active


def load_corpus(active_only: bool = True) -> pd.DataFrame:
    """Load the full merged corpus.

    Args:
        active_only: If True, return only documents with status 'In effect'.
    """
    merged = merge_datasets()
    if active_only:
        merged = filter_active(merged)
    return merged.reset_index(drop=True)
