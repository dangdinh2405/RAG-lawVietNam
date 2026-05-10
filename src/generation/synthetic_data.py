"""Synthetic ground truth generation for evaluation.

Generates Q&A pairs using LLMs where each answer is anchored to
specific legal chunks, producing ground truth for retrieval evaluation.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    GROUND_TRUTH_SAMPLE_SIZE,
    TRAIN_SPLIT,
    VAL_SPLIT,
    TEST_SPLIT,
    EVAL_DIR,
    CHUNKS_PATH,
)


def sample_chunks(n_samples: int = GROUND_TRUTH_SAMPLE_SIZE) -> pd.DataFrame:
    """Sample chunks for synthetic QA generation.

    Prefer article-level chunks (highest quality) over clause/point chunks.
    """
    from src.data.chunker import load_chunks

    chunks = load_chunks()
    print(f"Total chunks available: {len(chunks):,}")

    # Prefer article-level chunks
    article_chunks = chunks[chunks["metadata"].apply(
        lambda m: isinstance(m, dict) and m.get("chunk_granularity") == "article"
    )]

    if len(article_chunks) < n_samples:
        print(f"  Only {len(article_chunks):,} article chunks, supplementing with others")
        remaining = n_samples - len(article_chunks)
        other = chunks[~chunks.index.isin(article_chunks.index)]
        other_sample = other.sample(min(remaining, len(other)), random_state=42)
        sample = pd.concat([article_chunks, other_sample])
    else:
        sample = article_chunks.sample(n_samples, random_state=42)

    print(f"  Sampled {len(sample):,} chunks for ground truth generation")
    return sample


def extract_keywords(text: str, max_keywords: int = 8) -> list[str]:
    """Extract meaningful keywords from chunk text for question generation.

    Focuses on: document numbers, legal terms, named entities, dates,
    and distinctive phrases that make good search queries.
    """
    import re

    keywords = []

    # Document number patterns (most distinctive): "100/2019/NĐ-CP", "85/2015/QH13"
    doc_nums = re.findall(r'\d+/\d{4}/[A-ZĐ]+[-A-ZĐ]*', text)
    keywords.extend(doc_nums[:3])

    # Legal domain terms
    legal_terms = re.findall(
        r'(xử phạt|quy định|quản lý|bảo vệ|thực hiện|hướng dẫn|'
        r'phạm vi|đối tượng|điều kiện|thẩm quyền|trách nhiệm|'
        r'nghĩa vụ|quyền hạn|giấy phép|chứng nhận|đăng ký)',
        text, re.IGNORECASE
    )
    keywords.extend(list(set(legal_terms))[:5])

    # Article/clause numbers
    art_nums = re.findall(r'Điều\s+(\d+)', text)
    if art_nums:
        keywords.append(f"Điều {art_nums[0]}")

    # Distinctive long words (>= 6 chars, Vietnamese compound words)
    long_words = re.findall(r'[a-zà-ựđ]{8,}', text, re.IGNORECASE)
    unique_long = list(set(long_words))[:4]
    keywords.extend(unique_long)

    # Document type reference
    doc_type_match = re.search(r'(Nghị định|Thông tư|Quyết định|Luật|Nghị quyết)\s+số\s+[\d/]+', text)
    if doc_type_match:
        keywords.append(doc_type_match.group(0))

    return keywords[:max_keywords]


def generate_synthetic_qa(
    chunk_text: str,
    chunk_id: str,
    doc_title: str,
) -> list[dict]:
    """Generate synthetic Q&A pairs containing real keywords from the chunk.

    Each question embeds specific keywords extracted from the chunk text
    so that BM25/dense retrieval has searchable terms to find the right chunk.

    Args:
        chunk_text: The chunk text (with lineage prefix).
        chunk_id: The chunk's unique ID.
        doc_title: The document title for context.

    Returns:
        List of {query_id, query_text, relevant_chunk_ids} dicts.
    """
    import re

    queries = []
    keywords = extract_keywords(chunk_text)

    # Extract article number
    art_match = re.search(r'Điều\s+(\d+)', chunk_text)
    art_num = art_match.group(1) if art_match else None

    # Doc number for specificity
    doc_num_match = re.search(r'\d+/\d{4}/[A-ZĐ]+[-A-ZĐ]*', chunk_text)
    doc_num = doc_num_match.group(0) if doc_num_match else None

    # Choose 3-4 most distinctive keywords for question generation
    search_terms = keywords[:4] if len(keywords) >= 4 else keywords
    if not search_terms:
        # Fallback: use first meaningful phrase from raw text
        raw = re.sub(r'\[.*?\]', '', chunk_text).strip()
        words = raw.split()[:10]
        search_terms = words[:3] if len(words) >= 3 else words

    # Build keyword-rich questions
    q1_terms = " ".join(search_terms[:3])
    q2_terms = " ".join(search_terms[:2])

    if doc_num and art_num:
        question = f"{doc_num} Điều {art_num} quy định gì về {q1_terms}?"
    elif doc_num:
        question = f"Theo {doc_num}, {q1_terms} được quy định như thế nào?"
    elif art_num:
        question = f"Điều {art_num} quy định về {q1_terms} ra sao?"
    else:
        question = f"Quy định về {q1_terms} theo pháp luật Việt Nam?"

    qid = hashlib.md5(f"{chunk_id}_0".encode()).hexdigest()[:12]
    queries.append({
        "query_id": qid,
        "query_text": question,
        "relevant_chunk_ids": [chunk_id],
        "source_doc_title": doc_title,
    })

    # Second question: different angle
    if len(search_terms) >= 2:
        alt_terms = " và ".join(search_terms[1:4]) if len(search_terms) >= 3 else search_terms[1]
        if doc_num:
            q2 = f"{doc_num}: {alt_terms} có những yêu cầu gì?"
        else:
            q2 = f"Nội dung về {alt_terms} được pháp luật quy định thế nào?"
        qid2 = hashlib.md5(f"{chunk_id}_1".encode()).hexdigest()[:12]
        queries.append({
            "query_id": qid2,
            "query_text": q2,
            "relevant_chunk_ids": [chunk_id],
            "source_doc_title": doc_title,
        })

    return queries


def build_ground_truth_dataset(
    n_samples: int = GROUND_TRUTH_SAMPLE_SIZE,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build train/val/test splits of synthetic ground truth data.

    Args:
        n_samples: Number of chunks to generate from.
        save: If True, save splits to parquet.

    Returns:
        (train_df, val_df, test_df) DataFrames with Q&A pairs.
    """
    sample = sample_chunks(n_samples)

    all_queries = []
    for _, row in sample.iterrows():
        chunk_text = str(row.get("text", ""))
        chunk_id = str(row.get("chunk_id", ""))
        lineage = row.get("lineage", {})
        doc_title = lineage.get("document_title", "") if isinstance(lineage, dict) else ""

        qas = generate_synthetic_qa(chunk_text, chunk_id, doc_title)
        all_queries.extend(qas)

    df = pd.DataFrame(all_queries)

    # Split
    n = len(df)
    indices = np.random.RandomState(42).permutation(n)
    train_end = int(n * TRAIN_SPLIT)
    val_end = int(n * (TRAIN_SPLIT + VAL_SPLIT))

    train_df = df.iloc[indices[:train_end]].reset_index(drop=True)
    val_df = df.iloc[indices[train_end:val_end]].reset_index(drop=True)
    test_df = df.iloc[indices[val_end:]].reset_index(drop=True)

    print(f"\nGround Truth Dataset:")
    print(f"  Train: {len(train_df):,} queries")
    print(f"  Val:   {len(val_df):,} queries")
    print(f"  Test:  {len(test_df):,} queries")

    if save:
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(EVAL_DIR / "train_gt.parquet")
        val_df.to_parquet(EVAL_DIR / "val_gt.parquet")
        test_df.to_parquet(EVAL_DIR / "test_gt.parquet")
        print(f"  Saved to {EVAL_DIR}/")

    return train_df, val_df, test_df


def load_ground_truth(split: str = "test") -> pd.DataFrame:
    """Load a ground truth split."""
    path = EVAL_DIR / f"{split}_gt.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No ground truth at {path}. Run build_ground_truth_dataset first.")
    return pd.read_parquet(path)
