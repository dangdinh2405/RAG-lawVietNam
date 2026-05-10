"""Hierarchical semantic chunking with lineage metadata.

Produces chunks where each chunk's text is prepended with its full
hierarchical lineage so the embedding model can differentiate
identically-worded clauses from different legal contexts.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, asdict
from typing import Any

import pandas as pd

from src.config import (
    CHUNK_STRATEGY,
    CHUNK_MIN_CHARS,
    CHUNK_MAX_CHARS,
    CLAUSE_MAX_CHARS,
    SLIDING_WINDOW_SIZE,
    SLIDING_WINDOW_OVERLAP,
    CHUNKS_PATH,
)
from src.data.structure_parser import (
    DocumentStructure,
    Article,
    Clause,
    Point,
    Section,
    parse_structure,
    has_structure,
    count_articles,
)


@dataclass
class Chunk:
    """A single chunk with lineage metadata for the vector store."""
    chunk_id: str
    doc_id: int
    text: str                        # Full text WITH lineage prepended
    raw_text: str                    # Original text without lineage
    lineage: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def build_lineage_prefix(doc_title: str, doc_number: str,
                         chapter: dict | None = None,
                         section: dict | None = None,
                         article: dict | None = None,
                         clause: dict | None = None,
                         point: dict | None = None) -> str:
    """Build the hierarchical lineage string prepended to each chunk.

    Example output:
        [Văn bản: Nghị định 100/2019/NĐ-CP] > [Chương II: Xử phạt...] >
        [Điều 5: Xử phạt người điều khiển...] > [Khoản 3] > [Điểm a]
    """
    parts = [f"[Văn bản: {doc_number} - {doc_title[:120]}]"]
    if chapter and chapter.get("title"):
        parts.append(f"[Chương {chapter['number']}: {chapter['title'][:100]}]")
    elif chapter:
        parts.append(f"[Chương {chapter['number']}]")
    if section and section.get("title"):
        parts.append(f"[Mục {section['number']}: {section['title'][:100]}]")
    elif section:
        parts.append(f"[Mục {section['number']}]")
    if article:
        art_str = f"[Điều {article['number']}"
        if article.get("title"):
            art_str += f": {article['title'][:100]}"
        art_str += "]"
        parts.append(art_str)
    if clause:
        parts.append(f"[Khoản {clause['number']}]")
    if point:
        parts.append(f"[Điểm {point['letter']}]")
    return " > ".join(parts)


def chunk_article(
    article: Article,
    doc_id: int,
    doc_title: str,
    doc_number: str,
    doc_metadata: dict,
    chapter: dict | None = None,
    section: dict | None = None,
) -> list[Chunk]:
    """Chunk a single Article. If too long, split by Clause."""
    chunks = []

    article_dict = {"number": article.number, "title": article.title}

    # Build lineage for article-level chunk
    lineage_prefix = build_lineage_prefix(
        doc_title, doc_number, chapter, section, article_dict
    )

    if len(article.text) <= CLAUSE_MAX_CHARS or not article.clauses:
        # Article-level chunk
        full_text = f"{lineage_prefix}\n\n{article.text}"
        if len(full_text) >= CHUNK_MIN_CHARS:
            chunk_id = f"doc_{doc_id}_art_{article.number}"
            chunks.append(Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                text=full_text,
                raw_text=article.text,
                lineage={
                    "document_id": doc_id,
                    "document_number": doc_number,
                    "document_title": doc_title,
                    "chapter": chapter,
                    "section": section,
                    "article": article_dict,
                    "clause": None,
                    "point": None,
                },
                metadata={
                    **doc_metadata,
                    "chunk_granularity": "article",
                    "article_number": article.number,
                },
            ))
    else:
        # Clause-level chunks for long articles
        for clause in article.clauses:
            clause_dict = {"number": clause.number}
            clause_lineage = build_lineage_prefix(
                doc_title, doc_number, chapter, section, article_dict, clause_dict
            )

            if clause.points:
                # Option 1: One chunk per clause with all points
                clause_text = f"{clause_lineage}\n\n{clause.text}"
                if len(clause_text) >= CHUNK_MIN_CHARS:
                    chunk_id = f"doc_{doc_id}_art_{article.number}_cl_{clause.number}"
                    chunks.append(Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=clause_text,
                        raw_text=clause.text,
                        lineage={
                            "document_id": doc_id,
                            "document_number": doc_number,
                            "document_title": doc_title,
                            "chapter": chapter,
                            "section": section,
                            "article": article_dict,
                            "clause": clause_dict,
                            "point": None,
                        },
                        metadata={
                            **doc_metadata,
                            "chunk_granularity": "clause",
                            "article_number": article.number,
                            "clause_number": clause.number,
                        },
                    ))

                # Option 2: Individual point chunks for detailed retrieval
                for point in clause.points:
                    point_dict = {"letter": point.letter}
                    point_lineage = build_lineage_prefix(
                        doc_title, doc_number, chapter, section,
                        article_dict, clause_dict, point_dict,
                    )
                    point_text = f"{point_lineage}\n\n{point.text}"
                    if len(point_text) >= CHUNK_MIN_CHARS:
                        point_id = f"doc_{doc_id}_art_{article.number}_cl_{clause.number}_pt_{point.letter}"
                        chunks.append(Chunk(
                            chunk_id=point_id,
                            doc_id=doc_id,
                            text=point_text,
                            raw_text=point.text,
                            lineage={
                                "document_id": doc_id,
                                "document_number": doc_number,
                                "document_title": doc_title,
                                "chapter": chapter,
                                "section": section,
                                "article": article_dict,
                                "clause": clause_dict,
                                "point": point_dict,
                            },
                            metadata={
                                **doc_metadata,
                                "chunk_granularity": "point",
                                "article_number": article.number,
                                "clause_number": clause.number,
                                "point_letter": point.letter,
                            },
                        ))
            else:
                clause_text = f"{clause_lineage}\n\n{clause.text}"
                if len(clause_text) >= CHUNK_MIN_CHARS:
                    chunk_id = f"doc_{doc_id}_art_{article.number}_cl_{clause.number}"
                    chunks.append(Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=clause_text,
                        raw_text=clause.text,
                        lineage={
                            "document_id": doc_id,
                            "document_number": doc_number,
                            "document_title": doc_title,
                            "chapter": chapter,
                            "section": section,
                            "article": article_dict,
                            "clause": clause_dict,
                            "point": None,
                        },
                        metadata={
                            **doc_metadata,
                            "chunk_granularity": "clause",
                            "article_number": article.number,
                            "clause_number": clause.number,
                        },
                    ))

    return chunks


def sliding_window_chunk(
    text: str,
    doc_id: int,
    doc_title: str,
    doc_number: str,
    doc_metadata: dict,
    window_size: int = SLIDING_WINDOW_SIZE,
    overlap: int = SLIDING_WINDOW_OVERLAP,
) -> list[Chunk]:
    """Fallback sliding-window chunking for documents without clear structure."""
    chunks = []
    # Simple character-based sliding window (approximate token window)
    words = text.split()
    step = max(1, window_size - overlap)

    for i in range(0, len(words), step):
        window = " ".join(words[i:i + window_size])
        if len(window) < CHUNK_MIN_CHARS:
            continue

        chunk_id = f"doc_{doc_id}_sw_{i // step:04d}"
        lineage_prefix = f"[Văn bản: {doc_number} - {doc_title[:120]}]"
        chunks.append(Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            text=f"{lineage_prefix}\n\n{window}",
            raw_text=window,
            lineage={
                "document_id": doc_id,
                "document_number": doc_number,
                "document_title": doc_title,
            },
            metadata={
                **doc_metadata,
                "chunk_granularity": "sliding_window",
                "window_index": i // step,
            },
        ))

    return chunks


def chunk_document(row: pd.Series) -> tuple[list[Chunk], DocumentStructure]:
    """Process a single document row into chunks with lineage metadata.

    Args:
        row: A pandas Series with 'id', 'title', 'document_number', 'content',
             'effect_status', 'legal_type', 'issuing_authority', etc.

    Returns:
        (list of Chunks, parsed DocumentStructure)
    """
    doc_id = int(row["id"])
    doc_title = str(row.get("title", ""))
    doc_number = str(row.get("document_number", ""))
    content = str(row.get("content", ""))

    doc_metadata = {
        "document_number": doc_number,
        "legal_type": str(row.get("legal_type", "")),
        "legal_sectors": str(row.get("legal_sectors", "")),
        "issuing_authority": str(row.get("issuing_authority", "")),
        "issuance_date": str(row.get("issuance_date", "")),
        "effect_status": str(row.get("effect_status", "")),
        "signers": str(row.get("signers", "")),
    }

    doc = parse_structure(content, doc_id)
    doc.title = doc_title
    chunks = []

    if has_structure(doc):
        # ── Process chapters and their articles ────
        for ch in doc.chapters:
            ch_dict = {"number": ch.number, "title": ch.title} if ch.title else {"number": ch.number}

            for article in ch.articles:
                chunks.extend(chunk_article(
                    article, doc_id, doc_title, doc_number, doc_metadata,
                    chapter=ch_dict,
                ))

        # ── Process standalone articles (no chapter) ──
        for article in doc.standalone_articles:
            chunks.extend(chunk_article(
                article, doc_id, doc_title, doc_number, doc_metadata,
            ))

    # ── Fallback: sliding window for unparsed docs ──
    if not chunks and len(content) >= CHUNK_MIN_CHARS:
        chunks = sliding_window_chunk(
            content, doc_id, doc_title, doc_number, doc_metadata,
        )

    return chunks, doc


def chunk_corpus(df: pd.DataFrame, save: bool = True) -> tuple[list[Chunk], pd.DataFrame]:
    """Process all documents in the corpus into chunks.

    Args:
        df: DataFrame with merged metadata + content.
        save: If True, save chunks to parquet.

    Returns:
        (list of Chunk objects, DataFrame of chunk records)
    """
    all_chunks: list[Chunk] = []
    total_articles = 0
    structured_docs = 0
    fallback_docs = 0

    for _, row in df.iterrows():
        chunks, doc = chunk_document(row)
        all_chunks.extend(chunks)
        n_articles = count_articles(doc)
        total_articles += n_articles
        if n_articles > 0:
            structured_docs += 1
        else:
            fallback_docs += 1

    print(f"\n=== Chunking Summary ===")
    print(f"Documents processed: {len(df):,}")
    print(f"  Structured: {structured_docs:,}")
    print(f"  Fallback (sliding window): {fallback_docs:,}")
    print(f"Total articles found: {total_articles:,}")
    print(f"Total chunks created: {len(all_chunks):,}")

    # Convert to DataFrame
    records = [c.to_dict() for c in all_chunks]
    chunks_df = pd.DataFrame(records)

    if save:
        chunks_df.to_parquet(CHUNKS_PATH, index=False)
        print(f"Chunks saved to {CHUNKS_PATH}")

    return all_chunks, chunks_df


def load_chunks() -> pd.DataFrame:
    """Load pre-computed chunks from cache."""
    if CHUNKS_PATH.exists():
        return pd.read_parquet(CHUNKS_PATH)
    raise FileNotFoundError(f"No cached chunks at {CHUNKS_PATH}. Run chunk_corpus first.")
