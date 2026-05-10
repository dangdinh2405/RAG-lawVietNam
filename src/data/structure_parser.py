"""Vietnamese legal document hierarchy parser.

Parses plain-text Vietnamese legal documents into their hierarchical structure:
Văn bản > Phần > Chương > Mục > Điều > Khoản > Điểm

Uses a stateful pushdown automaton with Vietnamese Unicode-aware regex patterns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ── Vietnamese Unicode-aware regex patterns ──────────────────────────
# We use explicit Unicode ranges for Vietnamese characters including:
#   U+00C0-00FF: ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐ (capital letters with diacritics)
#   U+0100-017F: ĨŨƠ (extended Latin for Vietnamese)
#   U+1EA0-1EFF: ảãạắằẳẵặấầẩẫậắ... (lowercase with diacritics)
#   U+0110: Đ (D with stroke)

VN_UPPER = r"[A-ZÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰĐ]"
VN_CHAR = r"[A-Za-zÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰĐàáảãạâầấẩẫậăằắẳẵặèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựđ]"

ROMAN_NUMERAL = r"(?:IX|IV|V?I{0,3}|X{1,3})"

# ── Document structure patterns ──────────────────────────────────────
PHAN_PATTERN = re.compile(
    rf"^Phần\s+({ROMAN_NUMERAL}|[A-Z])\b", re.UNICODE | re.IGNORECASE
)
CHUONG_PATTERN = re.compile(
    rf"^Chương\s+({ROMAN_NUMERAL}|\d+)\b", re.UNICODE | re.IGNORECASE
)
MUC_PATTERN = re.compile(
    rf"^Mục\s+(\d+)\b", re.UNICODE | re.IGNORECASE
)
DIEU_PATTERN = re.compile(
    r"^Điều\s+(\d+)\s*\.?\s*", re.UNICODE
)
# Khoản: numbered item, e.g., "1. Nội dung..." or "1) Nội dung..."
KHOAN_PATTERN = re.compile(
    r"^(\d+)\s*[\.\)]\s+", re.UNICODE
)
# Điểm: lettered item, e.g., "a) Nội dung..." or "a. Nội dung..."
DIEM_PATTERN = re.compile(
    r"^([a-đA-ZĐ])\s*[\)\.]\s+", re.UNICODE
)
# Căn cứ references
CAN_CU_PATTERN = re.compile(
    rf"(?:Căn cứ|Theo)\s+({VN_CHAR}[\w\s,/Đ]+\d{{4}})", re.UNICODE
)


@dataclass
class Paragraph:
    """A paragraph node in the document tree."""
    text: str
    level: str = "paragraph"  # phan | chuong | muc | dieu | khoan | diem | paragraph
    index: int = 0
    title: str = ""


@dataclass
class Article:
    """Represents a Điều (Article) - the primary semantic unit."""
    number: int
    title: str = ""
    text: str = ""  # Full text of the article (all khoản + điểm concatenated)
    clauses: list[Clause] = field(default_factory=list)
    char_offset: int = 0


@dataclass
class Clause:
    """Represents a Khoản (Clause) within an Article."""
    number: int
    text: str = ""
    points: list[Point] = field(default_factory=list)


@dataclass
class Point:
    """Represents a Điểm (Point) within a Clause."""
    letter: str
    text: str = ""


@dataclass
class Section:
    """Represents a Chương (Chapter) or Mục (Section)."""
    number: str  # Roman or Arabic
    title: str = ""
    articles: list[Article] = field(default_factory=list)
    level: str = "chuong"  # chuong | muc


@dataclass
class DocumentStructure:
    """Full parsed structure of a Vietnamese legal document."""
    doc_id: int
    title: str = ""
    preamble: str = ""  # "Căn cứ" section
    chapters: list[Section] = field(default_factory=list)
    standalone_articles: list[Article] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)  # Extracted legal references


def extract_preamble(lines: list[str]) -> tuple[str, list[str], int]:
    """Extract preamble (Căn cứ section) and citation references.

    Returns (preamble_text, list_of_citations, line_index_after_preamble).
    """
    preamble_lines = []
    citations = []
    i = 0

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            if preamble_lines:
                break
            continue

        # Check if this is part of the preamble (before first Điều/Chương)
        is_structure = bool(
            PHAN_PATTERN.match(stripped)
            or CHUONG_PATTERN.match(stripped)
            or DIEU_PATTERN.match(stripped)
        )
        if is_structure:
            break

        preamble_lines.append(stripped)

        # Extract citations
        found = CAN_CU_PATTERN.findall(stripped)
        citations.extend(found)

    return "\n".join(preamble_lines), citations, i


def parse_article_lines(lines: list[str]) -> tuple[Article, int]:
    """Parse lines belonging to a single Điều into an Article object.

    Args:
        lines: Lines starting from the Điều header line.

    Returns:
        (Article, number_of_lines_consumed)
    """
    header = lines[0].strip()
    # Extract article number and title
    match = DIEU_PATTERN.match(header)
    if not match:
        return Article(number=0, text="\n".join(lines)), len(lines)

    art_num = int(match.group(1))
    # Title is everything after "Điều N." or "Điều N:"
    remaining = header[match.end():].strip()
    title = remaining.lstrip(".: ").strip()

    article_text_parts = [header]
    clauses: list[Clause] = []
    current_clause: Clause | None = None
    current_point: Point | None = None
    in_clause_mode = False

    consumed = 1
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            if current_clause:
                current_clause.text += "\n"
            article_text_parts.append(line)
            consumed += 1
            continue

        # Check if we've hit the next article, chapter, or section
        if DIEU_PATTERN.match(stripped) or CHUONG_PATTERN.match(stripped) or MUC_PATTERN.match(stripped):
            break

        # Check for Khoản
        khoan_match = KHOAN_PATTERN.match(stripped)
        if khoan_match:
            in_clause_mode = True
            clause_num = int(khoan_match.group(1))
            current_clause = Clause(number=clause_num, text=stripped)
            current_point = None
            clauses.append(current_clause)
            article_text_parts.append(line)
            consumed += 1
            continue

        # Check for Điểm (only within a Khoản)
        if in_clause_mode and current_clause:
            diem_match = DIEM_PATTERN.match(stripped)
            if diem_match:
                point_letter = diem_match.group(1)
                current_point = Point(letter=point_letter, text=stripped)
                current_clause.points.append(current_point)
                current_clause.text += "\n" + line
                article_text_parts.append(line)
                consumed += 1
                continue

        # Regular paragraph text
        article_text_parts.append(line)
        if current_clause:
            current_clause.text += "\n" + line
        consumed += 1

    return Article(
        number=art_num,
        title=title,
        text="\n".join(article_text_parts),
        clauses=clauses,
    ), consumed


def parse_structure(text: str, doc_id: int) -> DocumentStructure:
    """Parse a Vietnamese legal document text into its hierarchical structure.

    Uses a stateful line-by-line parser that tracks the current position
    in the hierarchy (Chapter > Section > Article > Clause > Point).

    Args:
        text: The full plain-text content of the legal document.
        doc_id: The document ID from the dataset.

    Returns:
        DocumentStructure with all parsed components.
    """
    lines = text.split("\n")
    doc = DocumentStructure(doc_id=doc_id)

    if not lines:
        return doc

    # Extract preamble
    doc.preamble, doc.citations, start_idx = extract_preamble(lines)

    chapters: list[Section] = []
    current_chapter: Section | None = None
    current_section: Section | None = None  # Mục within Chương
    standalone_articles: list[Article] = []

    i = start_idx
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue

        # ── Phần (Part) ──────────────────────────
        phan_match = PHAN_PATTERN.match(stripped)
        if phan_match:
            # Treat Phần like a top-level chapter for simplicity
            phan_num = phan_match.group(1)
            title = stripped[phan_match.end():].strip().lstrip(".: ")
            current_chapter = Section(number=f"Phần {phan_num}", title=title, level="chuong")
            chapters.append(current_chapter)
            current_section = None
            i += 1
            continue

        # ── Chương (Chapter) ──────────────────────
        chuong_match = CHUONG_PATTERN.match(stripped)
        if chuong_match:
            chuong_num = chuong_match.group(1)
            title = stripped[chuong_match.end():].strip().lstrip(".: ")
            current_chapter = Section(number=chuong_num, title=title, level="chuong")
            chapters.append(current_chapter)
            current_section = None
            i += 1
            continue

        # ── Mục (Section within Chapter) ──────────
        muc_match = MUC_PATTERN.match(stripped)
        if muc_match:
            muc_num = muc_match.group(1)
            title = stripped[muc_match.end():].strip().lstrip(".: ")
            current_section = Section(number=muc_num, title=title, level="muc")
            if current_chapter:
                current_chapter.articles.extend(current_section.articles)
            i += 1
            continue

        # ── Điều (Article) ────────────────────────
        dieu_match = DIEU_PATTERN.match(stripped)
        if dieu_match:
            article, consumed = parse_article_lines(lines[i:])
            target = current_section or current_chapter
            if target:
                target.articles.append(article)
            else:
                standalone_articles.append(article)
            i += consumed
            continue

        i += 1

    doc.chapters = chapters
    doc.standalone_articles = standalone_articles

    return doc


def count_articles(doc: DocumentStructure) -> int:
    """Count total articles in a parsed document."""
    count = len(doc.standalone_articles)
    for ch in doc.chapters:
        count += len(ch.articles)
    return count


def has_structure(doc: DocumentStructure) -> bool:
    """Check if the document has been parsed into a meaningful structure."""
    return count_articles(doc) > 0
