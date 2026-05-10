"""Text normalization and cleaning for Vietnamese legal documents."""

import re
import unicodedata


def normalize_unicode(text: str) -> str:
    """NFC normalize Vietnamese text to handle combining diacritics consistently."""
    return unicodedata.normalize("NFC", text)


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces/newlines while preserving paragraph breaks."""
    # Replace 3+ newlines with 2 (preserve paragraph separation)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse multiple spaces (not newlines)
    text = re.sub(r"[^\S\n]{2,}", " ", text)
    # Remove trailing whitespace per line
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    return text.strip()


def remove_header_artifacts(text: str) -> str:
    """Remove common header/footer artifacts from Vietnamese legal documents.

    These include page numbers, copyright notices, and redundant separators.
    """
    # Remove standalone separator lines (visual | characters used in headers)
    text = re.sub(r"^\s*\|+\s*$", "", text, flags=re.MULTILINE)
    # Remove lines that are just page numbers
    text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.MULTILINE)
    return text


def extract_document_number(text: str) -> str | None:
    """Extract document number from the header section (e.g., '115/NQ-HĐBCQG')."""
    lines = text.strip().split("\n")
    for line in lines[:15]:  # check first 15 lines
        line = line.strip()
        match = re.search(r"Số[:\s]+([\d]+/[\wĐ-]+)", line)
        if match:
            return match.group(1)
    return None


def clean_text(text: str) -> str:
    """Full preprocessing pipeline for a single document."""
    text = normalize_unicode(str(text))
    text = normalize_whitespace(text)
    text = remove_header_artifacts(text)
    return text


def is_too_short(text: str, min_chars: int = 128) -> bool:
    """Check if document text is too short to be useful (e.g., just a header)."""
    return len(text.strip()) < min_chars
