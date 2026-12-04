"""Small, dependency-free text cleanup helpers for OCR'd PDF pages."""

import math
import re
from collections import Counter


_PAGE_NUMBER_RE = re.compile(r"^(?:page\s+)?\d+(?:\s+of\s+\d+)?$", re.IGNORECASE)


def normalize_page_text(text):
    """Normalize OCR line wrapping without flattening paragraph boundaries."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)

    paragraphs = re.split(r"\n\s*\n", text)
    normalized = []
    for paragraph in paragraphs:
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        if not lines:
            continue

        joined = []
        for line in lines:
            if joined and not _looks_like_heading(joined[-1]) and not _looks_like_heading(line):
                joined[-1] = f"{joined[-1]} {line}"
            else:
                joined.append(line)
        normalized.append("\n".join(joined))

    return "\n\n".join(normalized).strip()


def remove_repeated_marginalia(page_texts):
    """Remove repeated running headers/footers and standalone page numbers."""
    line_frequencies = Counter()
    for page_text in page_texts:
        lines = [line.strip() for line in page_text.splitlines() if line.strip()]
        edge_lines = set(lines[:3] + lines[-3:])
        line_frequencies.update(edge_lines)

    minimum_pages = max(3, math.ceil(len(page_texts) * 0.5))
    repeated = {
        line for line, count in line_frequencies.items()
        if len(page_texts) >= 3 and count >= minimum_pages and len(line) <= 120
    }

    cleaned = []
    for page_text in page_texts:
        lines = page_text.splitlines()
        last_index = len(lines) - 1
        kept = []
        for index, line in enumerate(lines):
            stripped = line.strip()
            is_edge = index < 3 or index >= max(0, last_index - 2)
            if is_edge and (stripped in repeated or _PAGE_NUMBER_RE.fullmatch(stripped)):
                continue
            kept.append(line)
        cleaned.append("\n".join(kept).strip())
    return cleaned


def _looks_like_heading(line):
    """Avoid joining obvious chapter/section headings to neighboring lines."""
    if len(line) > 100:
        return False
    if re.match(r"^(chapter|part|section|contents)\b", line, re.IGNORECASE):
        return True
    return line.isupper() and any(character.isalpha() for character in line)
