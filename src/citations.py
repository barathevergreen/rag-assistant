"""Validate source labels on generated RAG answers."""

import re


INSUFFICIENT_EVIDENCE_MARKER = (
    "The retrieved excerpts do not provide enough information to answer this question."
)
INSUFFICIENT_EVIDENCE = (
    "The retrieved excerpts do not provide enough information to answer this question. (Insufficient evidence or Out of scope scenario). \nYou may retry in Direct LLM (no RAG) Mode in Chat Settings for a response."
)

_CITATION = re.compile(r"\[SOURCE ([1-9]\d*(?:, [1-9]\d*)*)\]")
_SOURCE_LABEL = re.compile(r"\[\s*SOURCE\b[^\]]*\]", re.IGNORECASE)
_SOURCE_OPEN = re.compile(r"\[\s*SOURCE\b", re.IGNORECASE)
_COMBINED_CITATION = re.compile(
    r"\[\s*SOURCE\s+[1-9]\d*(?:\s*,\s*(?:SOURCE\s+)?[1-9]\d*)*\s*\]",
    re.IGNORECASE,
)
_LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_LABEL_PATTERN = r"\[SOURCE [1-9]\d*(?:, [1-9]\d*)*\]"
_SENTENCE_BOUNDARY = re.compile(
    rf"(?<=[.!?])(?:[\"'”’)]|[*_])*\s+(?!{_LABEL_PATTERN})"
    rf"|(?<=\])\s+(?!{_LABEL_PATTERN})(?=\S)"
)
_CITATIONS_AT_END = re.compile(
    rf"(?:{_LABEL_PATTERN}\s*)+[.!?]?\s*[*_]*$"
)
_NAME_WITH_INITIALS = re.compile(
    r"\b(?:[A-Z][a-z]+|[A-Z]{2,}\.|[A-Z]\.)(?:\s+[A-Z]\.)+\s+[A-Z][A-Za-z]+\b"
)
_PLACEHOLDER = re.compile(r"\b(?:a|another) fact from the source\b", re.IGNORECASE)


class CitationValidationError(ValueError):
    """A generated answer could not be validated against its source labels."""


def normalize_source_labels(answer: str) -> str:
    """Normalize source-label casing and combined citations."""
    def replace(match: re.Match[str]) -> str:
        numbers = re.findall(r"\d+", match.group())
        return f"[SOURCE {', '.join(numbers)}]"

    return _COMBINED_CITATION.sub(replace, answer)


def citation_numbers(text: str) -> tuple[int, ...]:
    """Return all source IDs from normalized citation labels."""
    return tuple(
        int(number)
        for match in _CITATION.finditer(text)
        for number in match.group(1).split(", ")
    )


def split_sentences(line: str) -> list[str]:
    """Split claims without splitting initials within a person's name."""
    names = [(match.start(), match.end()) for match in _NAME_WITH_INITIALS.finditer(line)]
    parts = []
    start = 0
    for boundary in _SENTENCE_BOUNDARY.finditer(line):
        if line[boundary.start() - 1] == "." and any(
            name_start <= boundary.start() - 1 < name_end for name_start, name_end in names
        ):
            continue
        parts.append(line[start:boundary.start()])
        start = boundary.end()
    parts.append(line[start:])
    return parts


def validate_citations(answer: str, source_count: int) -> None:
    """Require a valid source label at the end of each sentence or list item."""
    answer = answer.strip()
    if answer == INSUFFICIENT_EVIDENCE:
        return
    if not answer:
        raise CitationValidationError("The generated answer is empty.")
    if _PLACEHOLDER.search(answer):
        raise CitationValidationError("The generated answer contains placeholder text.")

    labels = _SOURCE_LABEL.findall(answer)
    if len(labels) != len(_SOURCE_OPEN.findall(answer)) or any(
        not _CITATION.fullmatch(label) for label in labels
    ):
        raise CitationValidationError("The answer contains a malformed source label.")
    if not labels:
        raise CitationValidationError("The answer contains no source labels.")
    if any(number > source_count for number in citation_numbers(answer)):
        raise CitationValidationError("The answer cites a source that was not retrieved.")
    if answer.startswith(INSUFFICIENT_EVIDENCE) and _CITATIONS_AT_END.fullmatch(
        answer[len(INSUFFICIENT_EVIDENCE):].strip()
    ):
        return

    for line in answer.splitlines():
        is_list_item = bool(_LIST_MARKER.match(line))
        line = _LIST_MARKER.sub("", line).strip()
        if not line:
            continue
        if not is_list_item and line.endswith(":") and not re.search(r"[.!?]", line):
            continue
        for sentence in split_sentences(line):
            if not _CITATIONS_AT_END.search(sentence.strip()):
                raise CitationValidationError(
                    "Every sentence or list item must end with a valid source label."
                )
