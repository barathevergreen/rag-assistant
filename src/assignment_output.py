"""Dependency-free formatting for assignment answer and evidence records."""

from typing import Any, Iterable


def serialize_answer(
    question: str,
    answer: str,
    source_docs: Iterable[Any],
) -> dict[str, Any]:
    """Build the required JSON-compatible response with quoted evidence."""
    supporting_chunks = []
    for doc in source_docs:
        metadata = getattr(doc, "metadata", {})
        chunk_id = metadata.get("chunk_id")
        if not chunk_id:
            raise ValueError(
                "Retrieved document is missing chunk_id metadata. "
                "Rebuild the assignment PDF index."
            )

        evidence = {
            "chunk_id": str(chunk_id),
            "quote": doc.page_content,
        }
        page = metadata.get("page")
        if page is not None:
            evidence["page"] = page
        supporting_chunks.append(evidence)

    return {
        "question": question,
        "answer": answer,
        "supporting_chunks": supporting_chunks,
    }
