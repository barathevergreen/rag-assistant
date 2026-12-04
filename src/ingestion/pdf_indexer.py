
"""Index local PDF documents into a dedicated ChromaDB collection."""

import argparse
import hashlib
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = PROJECT_ROOT / "data" / "pdfs"
PDF_PATH = PDF_DIR / "Principles of Public Health.pdf"
VECTOR_DIR = PROJECT_ROOT / "vectorstore" / "chroma_db"
MODELS_CONFIG = PROJECT_ROOT / "configs" / "models.yaml"

COLLECTION_NAME = "public_health_assignment_bge_small"


def index_pdf(
    pdf_path: Path = PDF_PATH,
    ocr: bool = True,
    language: str = "eng",
    dpi: int = 300,
) -> dict[str, Any]:
    """Extract, chunk and index the assignment's source PDF."""
    from langchain_chroma import Chroma

    from src.embeddings.models import create_from_registry
    from src.ingestion.pdf_loader import chunk_pdf_documents, load_pdf

    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"Assignment PDF not found: {pdf_path}. Place "
            "'Principles of Public Health.pdf' in data/pdfs/."
        )

    embeddings, _ = create_from_registry(
        "bge_small",
        config_path=str(MODELS_CONFIG),
    )

    # 2. Open a separate persistent ChromaDB collection
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DIR),
    )

    document_id = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]
    pages = load_pdf(
        str(pdf_path),
        ocr=ocr,
        language=language,
        dpi=dpi,
    )
    if not pages:
        raise ValueError(f"No readable text was extracted from {pdf_path}.")

    for page in pages:
        page.metadata["document_id"] = document_id
    chunks = chunk_pdf_documents(pages)
    if not chunks:
        raise ValueError(f"No chunks were produced from {pdf_path}.")

    existing = vectorstore.get(where={"filename": pdf_path.name})
    existing_ids = set(existing["ids"])
    current_ids = {chunk.metadata["chunk_id"] for chunk in chunks}

    stale_ids = existing_ids - current_ids
    if stale_ids:
        vectorstore.delete(ids=sorted(stale_ids))

    new_chunks = [
        chunk for chunk in chunks
        if chunk.metadata["chunk_id"] not in existing_ids
    ]
    print(
        f"[index] {len(pages)} pages -> {len(chunks)} chunks, "
        f"{len(new_chunks)} to embed",
        flush=True,
    )
    batch_size = 16
    for start in range(0, len(new_chunks), batch_size):
        batch = new_chunks[start:start + batch_size]
        vectorstore.add_documents(
            documents=batch,
            ids=[chunk.metadata["chunk_id"] for chunk in batch],
        )
        print(
            f"[index] embedded {min(start + batch_size, len(new_chunks))}"
            f"/{len(new_chunks)}",
            flush=True,
        )

    result = {
        "pdf": str(pdf_path),
        "pages": len(pages),
        "chunks": len(chunks),
        "new_chunks": len(new_chunks),
        "removed_chunks": len(stale_ids),
        "collection": COLLECTION_NAME,
    }
    print(
        f"Indexed {result['pdf']}: {result['pages']} pages, "
        f"{result['chunks']} chunks ({result['new_chunks']} added, "
        f"{result['removed_chunks']} stale removed)."
    )
    return result


def index_pdfs() -> dict[str, Any]:
    """Compatibility entry point for indexing the assignment PDF."""
    return index_pdf()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF_PATH)
    parser.add_argument("--language", default="eng", help="Tesseract language code")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no-ocr", action="store_true")
    args = parser.parse_args()
    index_pdf(
        pdf_path=args.pdf,
        ocr=not args.no_ocr,
        language=args.language,
        dpi=args.dpi,
    )
