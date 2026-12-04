"""Load, OCR, normalize and split PDF pages into attributable chunks."""

import json
import logging
import os
import sys
import time
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.pdf_text import normalize_page_text, remove_repeated_marginalia

logger = logging.getLogger(__name__)


def _ocr_page(page, language: str, dpi: int) -> str:
    """OCR one page with PyMuPDF's Tesseract-backed OCR engine."""
    try:
        text_page = page.get_textpage_ocr(
            language=language,
            dpi=dpi,
            full=True,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            "PyMuPDF could not initialize OCR. Install Tesseract and its "
            "language data, or set TESSDATA_PREFIX to the directory containing "
            "the requested .traineddata file."
        ) from exc

    return page.get_text("text", textpage=text_page, sort=True)


def load_pdf(
    pdf_path: str,
    ocr: bool = True,
    language: str = "eng",
    dpi: int = 300,
    min_text_chars: int = 30,
) -> list[Document]:
    """Extract each PDF page, using OCR when embedded text is absent."""

    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    page_texts = []
    page_ocr_flags = []

    # OCR results are cached on disk so a restart resumes instead of redoing
    # every page. Set OCR_CACHE_DIR to a persistent volume path.
    cache_file = None
    cache: dict[str, str] = {}
    cache_dir = os.environ.get("OCR_CACHE_DIR")
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache_file = Path(cache_dir) / f"{path.stem}.{dpi}.{language}.jsonl"
        if cache_file.is_file():
            for line in cache_file.read_text().splitlines():
                try:
                    row = json.loads(line)
                    cache[str(row["page"])] = row["text"]
                except (ValueError, KeyError):
                    continue

    with pymupdf.open(path) as pdf:
        total = len(pdf)
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text", sort=True).strip()
            used_ocr = False
            if ocr and len(text) < min_text_chars:
                if str(page_number) in cache:
                    text = cache[str(page_number)]
                else:
                    started = time.time()
                    text = _ocr_page(page, language=language, dpi=dpi)
                    if cache_file is not None:
                        with cache_file.open("a") as fh:
                            fh.write(json.dumps({"page": page_number, "text": text}) + "\n")
                    print(
                        f"[ocr] page {page_number}/{total} "
                        f"({time.time() - started:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
                used_ocr = True
                if len(text.strip()) < min_text_chars:
                    logger.warning(
                        "OCR returned little or no text for %s page %s",
                        path.name,
                        page_number,
                    )
            page_texts.append(text)
            page_ocr_flags.append(used_ocr)

        page_texts = remove_repeated_marginalia(page_texts)
        page_texts = [normalize_page_text(text) for text in page_texts]
        total_pages = len(pdf)

    documents = []
    for page_number, (text, used_ocr) in enumerate(
        zip(page_texts, page_ocr_flags), start=1
    ):
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path.resolve()),
                    "filename": path.name,
                    "page": page_number,
                    "total_pages": total_pages,
                    "ocr_used": used_ocr,
                },
            )
        )
    return documents


def chunk_pdf_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split pages into chunks, retaining page metadata and stable IDs."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )

    chunks = splitter.split_documents(documents)
    for chunk_number, chunk in enumerate(chunks, start=1):
        source_id = chunk.metadata.get("document_id", chunk.metadata.get("filename", "pdf"))
        page = chunk.metadata.get("page", 0)
        start_index = chunk.metadata.get("start_index", 0)
        chunk.metadata["chunk_id"] = (
            f"{source_id}_p{int(page):04d}_c{int(start_index):06d}_{chunk_number:04d}"
        )
        chunk.metadata.pop("start_index", None)
    return chunks
