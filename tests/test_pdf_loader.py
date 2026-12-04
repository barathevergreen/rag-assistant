"""Tests for PDF loading, OCR and indexing behavior."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class FakeDocument:
    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


class FakePdf(list):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def load_pdf_loader_with_stubs():
    pymupdf = types.ModuleType("pymupdf")
    core = types.ModuleType("langchain_core")
    core.__path__ = []
    documents = types.ModuleType("langchain_core.documents")
    documents.Document = FakeDocument
    splitters = types.ModuleType("langchain_text_splitters")

    class RecursiveCharacterTextSplitter:
        def __init__(self, **kwargs):
            pass

        def split_documents(self, docs):
            return docs

    splitters.RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter
    modules = {
        "pymupdf": pymupdf,
        "langchain_core": core,
        "langchain_core.documents": documents,
        "langchain_text_splitters": splitters,
    }

    source = Path(__file__).parents[1] / "src" / "ingestion" / "pdf_loader.py"
    spec = importlib.util.spec_from_file_location("pdf_loader_under_test", source)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    module.pymupdf = pymupdf
    return module, pymupdf


class PdfLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader, cls.pymupdf = load_pdf_loader_with_stubs()

    def test_ocr_fallback_is_used_for_image_only_page(self):
        page = types.SimpleNamespace(get_text=lambda *_args, **_kwargs: "")
        self.pymupdf.open = lambda _path: FakePdf([page])
        with tempfile.NamedTemporaryFile(suffix=".pdf") as pdf_file:
            with patch.object(
                self.loader,
                "_ocr_page",
                return_value="Text extracted from the scanned page.",
            ) as ocr:
                docs = self.loader.load_pdf(pdf_file.name)

        ocr.assert_called_once()
        self.assertEqual(len(docs), 1)
        self.assertTrue(docs[0].metadata["ocr_used"])
        self.assertEqual(docs[0].metadata["page"], 1)

    def test_embedded_text_avoids_ocr(self):
        page = types.SimpleNamespace(
            get_text=lambda *_args, **_kwargs: "Embedded text " * 10
        )
        self.pymupdf.open = lambda _path: FakePdf([page])
        with tempfile.NamedTemporaryFile(suffix=".pdf") as pdf_file:
            with patch.object(self.loader, "_ocr_page") as ocr:
                docs = self.loader.load_pdf(pdf_file.name)

        ocr.assert_not_called()
        self.assertFalse(docs[0].metadata["ocr_used"])

    def test_native_ocr_uses_requested_language_and_dpi(self):
        text_page = object()
        page = types.SimpleNamespace(
            get_textpage_ocr=Mock(return_value=text_page),
            get_text=Mock(return_value="Recognized text."),
        )

        text = self.loader._ocr_page(page, language="eng", dpi=300)

        self.assertEqual(text, "Recognized text.")
        page.get_textpage_ocr.assert_called_once_with(
            language="eng",
            dpi=300,
            full=True,
        )
        page.get_text.assert_called_once_with(
            "text",
            textpage=text_page,
            sort=True,
        )

    def test_native_ocr_error_explains_language_data_setup(self):
        page = types.SimpleNamespace(
            get_textpage_ocr=Mock(side_effect=RuntimeError("No tessdata found"))
        )

        with self.assertRaisesRegex(RuntimeError, "TESSDATA_PREFIX"):
            self.loader._ocr_page(page, language="eng", dpi=300)

    def test_chunks_receive_stable_ids_and_keep_page_metadata(self):
        source = FakeDocument(
            "A page of source text.",
            {
                "document_id": "bookfingerprint",
                "page": 7,
                "start_index": 120,
            },
        )

        chunks = self.loader.chunk_pdf_documents([source])

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].metadata["page"], 7)
        self.assertEqual(
            chunks[0].metadata["chunk_id"],
            "bookfingerprint_p0007_c000120_0001",
        )
        self.assertNotIn("start_index", chunks[0].metadata)


if __name__ == "__main__":
    unittest.main()
