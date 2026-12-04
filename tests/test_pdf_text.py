"""Tests for normalization of extracted PDF text."""

import unittest

from src.ingestion.pdf_text import normalize_page_text, remove_repeated_marginalia


class PdfTextTests(unittest.TestCase):
    def test_normalizes_hyphenated_and_wrapped_lines_preserving_paragraphs(self):
        text = "CHAPTER I\n\nA hyphen-\nated word continues\non another line.\n\nSECTION II\nA new section."

        self.assertEqual(
            normalize_page_text(text),
            "CHAPTER I\n\nA hyphenated word continues on another line.\n\n"
            "SECTION II\nA new section.",
        )

    def test_removes_repeated_headers_and_page_numbers(self):
        pages = [
            "PRINCIPLES OF PUBLIC HEALTH\nPage 1\nFirst page body.",
            "PRINCIPLES OF PUBLIC HEALTH\nPage 2\nSecond page body.",
            "PRINCIPLES OF PUBLIC HEALTH\nPage 3\nThird page body.",
        ]

        cleaned = remove_repeated_marginalia(pages)

        self.assertEqual(cleaned, ["First page body.", "Second page body.", "Third page body."])

    def test_removes_page_number_even_for_short_documents(self):
        self.assertEqual(
            remove_repeated_marginalia(["Page 1\nOnly page body."]),
            ["Only page body."],
        )


if __name__ == "__main__":
    unittest.main()
