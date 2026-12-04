"""Tests for the assignment's JSON answer format."""

import json
import unittest
from types import SimpleNamespace

from src.assignment import answer_question
from src.assignment_output import serialize_answer


class AssignmentOutputTests(unittest.TestCase):
    def test_serializes_answer_with_chunk_ids_pages_and_quotes(self):
        source = SimpleNamespace(
            page_content="Keep the air pure and the surroundings clean.",
            metadata={"chunk_id": "book_a1_p0004_c000120_0002", "page": 4},
        )

        result = serialize_answer("How does pure air help?", "It supports health.", [source])

        self.assertEqual(
            set(result),
            {"question", "answer", "supporting_chunks"},
        )
        self.assertEqual(
            result["supporting_chunks"],
            [{
                "chunk_id": "book_a1_p0004_c000120_0002",
                "quote": "Keep the air pure and the surroundings clean.",
                "page": 4,
            }],
        )
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_omits_page_when_source_has_no_page_metadata(self):
        source = SimpleNamespace(
            page_content="An excerpt.",
            metadata={"chunk_id": "intro_01"},
        )

        evidence = serialize_answer("Question", "Answer", [source])["supporting_chunks"][0]

        self.assertEqual(evidence, {"chunk_id": "intro_01", "quote": "An excerpt."})

    def test_fails_when_evidence_has_no_chunk_id(self):
        source = SimpleNamespace(page_content="An excerpt.", metadata={"page": 1})

        with self.assertRaisesRegex(ValueError, "missing chunk_id"):
            serialize_answer("Question", "Answer", [source])

    def test_question_function_uses_pipeline_and_returns_assignment_shape(self):
        source = SimpleNamespace(
            page_content="The book says to keep the air pure.",
            metadata={"chunk_id": "air_02", "page": 3},
        )
        result = SimpleNamespace(
            question="How does pure air help?",
            answer="It supports health. [SOURCE 1]",
            source_docs=[source],
        )

        class FakePipeline:
            def invoke(self, question):
                self.question = question
                return result

        pipeline = FakePipeline()
        answer = answer_question(" How does pure air help? ", pipeline=pipeline)

        self.assertEqual(pipeline.question, "How does pure air help?")
        self.assertEqual(answer["answer"], result.answer)
        self.assertEqual(answer["supporting_chunks"][0]["chunk_id"], "air_02")

    def test_question_function_rejects_empty_question(self):
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            answer_question("   ", pipeline=object())


if __name__ == "__main__":
    unittest.main()
