"""Tests for source-label validation and insufficient-evidence answers."""

import unittest
from types import SimpleNamespace

from src.citations import (
    INSUFFICIENT_EVIDENCE,
    INSUFFICIENT_EVIDENCE_MARKER,
    CitationValidationError,
    normalize_source_labels,
    validate_citations,
)
from src.pipeline import RAGPipeline


class CitationValidationTests(unittest.TestCase):
    def test_normalizes_combined_labels_and_accepts_cited_sentences(self):
        answer = (
            "The book explains:\n"
            "- Keep the body strong. [Source 1, Source 2]\n"
            "- Keep germs out [SOURCE 1].\n"
            "Clean air matters. [SOURCE 2] Fresh air helps. [SOURCE 1]"
        )
        normalized = normalize_source_labels(answer)

        self.assertIn("[SOURCE 1, 2]", normalized)
        validate_citations(normalized, 2)

    def test_combined_labels_and_initials(self):
        answer = normalize_source_labels(
            "**Author:** Thomas D. Tuttle wrote the book. [source 1,2, SOURCE 3]"
        )
        self.assertEqual(answer, "**Author:** Thomas D. Tuttle wrote the book. [SOURCE 1, 2, 3]")
        validate_citations(answer, 3)
        with self.assertRaises(CitationValidationError):
            validate_citations(answer, 2)
        with self.assertRaises(CitationValidationError):
            validate_citations("Uncited fact. Thomas D. Tuttle wrote it. [SOURCE 1, 2]", 2)

    def test_rejects_uncited_sentences_and_bullets(self):
        answers = [
            "First sentence. Second sentence. [SOURCE 1]",
            '"First sentence." Second sentence. [SOURCE 1]',
            "- First point. [SOURCE 1]\n- Second point.",
            "- First sentence. Second sentence. [SOURCE 1]",
        ]
        for answer in answers:
            with self.subTest(answer=answer), self.assertRaises(CitationValidationError):
                validate_citations(answer, 1)

    def test_rejects_unknown_or_malformed_source_labels(self):
        for answer in (
            "Claim. [SOURCE 2]",
            "Claim. [SOURCE 0]",
            "Claim. [SOURCE 1] [SOURCE X]",
            "Claim. [SOURCE 1 [SOURCE 1]",
            "Claim. [SOURCE 1, 0]",
            "Claim. [SOURCE 1, X]",
            "- A fact from the source. [SOURCE 1]",
            "An uncited heading:",
        ):
            with self.subTest(answer=answer), self.assertRaises(CitationValidationError):
                validate_citations(answer, 1)

    def test_insufficient_evidence_is_allowed_without_citation(self):
        validate_citations(INSUFFICIENT_EVIDENCE, 0)
        validate_citations(f"{INSUFFICIENT_EVIDENCE} [SOURCE 1]", 1)
        with self.assertRaises(CitationValidationError):
            validate_citations("The evidence is insufficient. Invented claim.", 0)
        with self.assertRaises(CitationValidationError):
            validate_citations(f"{INSUFFICIENT_EVIDENCE} Invented claim. [SOURCE 1]", 1)
        with self.assertRaises(CitationValidationError):
            validate_citations(f"{INSUFFICIENT_EVIDENCE} [SOURCE 2]", 1)


class FakeChain:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.inputs = []

    def invoke(self, inputs):
        self.inputs.append(inputs)
        return next(self.answers)

    async def ainvoke(self, inputs):
        return self.invoke(inputs)


class PipelineCitationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.doc = SimpleNamespace(page_content="The book says so.", metadata={})
        self.pipeline = RAGPipeline.__new__(RAGPipeline)
        self.pipeline._final_k = 1
        self.pipeline._retriever = SimpleNamespace(invoke=lambda _question: [self.doc])

    async def test_async_retries_before_emitting_the_validated_answer(self):
        chain = FakeChain(["An uncited answer.", "A cited answer. [Source 1]"])
        self.pipeline._gen_chain = chain

        events = [event async for event in self.pipeline.astream("Question?")]

        self.assertEqual([event["type"] for event in events], ["retrieval", "token", "done"])
        self.assertEqual(events[1]["token"], "A cited answer. [SOURCE 1]")
        self.assertIn("failed validation", chain.inputs[1]["citation_feedback"])

    async def test_async_never_emits_an_invalid_answer_when_retry_fails(self):
        self.pipeline._gen_chain = FakeChain(["Uncited.", "Still uncited."])
        events = []
        with self.assertRaises(CitationValidationError):
            async for event in self.pipeline.astream("Question?"):
                events.append(event)
        self.assertEqual([event["type"] for event in events], ["retrieval"])

    async def test_async_short_abstention_displays_configured_guidance(self):
        chain = FakeChain([f"  {INSUFFICIENT_EVIDENCE_MARKER}\n"])
        self.pipeline._gen_chain = chain

        events = [event async for event in self.pipeline.astream("Question?")]

        self.assertEqual(events[1]["token"], INSUFFICIENT_EVIDENCE)
        self.assertEqual(chain.inputs[0]["insufficient_evidence"], INSUFFICIENT_EVIDENCE_MARKER)

    def test_sync_short_abstention_displays_configured_guidance(self):
        self.pipeline._gen_chain = FakeChain([INSUFFICIENT_EVIDENCE_MARKER])
        self.assertEqual(self.pipeline.invoke("Question?").answer, INSUFFICIENT_EVIDENCE)

    async def test_abstention_with_extra_uncited_claim_is_not_accepted(self):
        self.pipeline._gen_chain = FakeChain([
            f"{INSUFFICIENT_EVIDENCE_MARKER} Invented claim.",
            "Another uncited claim.",
        ])
        with self.assertRaises(CitationValidationError):
            _ = [event async for event in self.pipeline.astream("Question?")]

    def test_sync_retries_and_handles_no_retrieved_sources(self):
        self.pipeline._gen_chain = FakeChain(["Uncited.", "Cited. [SOURCE 1]"])
        result = self.pipeline.invoke("Question?")
        self.assertEqual(result.answer, "Cited. [SOURCE 1]")
        self.pipeline._retriever = SimpleNamespace(invoke=lambda _question: [])
        self.assertEqual(self.pipeline.invoke("Question?").answer, INSUFFICIENT_EVIDENCE)


if __name__ == "__main__":
    unittest.main()
