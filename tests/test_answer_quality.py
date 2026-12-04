"""Tests for answer evaluation and citation-support judgments."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from openai import APIConnectionError
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.citations import INSUFFICIENT_EVIDENCE
from src.evaluation.answer_quality import (
    AnswerQuality,
    JudgeResponse,
    _ragas_scores,
    evaluate_answer,
    extract_claims,
    render_evaluation,
)


class FakeJudge:
    def __init__(self, response):
        self.response = response
        self.calls = []
        self.schema = None

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.schema.model_validate_json(self.response)


def judge_response(supported=True, cited=True):
    return json.dumps({
        "relevance": "relevant",
        "relevance_reason": "The answer addresses the question.",
        "claims": [{
            "claim_id": 1,
            "supported_by_context": supported,
            "cited_sources_support": cited,
            "explanation": "Evidence checked.",
        }],
    })


class AnswerQualityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.docs = [Document(page_content="Fresh air is important for health.")]
        self.answer = "- The book recommends fresh air. [SOURCE 1]"

    async def test_supported_answer_has_ragas_scores_and_no_warning(self):
        judge = FakeJudge(judge_response())
        with patch("src.evaluation.answer_quality._ragas_scores", new=AsyncMock(return_value=(1.0, 0.4))):
            result = await evaluate_answer("Question?", self.answer, self.docs, judge, object())
        self.assertIs(result.uncertain, False)
        self.assertIn("Groundedness (RAGAS faithfulness): **1.00**", render_evaluation(result))
        self.assertIn("Answer relevance (RAGAS): **0.40**", render_evaluation(result))
        self.assertIn("Uncertainty flag: No", render_evaluation(result))
        self.assertIs(judge.schema, JudgeResponse)
        self.assertNotIn("format", judge.calls[0][1])

    async def test_openai_judge_uses_supported_structured_output(self):
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(200, request=request, json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o-mini",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": judge_response()},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            llm = ChatOpenAI(model="gpt-4o-mini", api_key="test-key", http_async_client=client)
            with patch("src.evaluation.answer_quality._ragas_scores", new=AsyncMock(return_value=(1.0, 0.8))):
                result = await evaluate_answer("Question?", self.answer, self.docs, llm, object())

        self.assertIs(result.uncertain, False)
        payload = json.loads(requests[0].content)
        self.assertNotIn("format", payload)
        self.assertEqual(payload["response_format"]["type"], "json_schema")

    async def test_ollama_judge_retains_schema_constrained_output(self):
        llm = ChatOllama(model="test-model")

        async def chat(**kwargs):
            async def stream():
                yield {
                    "model": "test-model", "done": True,
                    "message": {"role": "assistant", "content": judge_response()},
                }
            return stream()

        with patch.object(llm._async_client, "chat", side_effect=chat) as mock_chat, \
             patch("src.evaluation.answer_quality._ragas_scores", new=AsyncMock(return_value=(1.0, 0.8))):
            result = await evaluate_answer("Question?", self.answer, self.docs, llm, object())

        self.assertIs(result.uncertain, False)
        self.assertEqual(mock_chat.call_args.kwargs["format"]["title"], "JudgeResponse")

    async def test_unsupported_claim_or_wrong_citation_triggers_warning(self):
        for supported, cited in ((False, False), (True, False)):
            with self.subTest(supported=supported, cited=cited):
                with patch("src.evaluation.answer_quality._ragas_scores", new=AsyncMock(return_value=(1.0, 0.8))):
                    result = await evaluate_answer(
                        "Question?", self.answer, self.docs,
                        FakeJudge(judge_response(supported=supported, cited=cited)), object(),
                    )
                self.assertIs(result.uncertain, True)
                self.assertIn("Needs review", render_evaluation(result))

    async def test_low_faithfulness_is_uncertain(self):
        with patch("src.evaluation.answer_quality._ragas_scores", new=AsyncMock(return_value=(0.5, 0.8))):
            result = await evaluate_answer(
                "Question?", self.answer, self.docs, FakeJudge(judge_response()), object()
            )
        self.assertIs(result.uncertain, True)

    async def test_failed_judge_is_unknown_not_automatic_uncertainty(self):
        with patch("src.evaluation.answer_quality._ragas_scores", new=AsyncMock(return_value=(1.0, 0.8))):
            with self.assertLogs("src.evaluation.answer_quality", level="WARNING"):
                result = await evaluate_answer(
                    "Question?", self.answer, self.docs, FakeJudge("invalid"), object()
                )
        self.assertIsNone(result.uncertain)
        self.assertIn("Uncertainty flag: Unknown", render_evaluation(result))
        self.assertIn("Citation validity: **Not assessed**", render_evaluation(result))

    async def test_duplicate_judgments_do_not_produce_a_citation_score(self):
        response = json.loads(judge_response())
        response["claims"].append(response["claims"][0])
        with patch("src.evaluation.answer_quality._ragas_scores", new=AsyncMock(return_value=(1.0, 0.8))):
            with self.assertLogs("src.evaluation.answer_quality", level="WARNING"):
                result = await evaluate_answer(
                    "Question?", self.answer, self.docs, FakeJudge(json.dumps(response)), object()
                )
        self.assertIsNone(result.judgment)
        self.assertIsNone(result.uncertain)

    async def test_abstention_does_not_run_evaluation(self):
        for answer, docs in (
            (INSUFFICIENT_EVIDENCE, []),
            (f"{INSUFFICIENT_EVIDENCE} [SOURCE 1]", self.docs),
        ):
            with self.subTest(answer=answer), patch(
                "src.evaluation.answer_quality._ragas_scores", new_callable=AsyncMock
            ) as scores:
                judge = FakeJudge("")
                result = await evaluate_answer("Question?", answer, docs, judge, object())
                scores.assert_not_awaited()
                self.assertEqual(judge.calls, [])
                self.assertIs(result.uncertain, True)
                self.assertIn("abstained", render_evaluation(result))
                self.assertIn("checks were skipped", render_evaluation(result))

    async def test_ragas_metric_failure_does_not_erase_other_score(self):
        first = SimpleNamespace(name="faithfulness", single_turn_ascore=AsyncMock(side_effect=ValueError("bad output")))
        second = SimpleNamespace(name="answer_relevancy", single_turn_ascore=AsyncMock(return_value=0.8))
        with patch("src.evaluation.answer_quality.LangchainLLMWrapper"), \
             patch("src.evaluation.answer_quality.LangchainEmbeddingsWrapper"), \
             patch("src.evaluation.answer_quality.Faithfulness", return_value=first), \
             patch("src.evaluation.answer_quality.AnswerRelevancy", return_value=second), \
             self.assertLogs("src.evaluation.answer_quality", level="WARNING"):
            scores = await _ragas_scores("Question?", self.answer, self.docs, object(), object())
        self.assertEqual(scores, (None, 0.8))
        sample = second.single_turn_ascore.await_args.args[0]
        self.assertEqual(sample.retrieved_contexts, [self.docs[0].page_content])
        self.assertNotIn("[SOURCE 1]", sample.response)

    async def test_openai_failure_in_one_ragas_metric_preserves_other_score(self):
        error = APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))
        first = SimpleNamespace(name="faithfulness", single_turn_ascore=AsyncMock(side_effect=error))
        second = SimpleNamespace(name="answer_relevancy", single_turn_ascore=AsyncMock(return_value=0.8))
        with patch("src.evaluation.answer_quality.LangchainLLMWrapper"), \
             patch("src.evaluation.answer_quality.LangchainEmbeddingsWrapper"), \
             patch("src.evaluation.answer_quality.Faithfulness", return_value=first), \
             patch("src.evaluation.answer_quality.AnswerRelevancy", return_value=second), \
             self.assertLogs("src.evaluation.answer_quality", level="WARNING"):
            scores = await _ragas_scores("Question?", self.answer, self.docs, object(), object())
        self.assertEqual(scores, (None, 0.8))

    def test_extracts_each_sentence_and_its_own_citations(self):
        claims = extract_claims("Book says:\n- First. [SOURCE 1] Second. [SOURCE 2]", 2)
        self.assertEqual([claim.source_numbers for claim in claims], [(1,), (2,)])
        self.assertEqual([claim.text for claim in claims], ["First.", "Second."])

    def test_extracts_combined_citations_and_name_initials(self):
        claims = extract_claims("Thomas D. Tuttle wrote the book. [SOURCE 1, 2]", 2)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].source_numbers, (1, 2))
        self.assertEqual(claims[0].text, "Thomas D. Tuttle wrote the book.")

    def test_unavailable_evaluation_is_unknown(self):
        rendered = render_evaluation(AnswerQuality(
            claims=(), judgment=None, warning="Evaluation failed."
        ))
        self.assertIn("Uncertainty flag: Unknown", rendered)
        self.assertIn("Not assessed", rendered)
        self.assertIn("Evaluation failed.", rendered)


if __name__ == "__main__":
    unittest.main()
