"""Tests for the Chainlit answer-evaluation flow."""

import asyncio
import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import APIConnectionError, AuthenticationError, NotFoundError, RateLimitError

from src.evaluation.answer_quality import AnswerQuality, Claim, JudgeResponse, ClaimJudgment


class FakeMessage:
    def __init__(self, content="", **kwargs):
        self.content = content
        self.id = "answer-id"
        self.actions = []
        self.elements = []
        self.update = AsyncMock()

    async def stream_token(self, token):
        self.content += token

    async def send(self):
        return self


class FakeStep:
    def __init__(self, **kwargs):
        self.output = ""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class FakeTaskList:
    instances = []

    def __init__(self, status):
        self.status = status
        self.tasks = []
        self.send = AsyncMock()
        self.remove = AsyncMock()
        self.instances.append(self)

    async def add_task(self, task):
        self.tasks.append(task)


class AppEvaluationTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        client = MagicMock()
        client.get_collection.return_value.get.return_value = {
            "documents": ["Evidence"], "metadatas": [{"chunk_id": "id"}]
        }
        vectorstore = MagicMock()
        vectorstore.get.return_value = {"ids": ["id"]}
        with patch("chromadb.PersistentClient", return_value=client), \
             patch("langchain_chroma.Chroma", return_value=vectorstore), \
             patch("langchain_ollama.ChatOllama"), \
             patch("src.embeddings.models.create_from_registry", return_value=(MagicMock(), {})):
            cls.app = importlib.import_module("src.app")

    def setUp(self):
        FakeTaskList.instances.clear()
        self.state = {
            "settings": {"conversation_memory": False, "show_sources": False},
            "history": [{"role": "user", "content": "Previous"}],
            "evaluation_requests": {},
        }
        self.session = SimpleNamespace(
            get=lambda key, default=None: self.state.get(key, default),
            set=lambda key, value: self.state.__setitem__(key, value),
        )

    async def test_answer_does_not_evaluate_until_its_button_is_clicked(self):
        class Pipeline:
            async def astream(self, question):
                yield {"type": "retrieval", "docs": [], "retrieval_ms": 1}
                yield {"type": "token", "token": "A cited answer. [SOURCE 1]"}
                yield {"type": "done", "elapsed_ms": 2}

        self.state["pipeline"] = Pipeline()
        judge = AsyncMock()
        with patch.object(self.app.cl, "user_session", self.session), \
             patch.object(self.app.cl, "Message", FakeMessage), \
             patch.object(self.app.cl, "Step", FakeStep), \
             patch.object(self.app, "evaluate_answer", judge):
            await self.app.on_message(SimpleNamespace(content="Question?"))

        judge.assert_not_awaited()
        request = self.state["evaluation_requests"]["answer-id"]
        self.assertEqual(request.answer, "A cited answer. [SOURCE 1]")
        self.assertEqual(request.message.actions[0].label, "Evaluate Answer")
        self.assertEqual(request.message.actions[0].payload, {"message_id": "answer-id"})

    async def test_openai_request_failure_is_shown_without_saving_an_answer(self):
        error = APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))

        class Pipeline:
            async def astream(self, question):
                raise error
                yield

        self.state["pipeline"] = Pipeline()
        messages = []

        class RecordedMessage(FakeMessage):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                messages.append(self)

        with patch.object(self.app.cl, "user_session", self.session), \
             patch.object(self.app.cl, "Message", RecordedMessage), \
             self.assertLogs(self.app.logger, level="ERROR"):
            await self.app.on_message(SimpleNamespace(content="Question?"))

        self.assertIn("OpenAI request failed", messages[0].content)
        self.assertIn("network connection", messages[0].content)
        self.assertEqual(self.state["evaluation_requests"], {})
        self.assertEqual(len(self.state["history"]), 1)

    async def test_openai_errors_show_safe_specific_guidance(self):
        request = httpx.Request("POST", "https://api.openai.com")
        response = httpx.Response(429, request=request)
        cases = [
            (AuthenticationError("secret", response=response, body=None), "Authentication failed"),
            (RateLimitError("secret", response=response, body={"code": "insufficient_quota"}), "API quota"),
            (RateLimitError("secret", response=response, body={"code": "rate_limit_exceeded"}), "rate limit"),
            (NotFoundError("secret", response=response, body=None), "could not find the model"),
        ]
        with self.assertLogs(self.app.logger, level="ERROR"):
            for error, expected in cases:
                with self.subTest(error=type(error).__name__, expected=expected):
                    message = FakeMessage()
                    await self.app._report_openai_error(message, error)
                    self.assertIn(expected, message.content)
                    self.assertNotIn("secret", message.content)

    async def test_button_evaluates_its_own_answer_and_warns_only_once_on_retry(self):
        first = FakeMessage("**Answer:**\n\nFirst answer.")
        second = FakeMessage("**Answer:**\n\nSecond answer.")
        first.id, second.id = "first", "second"
        first_history = {"role": "assistant", "content": first.content}
        second_history = {"role": "assistant", "content": second.content}
        request_type = self.app.EvaluationRequest
        self.state["evaluation_requests"] = {
            "first": request_type("First?", "First answer.", [], first, "**Answer:**\n\n", first_history),
            "second": request_type("Second?", "Second answer.", [], second, "**Answer:**\n\n", second_history),
        }
        judgment = JudgeResponse(
            relevance="relevant", relevance_reason="Relevant",
            claims=[ClaimJudgment(
                claim_id=1, supported_by_context=False,
                cited_sources_support=False, explanation="Not supported",
            )],
        )
        quality = AnswerQuality(
            claims=(Claim("First answer.", (1,)),), judgment=judgment,
            faithfulness=0.0, answer_relevancy=None,
        )
        action = SimpleNamespace(
            payload={"message_id": "first"}, remove=AsyncMock(), send=AsyncMock()
        )
        supported = AnswerQuality(
            claims=(Claim("First answer.", (1,)),),
            judgment=JudgeResponse(
                relevance="relevant", relevance_reason="Relevant",
                claims=[ClaimJudgment(
                    claim_id=1, supported_by_context=True,
                    cited_sources_support=True, explanation="Supported",
                )],
            ),
            faithfulness=1.0, answer_relevancy=0.8,
        )
        judge = AsyncMock(side_effect=[quality, quality, supported])
        with patch.object(self.app.cl, "user_session", self.session), \
             patch.object(self.app.cl, "Step", FakeStep), \
             patch.object(self.app.cl, "TaskList", FakeTaskList), \
             patch.object(self.app, "evaluate_answer", judge):
            await self.app.on_evaluate_answer(action)
            await self.app.on_evaluate_answer(action)
            self.assertEqual(first.content.count("**Uncertainty:**"), 1)
            await self.app.on_evaluate_answer(action)

        self.assertEqual(judge.await_args.args[:3], ("First?", "First answer.", []))
        self.assertNotIn("Uncertainty", first.content)
        self.assertEqual(first_history["content"], first.content)
        self.assertNotIn("Uncertainty", second.content)
        self.assertEqual(action.send.await_count, 2)
        self.assertNotIn("first", self.state["evaluation_requests"])

    async def test_running_indicator_exists_until_evaluation_finishes(self):
        message = FakeMessage("**Answer:**\n\nAnswer.")
        history = {"role": "assistant", "content": message.content}
        request = self.app.EvaluationRequest("Question?", "Answer.", [], message, "**Answer:**\n\n", history)
        self.state["evaluation_requests"] = {message.id: request}
        action = SimpleNamespace(payload={"message_id": message.id}, remove=AsyncMock(), send=AsyncMock())
        started = asyncio.Event()
        release = asyncio.Event()

        async def evaluate(*args):
            started.set()
            await release.wait()
            return AnswerQuality(claims=(), judgment=None, abstained=True)

        with patch.object(self.app.cl, "user_session", self.session), \
             patch.object(self.app.cl, "Step", FakeStep), \
             patch.object(self.app.cl, "TaskList", FakeTaskList), \
             patch.object(self.app, "evaluate_answer", side_effect=evaluate):
            evaluation = asyncio.create_task(self.app.on_evaluate_answer(action))
            await started.wait()
            indicator = FakeTaskList.instances[0]
            indicator.send.assert_awaited_once()
            indicator.remove.assert_not_awaited()
            self.assertEqual(indicator.tasks[0].status, self.app.cl.TaskStatus.RUNNING)
            await self.app.on_evaluate_answer(action)
            self.assertEqual(len(FakeTaskList.instances), 1)
            release.set()
            await evaluation
            indicator.remove.assert_awaited_once()

    async def test_cancelled_evaluation_removes_indicator_and_restores_button(self):
        message = FakeMessage("**Answer:**\n\nAnswer.")
        history = {"role": "assistant", "content": message.content}
        request = self.app.EvaluationRequest("Question?", "Answer.", [], message, "**Answer:**\n\n", history)
        self.state["evaluation_requests"] = {message.id: request}
        action = SimpleNamespace(payload={"message_id": message.id}, remove=AsyncMock(), send=AsyncMock())
        started = asyncio.Event()

        async def evaluate(*args):
            started.set()
            await asyncio.Event().wait()

        with patch.object(self.app.cl, "user_session", self.session), \
             patch.object(self.app.cl, "Step", FakeStep), \
             patch.object(self.app.cl, "TaskList", FakeTaskList), \
             patch.object(self.app, "evaluate_answer", side_effect=evaluate):
            evaluation = asyncio.create_task(self.app.on_evaluate_answer(action))
            await started.wait()
            evaluation.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await evaluation
        FakeTaskList.instances[0].remove.assert_awaited_once()
        action.send.assert_awaited_once_with(for_id=message.id)
        self.assertFalse(request.running)

    async def test_failed_evaluation_removes_indicator_and_offers_retry(self):
        message = FakeMessage("**Answer:**\n\nAnswer.")
        history = {"role": "assistant", "content": message.content}
        request = self.app.EvaluationRequest("Question?", "Answer.", [], message, "**Answer:**\n\n", history)
        self.state["evaluation_requests"] = {message.id: request}
        action = SimpleNamespace(payload={"message_id": message.id}, remove=AsyncMock(), send=AsyncMock())
        with patch.object(self.app.cl, "user_session", self.session), \
             patch.object(self.app.cl, "Step", FakeStep), \
             patch.object(self.app.cl, "TaskList", FakeTaskList), \
             patch.object(self.app, "evaluate_answer", side_effect=ValueError("Invalid output")), \
             self.assertLogs(self.app.logger, level="WARNING"):
            await self.app.on_evaluate_answer(action)
        FakeTaskList.instances[0].remove.assert_awaited_once()
        action.send.assert_awaited_once_with(for_id=message.id)
        self.assertFalse(request.running)


if __name__ == "__main__":
    unittest.main()
