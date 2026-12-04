"""Tests for configured chat-model selection and provider routing."""

import asyncio
import os
import unittest
from unittest.mock import patch

import httpx
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from src.chat_model import create_chat_model
from src.pipeline import RAGPipeline, RAG_PROMPT


class ChatModelTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.dotenv = patch("src.chat_model.load_dotenv")
        self.dotenv.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(self.dotenv.stop)

    def test_defaults_to_configured_local_model(self):
        with patch("langchain_ollama.ChatOllama") as chat:
            llm, settings = create_chat_model(
                {"model": "local-model", "temperature": 0.2}
            )
        chat.assert_called_once_with(model="local-model", temperature=0.2)
        self.assertIs(llm, chat.return_value)
        self.assertEqual(settings["provider"], "ollama")
        self.assertEqual(settings["model"], "local-model")

    def test_openai_environment_override_and_model_selection(self):
        with patch.dict(os.environ, {
            "LLM_PROVIDER": "openai", "OPENAI_API_KEY": "test-key",
            "OPENAI_MODEL": "test-model",
        }), patch("langchain_openai.ChatOpenAI") as chat:
            llm, settings = create_chat_model({"provider": "ollama"})
        chat.assert_called_once_with(model="test-model", temperature=0.0)
        self.assertIs(llm, chat.return_value)
        self.assertEqual(settings["provider"], "openai")
        self.assertEqual(settings["model"], "test-model")
        self.assertNotIn("test-key", repr(settings))

    def test_openai_configured_default_and_missing_key(self):
        with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
            create_chat_model({"provider": "openai"})
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
             patch("langchain_openai.ChatOpenAI") as chat:
            _, settings = create_chat_model({"provider": "openai"})
        chat.assert_called_once_with(model="gpt-4o-mini", temperature=0.0)
        self.assertEqual(settings["model"], "gpt-4o-mini")

    def test_rejects_unknown_provider_and_empty_model(self):
        with self.assertRaisesRegex(ValueError, "Unsupported LLM_PROVIDER"):
            create_chat_model({"provider": "other"})
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "OPENAI_MODEL": ""}):
            with self.assertRaisesRegex(ValueError, "OPENAI_MODEL"):
                create_chat_model({"provider": "openai"})

    def test_openai_routes_pipeline_request_and_validates_answer_offline(self):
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
                    "message": {
                        "role": "assistant",
                        "content": "**Topic:** A supported fact. [SOURCE 1]",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })

        client = httpx.Client(transport=httpx.MockTransport(respond))
        self.addCleanup(client.close)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
             patch(
                 "langchain_openai.ChatOpenAI",
                 side_effect=lambda **kwargs: ChatOpenAI(http_client=client, **kwargs),
             ):
            llm, _ = create_chat_model({"provider": "openai"})
            pipeline = object.__new__(RAGPipeline)
            pipeline._gen_chain = RAG_PROMPT | llm | StrOutputParser()
            answer = pipeline._generate_validated(
                "Question?", [Document(page_content="A supported fact.")]
            )

        self.assertEqual(answer, "**Topic:** A supported fact. [SOURCE 1]")
        async def run_async():
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as async_client:
                with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
                     patch(
                         "langchain_openai.ChatOpenAI",
                         side_effect=lambda **kwargs: ChatOpenAI(
                             http_async_client=async_client, **kwargs
                         ),
                     ):
                    llm, _ = create_chat_model({"provider": "openai"})
                    pipeline = object.__new__(RAGPipeline)
                    pipeline._gen_chain = RAG_PROMPT | llm | StrOutputParser()
                    return await pipeline._agenerate_validated(
                        "Question?", [Document(page_content="A supported fact.")]
                    )

        self.assertEqual(asyncio.run(run_async()), answer)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0].url.host, "api.openai.com")
        self.assertIn(b"A supported fact.", requests[0].content)


if __name__ == "__main__":
    unittest.main()
