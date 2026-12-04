"""Create the configured chat model for both the app and assignment CLI."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel


def create_chat_model(config: dict[str, Any]) -> tuple[BaseChatModel, dict[str, Any]]:
    """Create the selected model and return its non-secret resolved settings."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    provider = os.getenv("LLM_PROVIDER", config.get("provider", "ollama")).strip().lower()
    temperature = config.get("temperature", 0.0)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        model = config.get("model", "deepseek-r1:7b")
        llm = ChatOllama(model=model, temperature=temperature)
    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        if not os.getenv("OPENAI_API_KEY", "").strip():
            raise RuntimeError(
                "OpenAI is selected but OPENAI_API_KEY is missing. "
                "Set it in the environment or the project's .env file."
            )
        model = os.getenv("OPENAI_MODEL", config.get("openai_model", "gpt-4o-mini")).strip()
        if not model:
            raise ValueError("OPENAI_MODEL must not be empty.")
        llm = ChatOpenAI(model=model, temperature=temperature)
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER {provider!r}; choose 'ollama' or 'openai'."
        )

    return llm, {"provider": provider, "model": model, "temperature": temperature}
