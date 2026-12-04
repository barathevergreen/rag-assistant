"""Question-answer entry point for the Principles of Public Health assignment.

Run one question:
    python -m src.assignment --question "How does pure air affect health?"

Run the three required questions:
    python -m src.assignment --all --output results/assignment_answers.json
"""

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from src.assignment_output import serialize_answer
from src.ingestion.pdf_indexer import COLLECTION_NAME, VECTOR_DIR, MODELS_CONFIG

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

ASSIGNMENT_QUESTIONS = [
    "What are the main ways to fight disease germs according to the book?",
    "How does the book describe the importance of pure air and its effect on health?",
    (
        "Based on the principles described in the book, explain why preventing "
        "germs from entering the body and maintaining a clean environment "
        "together are more effective than either measure alone in reducing disease."
    ),
]


def _build_pipeline() -> Any:
    """Load the assignment collection and construct the configured RAG pipeline."""
    import chromadb
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

    from src.chat_model import create_chat_model
    from src.config import load_config
    from src.embeddings.models import create_from_registry
    from src.pipeline import RAGPipeline

    client = chromadb.PersistentClient(path=str(VECTOR_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    if collection.count() == 0:
        raise RuntimeError(
            "The assignment PDF index is empty. Run `make index` first."
        )

    stored = collection.get(include=["documents", "metadatas"])
    chunks = [
        Document(page_content=text, metadata=metadata or {})
        for text, metadata in zip(stored["documents"], stored["metadatas"])
    ]
    if any(not chunk.metadata.get("chunk_id") for chunk in chunks):
        raise RuntimeError(
            "The PDF index does not contain chunk IDs. Rebuild it with `make index`."
        )

    embeddings, _ = create_from_registry(
        "bge_small",
        config_path=str(MODELS_CONFIG),
    )
    config = load_config(str(CONFIG_PATH))
    llm, resolved_llm = create_chat_model(config.get("llm", {}))
    config["llm"] = resolved_llm
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DIR),
    )
    return RAGPipeline(
        config,
        vectorstore=vectorstore,
        chunks=chunks,
        embeddings=embeddings,
        llm=llm,
    )


def answer_question(question: str, pipeline: Optional[Any] = None) -> dict[str, Any]:
    """Answer one question and return the assignment's JSON-compatible object."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if pipeline is None:
        pipeline = _build_pipeline()
    result = pipeline.invoke(question.strip())
    return serialize_answer(
        result.question,
        result.answer,
        result.source_docs,
    )


def main():
    """Parse CLI arguments and write one or all assignment answers as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--question", help="Question to answer")
    group.add_argument(
        "--all",
        action="store_true",
        help="Answer the three required assignment questions",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path (prints JSON to stdout by default)",
    )
    args = parser.parse_args()

    pipeline = _build_pipeline()
    questions = ASSIGNMENT_QUESTIONS if args.all else [args.question]
    answers = [answer_question(question, pipeline=pipeline) for question in questions]
    payload = answers if args.all else answers[0]
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote {len(answers)} answer(s) to {args.output}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
