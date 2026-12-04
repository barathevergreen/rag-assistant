"""Unified RAG pipeline assembled from config-driven components.

Combines the best components identified across Phases 2-9 into a single,
configurable pipeline: hybrid retrieval + cross-encoder reranking + generation.

Usage:
    from src.pipeline import RAGPipeline

    pipeline = RAGPipeline(config, vectorstore, chunks, embeddings, llm)
    result = pipeline.invoke("What is RAG?")
    print(result.answer)
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from src.assignment_output import serialize_answer
from src.citations import (
    INSUFFICIENT_EVIDENCE,
    INSUFFICIENT_EVIDENCE_MARKER,
    CitationValidationError,
    normalize_source_labels,
    validate_citations,
)

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models import BaseChatModel
    from langchain_core.vectorstores import VectorStore


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Output of a single pipeline invocation."""

    question: str
    answer: str
    contexts: list[str]
    source_docs: list[Document]
    elapsed_ms: float
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0

    @property
    def num_contexts(self) -> int:
        return len(self.contexts)

    def summary(self) -> dict:
        return {
            "question": self.question[:80],
            "answer_length": len(self.answer),
            "num_contexts": self.num_contexts,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "retrieval_ms": round(self.retrieval_ms, 1),
            "generation_ms": round(self.generation_ms, 1),
        }

    def to_assignment_json(self) -> dict:
        """Return the answer and quoted evidence in the assignment's JSON shape."""
        return serialize_answer(self.question, self.answer, self.source_docs)


# ---------------------------------------------------------------------------
# Reranked retriever wrapper
# ---------------------------------------------------------------------------

class RerankedRetriever(BaseRetriever):
    """Wraps a base retriever with cross-encoder reranking.

    Retrieves candidate_k documents from the base retriever, then reranks
    them using a cross-encoder model and returns the top_k.
    """

    base_retriever: object
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str, **kwargs) -> list[Document]:
        from src.retrieval.reranker import rerank_cross_encoder

        candidates = self.base_retriever.invoke(query)
        result = rerank_cross_encoder(
            query=query,
            candidates=candidates,
            model_name=self.reranker_model,
            top_k=self.top_k,
        )
        return result.docs


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------


# RAG_PROMPT = ChatPromptTemplate.from_messages([
#     (
#         "human",
#         """Answer the following question using ONLY the provided context.
# If the context does not contain enough information, say so.
# Be concise and accurate.

# Context:
# {context}

# Question: {question}

# Answer:""",
#     ),
# ])

# RAG_PROMPT with explicit source IDs in context
# RAG_PROMPT = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         """You answer questions about the book "Principles of Public Health".
# Use only the supplied excerpts. Do not use outside knowledge or invent examples,
# recommendations, causes, or effects. If the excerpts are insufficient to
# answer, output exactly: {insufficient_evidence}
# End EVERY sentence and list item with its supporting context label, such as
# [SOURCE 1]. Use only labels from the excerpts; never invent labels or facts.

# Be concise and avoid repeating points. Use bold topic labels when helpful.
# For a simple question, a short cited sentence is sufficient. When a number
# of points is requested, give that many distinct points if supported.
# Do not add an introduction or conclusion. When asked to explain how measures
# work together, answer when the excerpts support the relevant premises, even
# if they do not explicitly compare the measures. Clearly label any logical
# inference as an inference, cite the premises, and do not claim that the book
# states or measures an effect it does not. If the premises are missing, abstain.
# Never write phrases like "Cited in SOURCE 1".""",
#     ),
#     (
#         "human",
#         """Use these retrieved excerpts to answer the question.

# Context:
# {context}

# Question:
# {question}

# {citation_feedback}

# Use concise sentences. Each point must end with its own supporting source label.
# Every point needs its own citation, not one citation for the whole answer.
# Use only source numbers shown above. Do not add an introduction or conclusion.
# If the excerpts are insufficient, output exactly:
# {insufficient_evidence}

# Answer:""",
#     ),
# ])

# Handle questions with retrieved excerpts using a RAG prompt template:
RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You answer questions about the book "Principles of Public Health".
Use only the supplied excerpts. Do not use outside knowledge or invent examples,
recommendations, causes, or effects.

For questions combining multiple topics, look for relevant evidence across
all supplied excerpts; it need not appear in a single excerpt. State each
supported premise with its own source citation. If the premises reasonably
support a connection, explain it as an inference and cite the relevant sources.
Distinguish the inference from what the book explicitly states. Do not invent
mechanisms or claim a measured advantage.

If the excerpts support only part of an answer, provide the supported facts
and clearly indicate that the answer is partial. If they provide no relevant
information, output exactly: {insufficient_evidence}

End EVERY sentence and list item with its supporting context label, such as
[SOURCE 1]. Use only labels from the excerpts; never invent labels or facts.

Be concise and avoid repeating points. Use bold topic labels when helpful.
For a simple question, a short cited sentence is sufficient. When a number
of points is requested, give that many distinct points if supported.
Do not add an introduction or conclusion.
Never write phrases like "Cited in SOURCE 1".""",
    ),
    (
        "human",
        """Use these retrieved excerpts to answer the question.

Context:
{context}

Question:
{question}

{citation_feedback}

Use concise sentences. Each point must end with its own supporting source label.
Every point needs its own citation, not one citation for the whole answer.
Use only source numbers shown above. Do not add an introduction or conclusion.
If the excerpts provide no relevant information, output exactly:
{insufficient_evidence}

Answer:""",
    ),
])



# Source IDs not in received context
# def _format_docs(docs: list[Document]) -> str:
#     return "\n\n".join(
#         f"[{i + 1}] {d.page_content[:800]}" for i, d in enumerate(docs)
#     )

# Add explicit source IDs to retrieved context
def _format_docs(docs: list[Document]) -> str:
    """Prepare retrieved context with source IDs and PDF metadata."""

    formatted = []

    for i, doc in enumerate(docs, start=1):
        filename = doc.metadata.get("filename", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        chunk_id = doc.metadata.get("chunk_id", "Unknown")

        formatted.append(
            f"[SOURCE {i}]\n"
            f"File: {filename}\n"
            f"Page: {page}\n"
            f"Chunk ID: {chunk_id}\n"
            f"Content:\n{doc.page_content[:1000]}"
        )

    return "\n\n".join(formatted)



class RAGPipeline:
    """Configurable RAG pipeline assembled from components.

    Args:
        config: Pipeline configuration dict (from configs/default.yaml).
        vectorstore: Initialized ChromaDB vector store.
        chunks: Document chunks (needed for BM25 in hybrid retrieval).
        embeddings: LangChain embeddings model.
        llm: LangChain chat model.
    """

    def __init__(
        self,
        config: dict,
        vectorstore: VectorStore,
        chunks: list[Document],
        embeddings: Embeddings,
        llm: BaseChatModel,
    ) -> None:
        self.config = config
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.embeddings = embeddings
        self.llm = llm

        # Build retriever from config
        from src.retrieval.factory import create_retriever_from_config

        retrieval_cfg = config.get("retrieval", {})
        base_retriever = create_retriever_from_config(
            config=retrieval_cfg,
            vectorstore=vectorstore,
            chunks=chunks,
        )

        # Max documents to use (EnsembleRetriever may return more than this)
        self._final_k = retrieval_cfg.get("final_k", 5)

        # Optionally wrap with reranking
        reranking_cfg = config.get("reranking", {})
        if reranking_cfg.get("enabled", False):
            self._retriever = RerankedRetriever(
                base_retriever=base_retriever,
                reranker_model=reranking_cfg.get(
                    "model", "cross-encoder/ms-marco-MiniLM-L-6-v2"
                ),
                top_k=reranking_cfg.get("top_k", 5),
            )
        else:
            self._retriever = base_retriever

        # Generation-only chain (no retriever - we retrieve separately in invoke())
        self._gen_chain = RAG_PROMPT | llm | StrOutputParser()

    @classmethod
    def from_config_file(
        cls,
        config_path: str,
        vectorstore: VectorStore,
        chunks: list[Document],
        embeddings: Embeddings,
        llm: BaseChatModel,
    ) -> RAGPipeline:
        """Build pipeline from a YAML config file.

        Args:
            config_path: Path to the YAML configuration file.
            vectorstore: Initialized ChromaDB vector store.
            chunks: Document chunks (needed for BM25 in hybrid retrieval).
            embeddings: LangChain embeddings model.
            llm: LangChain chat model.

        Returns:
            Configured RAGPipeline instance.
        """
        from src.config import load_config

        config = load_config(config_path)
        return cls(config, vectorstore, chunks, embeddings, llm)

    @property
    def retriever(self) -> BaseRetriever:
        """Expose the retriever for external use (e.g. RAGAS evaluation)."""
        return self._retriever

    def invoke(self, question: str) -> PipelineResult:
        """Run the full RAG pipeline on a question.

        Args:
            question: User question string.

        Returns:
            PipelineResult with answer, contexts, and timing.
        """
        start = time.perf_counter()

        # Retrieve (cap at final_k - EnsembleRetriever may return more)
        t_ret = time.perf_counter()
        docs = self._retriever.invoke(question)[:self._final_k]
        retrieval_ms = (time.perf_counter() - t_ret) * 1000

        contexts = [d.page_content for d in docs]

        # Generate (using already-retrieved docs, no second retrieval)
        t_gen = time.perf_counter()
        answer = self._generate_validated(question, docs)
        generation_ms = (time.perf_counter() - t_gen) * 1000

        elapsed_ms = (time.perf_counter() - start) * 1000

        return PipelineResult(
            question=question,
            answer=answer,
            contexts=contexts,
            source_docs=docs,
            elapsed_ms=elapsed_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )

    async def astream(self, question: str) -> AsyncGenerator[dict, None]:
        """Retrieve and emit an answer only after validating its citations.

        Yields dicts with keys:
            type="retrieval" -> docs, retrieval_ms
            type="token"     -> token (str chunk)
            type="done"      -> answer, elapsed_ms, source_docs, contexts
        """
        start = time.perf_counter()

        # Retrieval (synchronous, run in thread to avoid blocking event loop)
        # Cap at final_k - EnsembleRetriever may return more
        t_ret = time.perf_counter()
        all_docs = await asyncio.to_thread(self._retriever.invoke, question)
        docs = all_docs[:self._final_k]
        retrieval_ms = (time.perf_counter() - t_ret) * 1000

        yield {
            "type": "retrieval",
            "docs": docs,
            "retrieval_ms": retrieval_ms,
        }

        contexts = [d.page_content for d in docs]
        answer = await self._agenerate_validated(question, docs)
        yield {"type": "token", "token": answer}

        elapsed_ms = (time.perf_counter() - start) * 1000
        yield {
            "type": "done",
            "answer": answer,
            "elapsed_ms": elapsed_ms,
            "source_docs": docs,
            "contexts": contexts,
        }

    def _generation_inputs(
        self, question: str, docs: list[Document], feedback: str
    ) -> dict[str, str]:
        return {
            "context": _format_docs(docs),
            "question": question,
            "insufficient_evidence": INSUFFICIENT_EVIDENCE_MARKER,
            "citation_feedback": feedback,
        }

    def _generate_validated(self, question: str, docs: list[Document]) -> str:
        if not docs:
            return INSUFFICIENT_EVIDENCE
        feedback = ""
        for _ in range(2):
            answer = normalize_source_labels(
                self._gen_chain.invoke(self._generation_inputs(question, docs, feedback))
            ).strip()
            if answer == INSUFFICIENT_EVIDENCE_MARKER:
                return INSUFFICIENT_EVIDENCE
            try:
                validate_citations(answer, len(docs))
                return answer.strip()
            except CitationValidationError as error:
                feedback = (
                    f"Your previous answer failed validation: {error}\n"
                    "Rewrite the following draft using one cited sentence per bullet; "
                    "omit claims not supported by the excerpts:\n"
                    f"{answer}"
                )
        raise CitationValidationError(
            "Could not generate an answer with valid citations after two attempts."
        )

    async def _agenerate_validated(self, question: str, docs: list[Document]) -> str:
        if not docs:
            return INSUFFICIENT_EVIDENCE
        feedback = ""
        for _ in range(2):
            answer = normalize_source_labels(
                await self._gen_chain.ainvoke(
                    self._generation_inputs(question, docs, feedback)
                )
            ).strip()
            if answer == INSUFFICIENT_EVIDENCE_MARKER:
                return INSUFFICIENT_EVIDENCE
            try:
                validate_citations(answer, len(docs))
                return answer.strip()
            except CitationValidationError as error:
                feedback = (
                    f"Your previous answer failed validation: {error}\n"
                    "Rewrite the following draft using one cited sentence per bullet; "
                    "omit claims not supported by the excerpts:\n"
                    f"{answer}"
                )
        raise CitationValidationError(
            "Could not generate an answer with valid citations after two attempts."
        )

    def component_summary(self) -> dict:
        """Return a summary of the pipeline components for display."""
        retrieval_cfg = self.config.get("retrieval", {})
        reranking_cfg = self.config.get("reranking", {})
        return {
            "llm": self.config.get("llm", {}).get("model", "unknown"),
            "embeddings": self.config.get("embeddings", {}).get("model", "unknown"),
            "retrieval_strategy": retrieval_cfg.get("strategy", "unknown"),
            "retrieval_k": retrieval_cfg.get("final_k", 5),
            "reranking_enabled": reranking_cfg.get("enabled", False),
            "reranking_model": reranking_cfg.get("model", "none"),
            "reranking_top_k": reranking_cfg.get("top_k", 5),
        }
