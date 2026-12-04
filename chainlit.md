# Principles of Public Health - RAG Assistant

Ask questions about the book **Principles of Public Health**. Answers are
grounded in retrieved excerpts from the provided "Principles of Public Health.pdf"
document and include supporting chunk IDs and PDF page numbers.

## How it works

1. **OCR** - the PDF is image-only, so every page is OCR'd with Tesseract (via PyMuPDF), cleaned of headers, footers and line-wrap noise, and split into overlapping chunks that keep their PDF page number.
2. **Retrieve** - your question is matched against the chunks with hybrid search (BM25 keyword search plus dense vector search).
3. **Rerank** - a cross-encoder rescores the candidates and keeps the best 5.
4. **Answer** - the chat model answers using only those excerpts. Every sentence must carry a `[SOURCE n]` label, or the answer is rejected and retried once.

## Models

| Role | Model |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions, runs in-process) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Chat (deployed) | OpenAI `gpt-4o-mini` |
| Chat (local default) | Ollama `deepseek-r1:7b` |

## Vector store

ChromaDB, persisted on disk. The collection `public_health_assignment_bge_small`
holds 551 chunks from 123 OCR'd pages (1,000-character chunks, 200 overlap).
Each chunk has a stable ID and its PDF page number.

## Strategy

- **Retrieval:** hybrid, 10 dense plus 10 BM25 candidates, equal weights
- **Reranking:** cross-encoder, top 5 kept
- **Grounding:** the prompt allows only retrieved evidence; answers with missing or out-of-range source labels are retried once, then rejected
- **Evaluation:** optional **Evaluate Answer** runs RAGAS faithfulness and relevance plus model-based citation checks

## Deployment infrastructure

Deployed on **Railway** from the repository's `Dockerfile`. A persistent
volume at `/app/vectorstore` keeps the Chroma index, the OCR cache and the
Hugging Face model cache. On first start `railway-start.sh` OCRs and indexes
the PDF, then launches Chainlit; later restarts reuse the saved index.

## Solution design

```
PDF (image) -> OCR -> clean -> chunk -> embed -> Chroma
Question -> hybrid search -> rerank -> prompt -> LLM -> validated answer + sources
```

## Settings

Use the settings panel (gear icon) to change:

- **RAG Mode** - Simple (dense), Hybrid (BM25 + dense), Hybrid + Rerank, or Direct LLM
- **Number of results** - How many documents to retrieve (1-15)
- **Show sources** - Display retrieved source documents alongside answers
- **Conversation memory** - Enable follow-up questions that reference previous answers
- **Comparison mode** - Show RAG and Direct LLM answers side by side for the same question

## Example questions

- "What are the main ways to fight disease germs according to the book?"
- "How does the book describe the importance of pure air?"
- "Why are preventing germs from entering the body and keeping the environment clean more effective together?"

## Known limits

OCR quality depends on the scan. Citation checks verify that a source label is
present and in range, not that the source supports the claim. The book is
historical, so health advice in it may be outdated.
