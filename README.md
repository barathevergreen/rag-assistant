# Principles of Public Health - RAG Assistant

An end-to-end retrieval-augmented generation (RAG) pipeline that answers
questions about the scanned e-book *Principles of Public Health*. It OCRs the
PDF, indexes it, retrieves and reranks evidence, and returns answers grounded in
cited chunks with PDF page numbers, through a Chainlit chat app and a CLI.

**Live app:** https://rag-assistant-production-1a8ae57d.up.railway.app

## Approach and system design

```mermaid
flowchart LR
    PDF[Scanned PDF, 123 pages] --> OCR[Tesseract OCR via PyMuPDF]
    OCR --> Clean[Clean headers, footers, line wraps]
    Clean --> Chunk[Chunk 1000 chars, 200 overlap]
    Chunk --> Embed[bge-small-en-v1.5]
    Embed --> Chroma[(ChromaDB)]
    Q[Question] --> Hybrid[Hybrid search: BM25 + dense]
    Chroma --> Hybrid
    Hybrid --> Rerank[Cross-encoder rerank, top 5]
    Rerank --> Prompt[Grounded prompt with SOURCE labels]
    Prompt --> LLM[gpt-4o-mini or deepseek-r1:7b]
    LLM --> Check[Citation check, one retry]
    Check --> Out[Answer + supporting chunks + pages]
```

| Stage | Choice |
|---|---|
| OCR | Tesseract through PyMuPDF, 200 dpi on the deployed app |
| Chunking | Recursive splitter, 1,000 characters, 200 overlap |
| Embeddings | `BAAI/bge-small-en-v1.5`, 384 dimensions, in-process |
| Vector store | ChromaDB, collection `public_health_assignment_bge_small`, 551 chunks |
| Retrieval | Hybrid, 10 BM25 plus 10 dense candidates, equal weights |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2`, top 5 |
| Chat model | OpenAI `gpt-4o-mini` (deployed), Ollama `deepseek-r1:7b` (local default) |
| UI | Chainlit |

## OCR method and preprocessing

The PDF has no text layer, so `src/ingestion/pdf_loader.py` renders each page
and runs Tesseract OCR. Page text is then normalised in
`src/ingestion/pdf_text.py`: line-wrap noise is joined without flattening
paragraphs, and headers, footers and page numbers that repeat across pages are
removed. Each page keeps its PDF page number. OCR results are cached per page
(`OCR_CACHE_DIR`) so an interrupted run resumes instead of starting over.

## Chunking and embedding strategy

Pages are split into 1,000-character chunks with 200 characters of overlap.
Every chunk gets a stable ID that encodes the document hash, page and offset,
for example `cd0998c5ab64681a_p0008_c002904_0019`, and keeps its page number.
Chunks are embedded in batches of 16 with `bge-small-en-v1.5` and stored in
ChromaDB. Re-indexing adds only new chunks and removes stale ones.

## Retrieval and prompt construction

1. Hybrid search merges BM25 keyword hits and dense vector hits.
2. A cross-encoder rescores the candidates and keeps the top 5.
3. The prompt lists the 5 chunks as `[SOURCE 1]` to `[SOURCE 5]` with their IDs
   and tells the model to answer only from them and to abstain when the
   excerpts do not contain the answer.
4. The answer is buffered and checked: every sentence or bullet must carry an
   in-range source label. A failed check retries once, then reports a failure
   instead of showing an unvalidated answer.

## Output format

`python -m src.assignment --all` answers the three required questions and
writes `results/assignment_answers.json`:

```json
{
  "question": "...",
  "answer": "...",
  "supporting_chunks": [
    {"chunk_id": "cd0998c5ab64681a_p0008_c002904_0019", "quote": "...", "page": 8}
  ]
}
```

## Run it locally

Use Python 3.11 and install Tesseract with English language data.

```bash
make setup
make index      # OCR and index the PDF into ./vectorstore
make app        # http://localhost:8000
make answers    # write the three required answers as JSON
```

The chat model is Ollama by default (`ollama pull deepseek-r1:7b`). To use
OpenAI, put this in an ignored `.env` file:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o-mini
```

OpenAI mode sends questions and retrieved excerpts to OpenAI. Embeddings,
retrieval and reranking stay local. Run the tests with
`.venv/bin/python -m unittest discover -s tests -q`.

## Deployment (Railway)

The app deploys from the `Dockerfile`; `railway-start.sh` runs on start:
1. If the Chroma collection is empty, OCR and index the PDF (about 5 minutes).
2. Launch Chainlit on `$PORT`.

A persistent volume mounted at `/app/vectorstore` holds the Chroma index, the
OCR cache and the Hugging Face model cache, so restarts skip indexing. Required
variables:

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `openai` for the deployed app |
| `OPENAI_API_KEY` | OpenAI key |
| `CHAINLIT_AUTH_SECRET` | Random signing secret; Chainlit refuses to start without it |

## AI-assisted development

GitHub Copilot and Railway's agent were used for requirements analysis, code
tracing, implementation and deployment debugging. `skills.md` is the
development log: tools used, representative prompts, AI-generated components,
validation performed, and the corrections made to AI output.

## Assumptions, limitations and known failure cases

- OCR quality depends on the scan. Pages with pictures can produce noise, and
  Tesseract prints "Line cannot be recognized" warnings for them.
- Citation checks verify that a source label exists and is in range, not that the
  source supports the claim.
- The book is historical; health advice in it may be outdated.
- `deepseek-r1:7b` added unsupported details in testing even with strict
  grounding instructions; answers were reviewed against their quotes.
- The deployed app is CPU-only. Embedding with Ollama's `mxbai-embed-large` was
  too slow there, which is why embeddings run in-process with `bge-small`.
- Questions about topics outside the book should be answered with an abstention.

## Answer quality, uncertainty and traceability

- **Quality:** the optional **Evaluate Answer** button runs RAGAS faithfulness
  and relevance and model-based citation checks. These are indicators, not
  proof of correctness.
- **Uncertainty:** the prompt requires abstaining when evidence is missing and
  labelling any inference as an inference rather than a statement from the book.
- **Traceability (design, not implemented):** log each answer with its question,
  retrieved chunk IDs, prompt, model name and version, and latency, and link
  every answer to its chunks by ID. Track retrieval hit rate, citation-check
  failure rate and latency as metrics.

## License

MIT. The repository includes MIT-licensed work by Martin Astyan; see `LICENSE`.
