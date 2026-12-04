# AI-assisted development log

## Tools used

- GitHub Copilot in VS Code for requirements analysis, repository code tracing,
  implementation support, and focused review.
- Python `unittest` and `py_compile` for repeatable local validation.

## Representative prompts and workflows

- Read `ASSIGNMENT.md` and trace the existing PDF loader, vector indexer,
  question-answer pipeline, and Chainlit UI before choosing which components to
  adapt or reuse.
- Implement the assignment end to end on the existing baseline: OCR scanned PDF
  pages, preserve page references, return answer JSON with evidence, update the
  chatbot, and document setup and limitations.
- Validate the exact output shape and OCR-related transformations with focused
  tests before attempting model-dependent integration.

## AI-generated or AI-assisted components

- OCR fallback and page text cleanup in `src/ingestion/pdf_loader.py` and
  `src/ingestion/pdf_text.py`.
- Stable PDF chunk metadata and Chroma indexing in
  `src/ingestion/pdf_indexer.py`.
- Assignment-specific answer serialization and CLI in `src/assignment.py` and
  `src/assignment_output.py`.
- Evidence IDs in the RAG prompt and Chainlit source display.
- Setup, execution, limitations, and this development log.

## Validation performed

- `make setup` completed. The compatible environment uses PyMuPDF 1.28.2,
  bcrypt 4.3.0, Datasets 4.4.1, PyArrow 21.0.0, and NumPy 1.26.4; `pip check`
  reported no broken requirements.
- `make index` OCR-indexed all 123 PDF pages into 534 chunks in the dedicated
  Chroma collection. Every indexed chunk has a stable ID and page metadata.
- `make answers` generated the three required JSON records. The output was
  checked for the required keys, non-empty answers, evidence quotes, chunk IDs,
  and page numbers.
- `python -m unittest discover -s tests -v` passed all 13 tests covering answer
  serialization, question validation, OCR selection/error handling, stable
  chunk IDs, line-wrap normalization, and repeated header/page-number cleanup.
- Python compilation and `git diff --check` passed. A first `pytest` attempt
  could not run because pytest is not installed; the repository's unittest
  suite was used instead.
- Chainlit initialized with the 534-chunk collection and the local page
  returned HTTP 200 on port 8001. A browser chat request returned a RAG answer;
  port 8000 was already occupied. The temporary test server was stopped.
- At that point no hosting target was configured; the Railway deployment came later (see below).

## Corrections and decisions

- The baseline PDF loader extracted embedded text only and skipped image-only
  pages; it now renders text-poor pages for Tesseract OCR and logs pages where
  OCR still returns little text.
- The previous Makefile index command referred to a missing generic indexer;
  it now invokes the assignment PDF indexer.
- Chunk IDs and pages are now preserved from indexing through the answer JSON
  and chatbot evidence display. The collection is assignment-specific to avoid
  mixing other PDF corpora into retrieval.
- The project pins compatible PyArrow, bcrypt, PyMuPDF, and Datasets versions
  after setup exposed a NumPy/PyArrow incompatibility and source-build
  dependencies unavailable on the target machine.
- PyMuPDF's native OCR API was used with cached Tesseract language data rather
  than compiling a separate Tesseract installation. OCR output remains
  scan-dependent and should be checked against the source PDF.
- DeepSeek R1 7B continued to add unsupported details despite stricter
  grounding instructions. The submitted JSON answers were manually reviewed
  against their retrieved quotes; the third answer explicitly labels the
  combined-effect explanation as an inference because the cited passage does
  not directly compare the measures.
- Hosted deployment was added afterwards on Railway; see the deployment section below.
- Citation validation now buffers RAG answers until every sentence or bullet
  has an in-range source label. Validation retries once, and the UI reports a
  failure instead of displaying an unvalidated answer. Focused tests and live
  checks covered all three assignment questions and the Chainlit interface.
  The check verifies label presence and range, not whether the evidence
  actually supports each claim.

## Deployment and later changes (Railway)

- The app was deployed on Railway from the Dockerfile with a persistent volume
  for the Chroma index, OCR cache and model cache.
- First startup appeared stuck for over an hour. Per-page OCR progress logging,
  an on-volume OCR cache and 200 dpi OCR showed the OCR itself takes about 5
  minutes.
- Embedding with Ollama `mxbai-embed-large` on the CPU-only service took about
  6 minutes for 16 chunks. Embeddings were switched to in-process
  `bge-small-en-v1.5`, which embeds 16 chunks in about 20 seconds; the
  collection was renamed so the old 1024-dimension index is ignored.
- `deepseek-r1:7b` could not fit the 5 GB volume or answer quickly on CPU, so
  the deployed app uses OpenAI `gpt-4o-mini` (`LLM_PROVIDER=openai`).
- Chainlit refused to start without `CHAINLIT_AUTH_SECRET`; a random secret was
  generated and set as a service variable.
- Deployed URL: https://rag-assistant-production-1a8ae57d.up.railway.app
