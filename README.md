# Grounded / RAG Lab

A compact, local-first retrieval evaluation workbench for engineering teams building grounded AI applications. Ask a question, inspect ranked evidence and source IDs, then compare retrieval strategies on labeled cases. No API key is required for the default extractive mode.

## What it demonstrates

- Document chunking, per-document result diversity, BM25 ranking and a term-overlap baseline.
- Source-linked extractive answers with explicit abstention when there is no matching evidence.
- An optional OpenAI-compatible chat-completion adapter; its JSON response and evidence IDs are validated before display.
- A benchmark comparing recall@k, mean reciprocal rank, citation-ID match and abstention accuracy on editable test cases.
- A responsive JavaScript dashboard, FastAPI endpoints, typed request validation and automated tests.

## Run locally

Requires Python 3.12. From the repository root:

~~~sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
~~~

Open http://127.0.0.1:8000 for the dashboard or http://127.0.0.1:8000/docs for OpenAPI.

### Try it

1. Ask "Where are service credentials stored?" in Explore.
2. Inspect the ranked chunks and citation ID.
3. Open Benchmark and compare BM25 with term overlap on the same seven fictional cases.
4. Open Corpus to substitute your own JSON documents and test cases.

### Optional LLM configuration

Set the following server environment variables before starting Uvicorn:

- LLM_BASE_URL — the base URL of your provider's OpenAI-compatible API, including its version path
- LLM_MODEL — an available chat model
- LLM_API_KEY — optional, if the provider requires authentication

Select Configured LLM in the UI. The model receives the retrieved text, so never use confidential source data without appropriate authorization. The offline mode is deterministic and requires no network access.

## Architecture

~~~mermaid
flowchart LR
    UI[Browser workbench] --> API[FastAPI]
    API --> C[Chunk documents]
    C --> R[BM25 / term overlap]
    R --> E[Extractive response]
    R --> L[Optional LLM]
    L --> V[Validate citation IDs]
    R --> M[Evaluate labeled cases]
    E --> UI
    V --> UI
    M --> UI
~~~

## API

| Method | Route | Purpose |
|---|---|---|
| GET | /api/demo | Fictional demo corpus and cases |
| POST | /api/search | Retrieve and answer with evidence |
| POST | /api/evaluate | Compare retrieval strategies |
| GET | /api/health | Service readiness |

Example: POST /api/search with JSON {"question":"How long are audit events retained?","k":3,"strategy":"bm25"}.

## Validation

~~~sh
pip install -r requirements-dev.txt
python -m pytest -q
node --check static/app.js
~~~

Ten tests cover retrieval, citation IDs, abstention, chunking, evaluation, invalid documents, invalid labels, absent model configuration, mocked model citation validation, and static asset serving. GitHub Actions runs tests on pushes and pull requests.

Docker option: build with docker build -t grounded-rag-lab . and run with docker run --rm -p 8000:8000 grounded-rag-lab.

## Sample benchmark result

| Strategy | Recall@3 | MRR | Abstention accuracy | Citation-ID match |
|---|---:|---:|---:|---:|
| BM25 | 1.000 | 0.917 | 1.000 | 0.857 |
| Term overlap | 1.000 | 1.000 | 1.000 | 1.000 |

Observed locally on the seven included synthetic cases (six answerable, one unanswerable). This small result is not a claim of generalization or production accuracy.

## Design tradeoffs and next steps

This is a portfolio-grade prototype, not a production search service. Retrieval is lexical, not embedding-based; the corpus is small and synthetic. Citation validation confirms the source ID exists, not sentence-level entailment. Extractive mode will return a best matching sentence even with weak evidence. Optional model integration is not evaluated by the offline benchmark. Next: semantic embeddings and hybrid reranking, relevance thresholds, adversarial evaluation, multi-tenant authentication and storage.


