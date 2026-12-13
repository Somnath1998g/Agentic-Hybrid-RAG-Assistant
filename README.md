# Agentic Hybrid RAG Assistant

A LangGraph workflow for answering questions about structured procedure event logs, using metadata filtering, hybrid retrieval, grounded answer generation and Python duration analytics.

## Workflow

```mermaid
flowchart TD
    R[Router] -->|Supported| H[Hybrid Retrieval]
    R -->|Unsupported| U[Out-of-scope response]
    H --> A[Python Analytics]
    A --> G[Answer]
    G --> V[Validator]
    V -->|Retry allowed| W[Adjust query or filters]
    W --> H
    V -->|Finish| F[Answer or fallback]
```

- Router extracts query type, operation, metadata filters, case limit and ordering.
- Retrieval combines all-mpnet-base-v2 embeddings with FAISS semantic search and BM25 keyword search using reciprocal rank fusion (RRF).
- Analytics deduplicates retrieved cases and calculates duration sums, averages, minimums, maximums and counts in Python.
- Answer generation uses deterministic templates for supported aggregations; other questions use the configured Groq model.
- Validation accepts supported analytics directly and uses an LLM for other answers. One retry may rewrite the query, relax filters or increase retrieval candidates.
- The finish node returns an answer only when validation marks it grounded, sufficient and free of detected hallucination; otherwise it returns a fallback.

## Project files

| Path | Purpose |
| --- | --- |
| `src/config.py` | Paths, retrieval settings and environment configuration |
| `src/llm.py` | Shared Groq LLM client |
| `src/prompts.py` | Router, answer, validator and rewriter prompts |
| `src/retrieval.py` | FAISS, BM25, metadata filtering and RRF |
| `src/agents/graph.py` | Graph construction and the question-answering entry point |
| `src/agents/state.py` | Shared workflow state |
| `src/agents/` | Router, retrieval, analytics, answer, validator and rewriter nodes |
| `src/tools/analytics.py` | Duration parsing, case selection and calculation helpers |
| `notebooks/` | Historical preprocessing, retrieval and evaluation experiments; publish reviewed copies only |

## Local setup

Use Python 3.10 or newer; the source uses Python 3.10 union syntax. These instructions target Linux/macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` and, if needed, `GROQ_MODEL` in your local `.env`. Set the model name to a model available to your account. Tracing is disabled in the example environment.

The dependency list comes from source imports and has not been tested as a fresh installation. Preserve a dependency lock from your working environment after validating it.

## Required local artifacts

The source data and its derived retrieval artifacts are private and excluded from Git. The repository does not run as a complete public demo without these files or replacement synthetic artifacts:

| Artifact | Used for |
| --- | --- |
| Processed chunk metadata CSV (under `data/`) | Configuration validation |
| FAISS index (under `vector_store/`) | Required semantic search index |
| Retrieval metadata CSV (under `vector_store/`) | Required retrieval metadata, including chunk text |
| Embeddings `.npy` file (under `vector_store/`) | Filtered semantic search; optional fallback exists without it |

Exact file names are set in `src/config.py`. The historical notebooks contain preprocessing and index-building workflows; adapt their local input paths to authorized data. Keep embeddings and metadata rows aligned, and use the same embedding model and normalization when rebuilding the index.

## Run from the repository root

```bash
python -m src.config
python -m src.agents.graph
```

The second command runs the sample question currently configured in `graph.py` and prints debug results. For programmatic use, import the entry-point function from `src/agents/graph.py`, pass it a question string and read `result["final_answer"]`.

## Current implementation limits

- Retrieval passes the top 5 chunks to analytics. Dataset-wide aggregates may be incomplete because this is not an exhaustive query over all matching cases.
- Case durations are computed before case selection sorts by start time, so timestamps are dropped and first/latest N case selection needs correction. Sorting by stop time is extracted by the router but not implemented by the selection helper.
- Analytics currently handles case-duration operations. Other aggregates and comparisons do not have equivalent deterministic analytics implementations.
- The analytics validator accepts available calculated fields; it does not independently verify full dataset coverage or chronological case selection.
- Existing evaluation notebooks/results predate this graph update. Current benchmark scores have not been established.

## Publication notes

Keep `.env`, case records, source logs, retrieval metadata, embeddings, evaluation records and query logs private. Notebook outputs and hardcoded cells can contain the same information and must be reviewed before publishing. No license is assumed for this code or the underlying data; add a license only when you have the necessary rights.
