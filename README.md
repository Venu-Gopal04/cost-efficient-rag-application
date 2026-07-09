# Cost-Efficient RAG Application

A working RAG service over a small corpus of Gen AI research papers,
built on **ChromaDB** as a self-hosted alternative to a managed vector
database, with a full evaluation harness proving retrieval quality,
answer quality, and cost competitiveness.

## Why ChromaDB

ChromaDB was chosen over Qdrant, LanceDB, FAISS, pgvector, and sqlite-vec
because:
- It's purpose-built for RAG workflows specifically, minimizing boilerplate.
- It has native metadata filtering support (a hard requirement here),
  unlike FAISS which would require hand-rolled filtering logic.
- It runs embedded (no separate server process needed) for this project's
  scale, while still being horizontally scalable if the corpus grew.
- It's currently one of the most widely adopted lightweight vector stores
  in the RAG ecosystem, reflecting current tooling norms.

## Architecture

Documents (PDF/HTML/MD)
│
▼
[Loader]  ── extracts raw text per format
│
▼
[Chunker] ── splits into 500-char chunks, 50-char overlap
│
▼
[Embedder] ── all-MiniLM-L6-v2 (local, 384-dim, free)
│
▼
[ChromaDB] ── persistent vector store, idempotent upsert
│
▼
[Retriever] ── top-k similarity search + metadata filter
│
▼
[Generator] ── Groq (llama-3.1-8b-instant), grounded + cited answer
│
▼
[FastAPI]  ── HTTP endpoint, logs latency/tokens/chunk count

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Create a `.env` file:

GROQ_API_KEY=your_key_here


## Running

**1. Ingest the corpus** (idempotent — safe to re-run):
```bash
python ingestion/ingest_pipeline.py
```

**2. Run the evaluation harness:**
```bash
python evaluation/run_eval.py
```
Results are written to `evaluation/results/eval_results.json`.

**3. Start the API:**
```bash
python api/main.py
```
Then query it:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is self-attention?\"}"
```

## Design Decisions

- **Chunking**: fixed-size (500 chars, 50 overlap). Chosen for simplicity
  and predictability over semantic chunking, given the corpus size and
  project timeline; overlap preserves context across chunk boundaries.
- **Idempotency**: chunk IDs are deterministic (`filename::chunk_N`), and
  ingestion uses ChromaDB's `upsert` (not `add`), so re-running ingestion
  on an unchanged corpus never creates duplicate vectors — verified by
  running ingestion twice and confirming the vector count stayed at 549.
- **Grounding & hallucination handling**: the generation prompt instructs
  the model to answer only from retrieved context and explicitly state
  when it lacks sufficient information, with a secondary distance-threshold
  safety net at the retrieval layer.
- **Metadata filtering**: chunks are tagged with `source_filename`,
  filterable via the `source_filter` parameter on both the retriever and
  the API.

## Evaluation Methodology

- **Golden set**: 22 hand-written questions (`evaluation/golden_set.json`),
  19 answerable (mapped to a specific source document) and 3 deliberately
  unanswerable (off-topic), to test refusal behavior.
- **Retrieval relevance** is defined at the source-document level (a
  retrieved chunk is "relevant" if it comes from the question's labeled
  source document), since hand-labeling individual chunk IDs as gold-relevant
  wasn't feasible at this scope. This is a stated simplification.
- **Answer evaluation** uses LLM-as-judge (pointwise, reference-free),
  scoring faithfulness and relevance 0-5, using `llama-3.3-70b-versatile`
  as the judge — deliberately a different, larger model than the
  `llama-3.1-8b-instant` generator, to reduce self-enhancement bias.

## Results Summary

| Metric | Score |
|---|---|
| Hit Rate @ k | 1.00 |
| Recall @ k | 1.00 |
| MRR | 0.96 |
| nDCG @ k | 0.94 |
| Context Precision | 0.79 |
| Avg. Faithfulness (0-5) | 4.79 |
| Avg. Relevance (0-5) | 4.95 |
| Correct Decline Rate (unanswerable) | 1.00 |
| p50 Retrieval Latency | 14.92ms |
| p95 Retrieval Latency | 66.15ms |

Full per-question results: `evaluation/results/eval_results.json`.

## Discussion

**Was retrieval or generation the weaker link?** Retrieval was consistently
strong (hit rate 1.0, MRR 0.96) — the embedding model reliably found the
correct source document. Context precision (0.79) shows some retrieved
chunks came from the correct document but weren't the most relevant part
of it, which is expected with fixed-size chunking on long documents
(chunks near, but not exactly at, the answer still count as "same source").
Generation quality (faithfulness 4.79/5) tracked retrieval quality closely
— when the right context was retrieved, the LLM reliably grounded its
answer in it. The weaker link, if any, is context precision — a semantic or
smaller-chunk-size strategy could likely tighten this further.

**When would we switch back to a managed vector DB?** See `cost_analysis.md`
for the full breakdown — in short, once query volume or reliability
requirements exceed what a single self-hosted instance can reasonably
support without significant additional engineering investment.

## Known Limitations

- Relevance ground truth is source-level, not chunk-level (stated above).
- LLM-judge scoring, even with a different model, still carries some
  inherent judge bias (verbosity, scale clustering) not formally measured
  here — that bias analysis is the focus of Problem 2.
- Single vector store benchmarked (ChromaDB); a second store (e.g. LanceDB)
  was not benchmarked due to time constraints, though the architecture's
  clean separation of concerns (`vector_store.py`) would make swapping one
  in straightforward.