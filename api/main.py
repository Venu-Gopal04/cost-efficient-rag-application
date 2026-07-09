"""
FastAPI HTTP endpoint — the main entry point for querying the RAG system.
Logs per-query latency, chunk count, and token usage as required.
"""

import sys
import os
import time
import logging

project_root = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(project_root)
sys.path.append(project_root)

import config
from fastapi import FastAPI
from pydantic import BaseModel
from retrieval.retriever import Retriever
from generation.generator import Generator

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("rag_api")

app = FastAPI(title="Cost-Efficient RAG Service")

# Loaded once at startup, reused across requests (avoids reloading the
# embedding model on every single query, which would be very slow).
retriever = Retriever()
generator = Generator()


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None
    source_filter: str | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[dict]
    retrieved_chunks: list[dict]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int


@app.get("/health")
def health():
    return {"status": "ok", "vectors_stored": retriever.store.count()}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    start = time.perf_counter()

    retrieval_result = retriever.retrieve(
        request.question, top_k=request.top_k, source_filter=request.source_filter
    )
    gen_result = generator.generate(request.question, retrieval_result)

    total_latency_ms = (time.perf_counter() - start) * 1000

    logger.info(
        f"query='{request.question[:50]}...' "
        f"chunks={len(retrieval_result['chunks'])} "
        f"retrieval_ms={retrieval_result['latency_ms']} "
        f"generation_ms={gen_result['generation_latency_ms']} "
        f"total_ms={round(total_latency_ms, 2)} "
        f"tokens={gen_result['prompt_tokens']}+{gen_result['completion_tokens']}"
    )

    return QueryResponse(
        answer=gen_result["answer"],
        citations=gen_result["citations"],
        retrieved_chunks=[
            {"source": c["source_filename"], "distance": c["distance"], "text_preview": c["text"][:150]}
            for c in retrieval_result["chunks"]
        ],
        retrieval_latency_ms=retrieval_result["latency_ms"],
        generation_latency_ms=gen_result["generation_latency_ms"],
        total_latency_ms=round(total_latency_ms, 2),
        prompt_tokens=gen_result["prompt_tokens"],
        completion_tokens=gen_result["completion_tokens"],
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)