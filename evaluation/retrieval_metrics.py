"""
Retrieval evaluation metrics: Recall@k / Hit Rate, MRR, nDCG@k, context precision.

Relevance is defined at the SOURCE-DOCUMENT level: a retrieved chunk is
"relevant" if it comes from the same source file as the golden question's
labeled relevant_source. This is a deliberate simplification — the golden
set doesn't hand-label individual chunk IDs as relevant, only source
documents — stated explicitly here and in the README as an assumption.
"""

import math


def hit_rate_at_k(retrieved_sources: list[str], relevant_source: str) -> int:
    """1 if the relevant source appears anywhere in top-k, else 0."""
    return 1 if relevant_source in retrieved_sources else 0


def recall_at_k(retrieved_sources: list[str], relevant_source: str) -> float:
    """
    With a single relevant source per question, recall@k is equivalent
    to hit rate@k (either we found the one relevant doc, or we didn't).
    """
    return float(hit_rate_at_k(retrieved_sources, relevant_source))


def reciprocal_rank(retrieved_sources: list[str], relevant_source: str) -> float:
    """1 / rank of the first relevant chunk; 0 if not found at all."""
    for rank, source in enumerate(retrieved_sources, start=1):
        if source == relevant_source:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_sources: list[str], relevant_source: str) -> float:
    """
    Binary relevance nDCG@k. IDCG is computed using the ACTUAL number of
    relevant chunks found in the retrieved set (not always 1) — since
    with source-level relevance, multiple chunks from the same relevant
    document can legitimately all be "relevant." This keeps nDCG
    correctly bounded to [0, 1].
    """
    dcg = 0.0
    relevant_count = 0
    for i, source in enumerate(retrieved_sources):
        rel = 1 if source == relevant_source else 0
        rank = i + 1
        dcg += rel / math.log2(rank + 1)
        relevant_count += rel

    if relevant_count == 0:
        return 0.0

    idcg = sum(1 / math.log2(i + 2) for i in range(relevant_count))
    return dcg / idcg if idcg > 0 else 0.0


def context_precision(retrieved_sources: list[str], relevant_source: str) -> float:
    """Fraction of the top-k retrieved chunks that come from the relevant source."""
    if not retrieved_sources:
        return 0.0
    relevant_count = sum(1 for s in retrieved_sources if s == relevant_source)
    return relevant_count / len(retrieved_sources)


def evaluate_retrieval(golden_set: list[dict], retriever) -> dict:
    """
    Runs retrieval for every ANSWERABLE question in the golden set and
    computes aggregate metrics. Unanswerable questions are excluded here
    since there's no relevant source to measure retrieval against them.
    """
    per_question_results = []

    for item in golden_set:
        if not item["answerable"]:
            continue

        result = retriever.retrieve(item["question"])
        retrieved_sources = [c["source_filename"] for c in result["chunks"]]

        per_question_results.append({
            "id": item["id"],
            "question": item["question"],
            "relevant_source": item["relevant_source"],
            "retrieved_sources": retrieved_sources,
            "hit_rate": hit_rate_at_k(retrieved_sources, item["relevant_source"]),
            "recall": recall_at_k(retrieved_sources, item["relevant_source"]),
            "reciprocal_rank": reciprocal_rank(retrieved_sources, item["relevant_source"]),
            "ndcg": ndcg_at_k(retrieved_sources, item["relevant_source"]),
            "context_precision": context_precision(retrieved_sources, item["relevant_source"]),
            "retrieval_latency_ms": result["latency_ms"],
        })

    n = len(per_question_results)
    aggregate = {
        "num_questions_evaluated": n,
        "hit_rate_at_k": sum(r["hit_rate"] for r in per_question_results) / n,
        "recall_at_k": sum(r["recall"] for r in per_question_results) / n,
        "mrr": sum(r["reciprocal_rank"] for r in per_question_results) / n,
        "ndcg_at_k": sum(r["ndcg"] for r in per_question_results) / n,
        "context_precision": sum(r["context_precision"] for r in per_question_results) / n,
        "p50_latency_ms": sorted(r["retrieval_latency_ms"] for r in per_question_results)[n // 2],
        "p95_latency_ms": sorted(r["retrieval_latency_ms"] for r in per_question_results)[int(n * 0.95)] if n > 1 else per_question_results[0]["retrieval_latency_ms"],
    }

    return {"per_question": per_question_results, "aggregate": aggregate}