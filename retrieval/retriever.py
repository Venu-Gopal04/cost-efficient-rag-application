"""
Retriever — ties the embedder and vector store together.
Given a user query, returns the top-k most relevant chunks.
"""

import sys
import os
import time

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import config
from retrieval.embedder import Embedder
from retrieval.vector_store import VectorStore


class Retriever:
    def __init__(self):
        self.embedder = Embedder(config.EMBEDDING_MODEL_NAME)
        self.store = VectorStore(config.CHROMA_PERSIST_DIR, config.CHROMA_COLLECTION_NAME)

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        source_filter: str = None,
    ) -> dict:
        """
        Returns a dict with the retrieved chunks AND retrieval latency,
        since per-query latency logging is an explicit requirement.
        """
        top_k = top_k or config.DEFAULT_TOP_K

        start = time.perf_counter()
        query_embedding = self.embedder.embed_query(query)
        chunks = self.store.query(query_embedding, top_k, source_filter)
        latency_ms = (time.perf_counter() - start) * 1000

        # Safety net: if even the closest chunk is too far away, treat
        # this as "no relevant context" rather than force a bad answer.
        has_relevant_context = (
            len(chunks) > 0 and chunks[0]["distance"] <= config.RELEVANCE_DISTANCE_THRESHOLD
        )

        return {
            "chunks": chunks,
            "has_relevant_context": has_relevant_context,
            "latency_ms": round(latency_ms, 2),
        }


# Quick manual test
if __name__ == "__main__":
    retriever = Retriever()
    result = retriever.retrieve("What is self-attention in a Transformer?")

    print(f"\nLatency: {result['latency_ms']}ms")
    print(f"Has relevant context: {result['has_relevant_context']}")
    print(f"\nTop chunks:")
    for i, chunk in enumerate(result["chunks"]):
        print(f"\n[{i+1}] source={chunk['source_filename']} distance={chunk['distance']:.4f}")
        print(f"    {chunk['text'][:150]}...")