"""
Embedder — wraps sentence-transformers to convert text into vectors.
Runs entirely locally on CPU, no API calls, no cost, no rate limits.
"""

from sentence_transformers import SentenceTransformer


class Embedder:
    """
    Thin wrapper around a sentence-transformers model.
    Loading the model is slow (a few seconds) so we load it ONCE
    and reuse the same instance for every embedding call.
    """

    def __init__(self, model_name: str):
        print(f"Loading embedding model: {model_name} (this happens once)...")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.dimension}")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of texts at once.
        Batching is significantly faster than embedding one string at a time,
        because the model can process multiple inputs in parallel on CPU/GPU.
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string (used at retrieval time)."""
        embedding = self.model.encode(query, convert_to_numpy=True)
        return embedding.tolist()


# Quick manual test
if __name__ == "__main__":
    import sys
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(project_root)
    import config

    embedder = Embedder(config.EMBEDDING_MODEL_NAME)

    sample_texts = [
        "The Transformer architecture uses self-attention.",
        "RAG combines retrieval with generation.",
    ]
    vectors = embedder.embed_texts(sample_texts)

    print(f"\nEmbedded {len(vectors)} texts.")
    print(f"Vector dimension: {len(vectors[0])}")
    print(f"First 5 values of vector 1: {vectors[0][:5]}")
