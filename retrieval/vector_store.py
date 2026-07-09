"""
Vector store — wraps ChromaDB.
Handles idempotent upserts (re-running ingestion never creates duplicates)
and top-k similarity search with optional metadata filtering.
"""

import chromadb


class VectorStore:
    def __init__(self, persist_dir: str, collection_name: str):
        # PersistentClient writes the index to disk, so data survives
        # between runs — we don't re-embed everything every time we query.
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # explicit distance metric
        )

    def upsert_chunks(self, chunks: list[dict], embeddings: list[list[float]]):
        """
        Insert or update chunks by their chunk_id.

        This is our idempotency mechanism: `upsert` (unlike `add`) will
        OVERWRITE an existing record if the ID already exists, instead of
        creating a duplicate. Since chunk_id is deterministic (filename +
        position), re-running ingestion on the same corpus is always safe.
        """
        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "source_filename": c["source_filename"],
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def count(self) -> int:
        return self.collection.count()

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        source_filter: str | None = None,
    ) -> dict:
        """
        Top-k similarity search. If source_filter is given, restricts
        results to chunks from that specific source document only —
        this is the metadata filter required by the assignment.
        """
        where_clause = {"source_filename": source_filter} if source_filter else None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause,
        )

        # Flatten Chroma's nested list-of-lists response into a clean list
        chunks = []
        for i in range(len(results["ids"][0])):
            chunks.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "source_filename": results["metadatas"][0][i]["source_filename"],
                "chunk_index": results["metadatas"][0][i]["chunk_index"],
                "distance": results["distances"][0][i],
            })
        return chunks