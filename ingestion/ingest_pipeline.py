"""
Ingestion pipeline — orchestrates load -> chunk -> embed -> store.
This is the single entry point that runs the full ingestion process end to end.
"""

import sys
import os
import time

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import config
from ingestion.loader import load_corpus
from ingestion.chunker import chunk_documents
from retrieval.embedder import Embedder
from retrieval.vector_store import VectorStore


def run_ingestion():
    start_time = time.perf_counter()

    print("=" * 60)
    print("STEP 1: Loading documents")
    print("=" * 60)
    documents = load_corpus(config.CORPUS_DIR)
    print(f"Loaded {len(documents)} documents.\n")

    print("=" * 60)
    print("STEP 2: Chunking documents")
    print("=" * 60)
    chunks = chunk_documents(documents, config.DEFAULT_CHUNK_SIZE, config.DEFAULT_CHUNK_OVERLAP)
    print(f"Created {len(chunks)} chunks (size={config.DEFAULT_CHUNK_SIZE}, "
          f"overlap={config.DEFAULT_CHUNK_OVERLAP}).\n")

    print("=" * 60)
    print("STEP 3: Embedding chunks")
    print("=" * 60)
    embedder = Embedder(config.EMBEDDING_MODEL_NAME)
    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed_texts(texts)
    print(f"Embedded {len(embeddings)} chunks.\n")

    print("=" * 60)
    print("STEP 4: Storing in vector database (idempotent upsert)")
    print("=" * 60)
    store = VectorStore(config.CHROMA_PERSIST_DIR, config.CHROMA_COLLECTION_NAME)
    store.upsert_chunks(chunks, embeddings)
    print(f"Vector store now contains {store.count()} total vectors.\n")

    elapsed = time.perf_counter() - start_time
    print("=" * 60)
    print(f"INGESTION COMPLETE in {elapsed:.2f}s")
    print(f"  Documents: {len(documents)}")
    print(f"  Chunks:    {len(chunks)}")
    print(f"  Vectors stored: {store.count()}")
    print("=" * 60)


if __name__ == "__main__":
    run_ingestion()