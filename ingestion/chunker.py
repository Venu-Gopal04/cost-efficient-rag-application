"""
Chunker — splits raw document text into smaller overlapping pieces.
Chunking strategy: fixed-size character chunks with overlap.
This is simple, predictable, and works reasonably well for dense technical text.
"""

def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Split text into overlapping chunks of `chunk_size` characters.

    Overlap exists so that ideas split across a chunk boundary aren't
    completely lost — the tail of one chunk reappears as the head of
    the next, giving the retriever a better chance of finding relevant
    context even when a concept spans two chunks.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    
    text = " ".join(text.split())

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():  # avoid empty/whitespace-only chunks
            chunks.append(chunk)
        # Move the window forward, stepping back by the overlap amount
        start += (chunk_size - chunk_overlap)

    return chunks


def chunk_documents(documents: list[dict], chunk_size: int, chunk_overlap: int) -> list[dict]:
    """
    Chunk a list of loaded documents (from loader.py) into a flat list of
    chunk records, each carrying metadata back to its source document.

    Each chunk dict has:
      - chunk_id: a unique, stable ID (used later to prevent duplicate
                  re-ingestion — this is our idempotency mechanism)
      - text: the chunk's text content
      - source_filename: which document this came from (for citations)
      - chunk_index: position of this chunk within its source document
    """
    all_chunks = []

    for doc in documents:
        text_chunks = chunk_text(doc["text"], chunk_size, chunk_overlap)

        for idx, chunk_str in enumerate(text_chunks):
            chunk_id = f"{doc['filename']}::chunk_{idx}"
            all_chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_str,
                "source_filename": doc["filename"],
                "chunk_index": idx,
            })

    return all_chunks



if __name__ == "__main__":
    import sys
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(project_root)
    import config
    from ingestion.loader import load_corpus

    docs = load_corpus(config.CORPUS_DIR)
    chunks = chunk_documents(docs, config.DEFAULT_CHUNK_SIZE, config.DEFAULT_CHUNK_OVERLAP)

    print(f"\nTotal chunks created: {len(chunks)}")
    print(f"\nExample chunk:")
    print(f"  chunk_id: {chunks[0]['chunk_id']}")
    print(f"  source: {chunks[0]['source_filename']}")
    print(f"  text: {chunks[0]['text'][:200]}...")

    
    print("\nChunks per document:")
    from collections import Counter
    counts = Counter(c["source_filename"] for c in chunks)
    for filename, count in counts.items():
        print(f"  {filename}: {count} chunks")