"""
Central configuration for the RAG application.
Every tunable parameter lives here — nothing is hardcoded elsewhere.
This satisfies the assignment's 'config via env, no hardcoded secrets' requirement.
"""

import os
from dotenv import load_dotenv

# Load variables from .env into the environment
load_dotenv()

# ── API Keys (secrets — loaded from .env, never hardcoded) ──────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. Make sure you created a .env file "
        "with GROQ_API_KEY=your_key_here"
    )

# ── Embedding model ───────────────────────────────────────────────────
# all-MiniLM-L6-v2: 384 dimensions, fast, runs on CPU, no API cost.
# Chosen over larger models (e.g. all-mpnet-base-v2, 768-dim) because
# our corpus is small — the speed/storage savings matter more here
# than the marginal quality gain of a bigger model.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384

# ── LLM for answer generation ────────────────────────────────────────
GROQ_MODEL_NAME = "llama-3.1-8b-instant"   # fast + free-tier friendly
GROQ_TEMPERATURE = 0.0                      # deterministic, factual answers

# ── Chunking defaults ─────────────────────────────────────────────────
# 500 characters with 50-character overlap is a reasonable default for
# dense technical text (research papers) — big enough to preserve
# context, small enough for precise retrieval.
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50

# ── Retrieval defaults ────────────────────────────────────────────────
DEFAULT_TOP_K = 5

# ── Vector store ──────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = "./chroma_db"
CHROMA_COLLECTION_NAME = "gen_ai_corpus"

# ── Paths ──────────────────────────────────────────────────────────────
CORPUS_DIR = "./data/corpus"
EVAL_RESULTS_DIR = "./evaluation/results"

# ── Retrieval quality safety net ─────────────────────────────────────
# ChromaDB returns cosine DISTANCE (0 = identical, 2 = opposite).
# If the closest chunk is farther than this, we treat the query as
# having "no relevant context" rather than force an answer.
RELEVANCE_DISTANCE_THRESHOLD = 1.3

# ── LLM Judge (for evaluation) ────────────────────────────────────────
# Deliberately a DIFFERENT, larger model than the generator model above.
# Using the same model to judge its own generations is "self-enhancement
# bias" — a judge tends to rate outputs from its own model family higher.
JUDGE_MODEL_NAME = "llama-3.3-70b-versatile"