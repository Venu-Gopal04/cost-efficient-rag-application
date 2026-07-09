# Cost & Latency Analysis: ChromaDB (Self-Hosted) vs Pinecone (Managed)

## Assumptions

- Embedding dimension: 384 (all-MiniLM-L6-v2), float32 → 1,536 bytes of raw
  vector data per vector, before index overhead.
- HNSW index overhead (used by both ChromaDB and Pinecone) typically adds
  ~1.3-1.5x on top of raw vector size. We use 1.4x here.
- Pinecone pricing (Standard plan, verified July 2026): **$50/month plan
  minimum**, **$4 per million write units**, **$16 per million read units**,
  **$0.33/GB/month storage**. Source: Pinecone's published Standard plan
  rates and independent 2026 benchmarks.
- Self-hosted ChromaDB assumed running on a single cloud VM sized to fit the
  index in RAM (a common, low-ops deployment pattern for ChromaDB).
  VM pricing based on typical DigitalOcean/Linode general-purpose droplets.
- Workload: read-heavy, low-write — documents ingested once, queried
  repeatedly (matches the assignment's framing of "large but lightly-queried
  index").
- Query volume assumed: ~5,000 queries/month (modest internal tool traffic).

## Storage Size by Scale

| Vectors | Raw vector data | With index overhead (~1.4x) |
|---|---|---|
| 100,000 | 150 MB | ~210 MB |
| 1,000,000 | 1.5 GB | ~2.1 GB |
| 10,000,000 | 15 GB | ~21 GB |

## Monthly Cost Comparison

| Scale | ChromaDB (self-hosted) | Pinecone (managed, Standard) |
|---|---|---|
| 100K vectors | ~$6/month (1GB RAM VM, e.g. DO $6 droplet) | $50/month (plan minimum — storage/ops are far below the minimum threshold) |
| 1M vectors | ~$12/month (2GB RAM VM) | ~$50-55/month (still near the plan minimum; storage ≈ $0.70, reads/writes are the main add-on cost at this scale) |
| 10M vectors | ~$24-40/month (4-8GB RAM VM) | ~$70/month (per independent 2026 benchmarks at this scale, factoring storage + moderate read/write volume) |

**Key driver of the gap:** Pinecone's Standard plan carries a flat **$50/month
minimum regardless of usage** — so at low-to-moderate scale, you're paying
for capacity you aren't using. ChromaDB's cost instead scales directly with
the VM size needed to hold the index in memory, which stays cheap until the
index grows into double-digit millions of vectors.

At 10M vectors, the gap narrows considerably (Pinecone's per-unit pricing
starts working in its favor once you're spreading its fixed costs over more
usage) — but self-hosted ChromaDB is still meaningfully cheaper for this
project's actual workload: a large, lightly-queried corpus, which is exactly
the scenario the assignment describes.

## Latency

From our evaluation harness (22-question golden set, `all-MiniLM-L6-v2`
embeddings, ChromaDB HNSW index, local/embedded — no network hop):

- **p50 retrieval latency: 14.92ms**
- **p95 retrieval latency: 66.15ms**

Managed vector databases typically add 20-100ms+ of network round-trip
latency on top of their own retrieval time, since the vector DB lives on a
different host from your application. Because ChromaDB runs embedded
(in-process) here, we avoid that network hop entirely — a meaningful latency
advantage for this deployment pattern, though it would disappear if ChromaDB
were instead run as a separate networked service rather than embedded.

## Trade-offs We Accept

- **No built-in high availability**: a single self-hosted ChromaDB instance
  is a single point of failure. Pinecone handles replication and failover
  automatically. For a low-traffic internal tool, this trade-off is
  reasonable; for a customer-facing production system with uptime SLAs, it
  would not be.
- **Manual scaling**: growing past what fits on one VM requires us to
  manually resize or shard, whereas Pinecone scales this transparently.
- **No managed backups/monitoring**: these would need to be set up
  separately (e.g. periodic snapshots of the `chroma_db` directory),
  whereas Pinecone includes this out of the box.

## When Would We Switch Back to Managed?

We'd switch to a managed store like Pinecone once **any** of the following
becomes true:
1. Query volume grows enough that read/write unit costs would exceed what a
   correspondingly-sized VM costs (crossover typically happens well past
   10M+ vectors or very high query throughput, per the scale comparison
   above).
2. The system needs guaranteed uptime/SLA that a single self-hosted instance
   can't provide without significant additional engineering (replication,
   failover, monitoring) — at which point the "self-hosted savings" get
   eaten by the engineering cost of building that reliability ourselves.
3. The team lacks bandwidth to own infrastructure operations at all, in
   which case Pinecone's operational simplicity outweighs the cost premium.