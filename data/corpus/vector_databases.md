# Vector Databases

A vector database is a system designed to store, index, and query high-dimensional 
vector embeddings efficiently. Unlike traditional databases optimized for exact matches, 
vector databases are built around approximate nearest neighbor (ANN) search.

## Approximate Nearest Neighbor Search

Exact nearest neighbor search, comparing a query vector against every stored vector, 
becomes computationally expensive at scale. ANN algorithms trade a small amount of 
accuracy for large speed gains. Common ANN algorithms include HNSW (Hierarchical 
Navigable Small World graphs), IVF (Inverted File Index), and LSH (Locality-Sensitive 
Hashing). HNSW is currently the most widely adopted due to its strong balance of speed 
and recall.

## Managed vs Self-Hosted Vector Stores

Managed vector database services, such as Pinecone, handle infrastructure, scaling, and 
availability automatically but typically bill based on the number of vectors stored and 
the compute tier selected, with costs accruing whether or not the index is actively 
queried. Self-hosted options, including ChromaDB, Qdrant, FAISS, and pgvector, require 
the user to manage infrastructure but can be significantly cheaper for workloads that are 
large in stored volume but low in query frequency, since compute is only consumed when 
running.

## Metadata Filtering

Most vector databases support attaching metadata to each stored vector, such as a source 
document name, creation date, or category tag. Metadata filtering allows a query to 
restrict the search space before or during the similarity search, which is essential for 
use cases like multi-tenant applications or time-bound document sets.

## Cost Considerations at Scale

At small scale, the cost difference between managed and self-hosted vector stores is 
often negligible. As the number of stored vectors grows into the hundreds of thousands 
or millions, however, self-hosted options running on modest hardware can cost a fraction 
of managed alternatives, particularly for read-heavy but low-throughput workloads.