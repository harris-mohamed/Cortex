# RAG Learning Journey - Personal Notes

This document tracks insights and learnings as you work through the RAG notebooks.

## Purpose

Document your discoveries, "aha!" moments, and questions as you learn. This becomes your personal reference and demonstrates your understanding.

---

## Notebook 01: Chunking Exploration

**Date completed**: ___________

### Key Insights

**Chunk Size**:
- Small chunks (100-300 tokens):
  - Pros:
  - Cons:
  - Best for:

- Medium chunks (300-800 tokens):
  - Pros:
  - Cons:
  - Best for:

- Large chunks (800+ tokens):
  - Pros:
  - Cons:
  - Best for:

**Overlap**:
- Why it matters:
- Optimal overlap ratio:
- Trade-offs:

**Chunking Strategies**:
- Fixed-size:
  - When to use:
  - Limitations:

- Recursive:
  - When to use:
  - Advantages:

- Semantic (future):
  - When to use:
  - Complexity:

### Experiments Run

1.
2.
3.

### Surprising Discoveries


### Questions for Further Exploration


---

## Notebook 02: Embeddings Deep Dive

**Date completed**: ___________

### Key Insights

**What Embeddings Are**:
-

**Model Comparison**:
- OpenAI text-embedding-3-large:
  - Pros:
  - Cons:
  - Cost:

- Sentence-transformers (bge-base):
  - Pros:
  - Cons:
  - Cost:

**When Embeddings Fail**:
- Acronyms:
- Negation:
- Rare terms:
- Exact matches:

**Dimensionality**:
- Why 1000+ dimensions?
- Trade-offs with dimension reduction:

### Experiments Run


### Surprising Discoveries


### Questions for Further Exploration


---

## Notebook 03: Vector Database Comparison

**Date completed**: ___________

### Key Insights

**Simple Vector Store (Numpy)**:
- Performance:
- Limitations:
- When to use:

**Qdrant**:
- Performance:
- Features:
- Complexity:
- When to use:

**ChromaDB**:
- Performance:
- Features:
- Complexity:
- When to use:

**ANN vs Brute Force**:
- Speed difference:
- Accuracy trade-off:

### Experiments Run


### Surprising Discoveries


### Questions for Further Exploration


---

## Notebook 04: Dense Retrieval

**Date completed**: ___________

### Key Insights

**Cosine Similarity**:
- Why it works for embeddings:
- vs Euclidean distance:

**ANN Algorithms**:
- HNSW:
- Why approximate is acceptable:

**Top-K Selection**:
- Optimal k for my use case:
- Precision vs recall trade-off:

### Experiments Run


### Surprising Discoveries


### Questions for Further Exploration


---

## Notebook 05: Sparse Retrieval (BM25)

**Date completed**: ___________

### Key Insights

**BM25 Algorithm**:
- How it works:
- Parameters (k1, b):
- vs TF-IDF:

**When BM25 Wins**:
- Use cases:
- Examples from my vault:

**When Dense Wins**:
- Use cases:
- Examples from my vault:

### Experiments Run


### Surprising Discoveries


### Questions for Further Exploration


---

## Notebook 06: Hybrid Search

**Date completed**: ___________

### Key Insights

**Reciprocal Rank Fusion**:
- How it works:
- Why it's elegant:
- Alternatives considered:

**Hybrid Performance**:
- Improvement over dense:
- Improvement over sparse:
- When hybrid doesn't help:

**Cost/Benefit**:
- Added complexity:
- Worth it for my use case?

### Experiments Run


### Surprising Discoveries


### Questions for Further Exploration


---

## Notebook 07: End-to-End Pipeline

**Date completed**: ___________

### Optimal Configuration Found

**For my vault/use case**:
- Chunk size:
- Chunk strategy:
- Overlap:
- Embedding model:
- Vector DB:
- Retrieval method:
- Top-k:

**Why this configuration**:


### Performance Metrics

- Precision@5:
- Recall@10:
- MRR:
- Average query time:

### Experiments Run


### Surprising Discoveries


### Questions for Further Exploration


---

## Overall Learnings

### Biggest "Aha!" Moments

1.
2.
3.

### Most Useful Techniques for My Use Case


### Common Pitfalls Discovered


### Trade-offs That Matter Most


### Next Steps

What I want to build next:
1.
2.
3.

Areas to explore deeper:
1.
2.
3.

---

## Portfolio Notes

*Use this section to capture points for explaining this project in interviews or portfolio*

**What I built**:


**Why I built it this way**:


**Key technical decisions**:


**What I'd do differently**:


**Demonstrable skills**:
-
-
-
