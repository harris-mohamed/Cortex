# Notebook Specifications

This document contains specifications for each learning notebook. Use these to generate notebooks on-demand.

---

## Notebook 02: Embeddings Deep Dive

**File**: `02-embeddings-deep-dive.ipynb`

### Learning Objectives
- Understand what embeddings really are (not just "vectors")
- Compare different embedding models empirically
- Visualize embeddings in 2D to build intuition
- Identify when embeddings fail
- Learn the difference between semantic and lexical similarity

### Key Question
"Why do we need 1000+ dimensions for text embeddings?"

### Structure

1. **Setup** - Import embedding providers (OpenAI, sentence-transformers)

2. **Part 1: What Are Embeddings?**
   - Generate embeddings for simple words: "dog", "puppy", "car", "automobile"
   - Calculate cosine similarity manually
   - Show that similar words have similar vectors
   - Exercise: Predict which pairs are most similar before calculating

3. **Part 2: Visualizing Embeddings**
   - Embed sample chunks from vault
   - Use UMAP to reduce to 2D
   - Plot with labels
   - Exercise: Add your own sentences and see where they cluster

4. **Part 3: Model Comparison**
   - Compare OpenAI text-embedding-3-large vs sentence-transformers bge-base
   - Test on same sentences
   - Measure: similarity scores, speed, dimensions
   - Create comparison table
   - Exercise: Which model performs better for your use case?

5. **Part 4: When Embeddings Fail**
   - Test cases:
     - Acronyms: "RAG" vs "Retrieval Augmented Generation"
     - Negation: "This is good" vs "This is not good"
     - Rare terms: domain-specific jargon
     - Exact matches: "error code 404" vs similar phrases
   - Show similarity scores
   - Exercise: Find more failure cases from your vault

6. **Part 5: Embedding Chunks**
   - Take chunks from Notebook 01
   - Embed with both models
   - Compare retrieval results
   - Visualize chunk embeddings
   - Exercise: Does chunk size affect embedding quality?

7. **Insights & Takeaways**
   - When to use which model
   - Trade-offs: size, speed, quality
   - Why semantic search isn't perfect

---

## Notebook 03: Vector Database Comparison

**File**: `03-vector-db-comparison.ipynb`

### Learning Objectives
- Understand what vector databases actually do
- Implement a simple vector store from scratch
- Compare in-memory vs Qdrant vs ChromaDB
- Learn trade-offs: speed, features, complexity

### Key Question
"Why not just use a Python list of vectors?"

### Structure

1. **Setup** - Import numpy, qdrant-client, chromadb

2. **Part 1: Build Your Own Vector Store**
   - Implement simple class with numpy:
     ```python
     class SimpleVectorStore:
         def add(vectors, metadata)
         def search(query_vector, top_k)
         def delete(ids)
     ```
   - Use brute-force cosine similarity
   - Exercise: Implement the search method yourself

3. **Part 2: Test Simple Store**
   - Add embeddings from sample vault
   - Search for queries
   - Measure: time, memory usage
   - Exercise: How does performance scale? Test with 10, 100, 1000 vectors

4. **Part 3: Qdrant**
   - Start Qdrant Docker container
   - Create collection
   - Add same embeddings
   - Same search queries
   - Measure: time, memory
   - Explore: filtering, payload, hybrid search features

5. **Part 4: ChromaDB**
   - Initialize ChromaDB
   - Add embeddings
   - Same queries
   - Measure performance
   - Compare API simplicity

6. **Part 5: Side-by-Side Comparison**
   - Table comparing:
     - Setup complexity
     - Query speed
     - Memory usage
     - Features (filtering, metadata, hybrid)
     - Persistence
     - Scalability
   - Visualization: query time comparison chart

7. **Insights & Takeaways**
   - When to use each option
   - ANN vs brute-force
   - Production considerations

---

## Notebook 04: Dense Retrieval

**File**: `04-dense-retrieval.ipynb`

### Learning Objectives
- Understand vector similarity search mechanics
- Implement cosine similarity from scratch
- Learn about ANN (Approximate Nearest Neighbor) algorithms
- Explore top-k parameter effects
- Understand speed/accuracy trade-offs

### Key Question
"Why 'approximate' nearest neighbor? Isn't exact better?"

### Structure

1. **Part 1: Similarity Metrics**
   - Implement cosine similarity manually
   - Compare with Euclidean distance
   - Visualize in 2D: which metric makes sense?
   - Exercise: When would Euclidean be better?

2. **Part 2: Brute Force Search**
   - Implement exhaustive search
   - Test with different dataset sizes
   - Plot: time vs dataset size
   - Exercise: Predict complexity (O(n)? O(n²)?)

3. **Part 3: The Scaling Problem**
   - Simulate 1M vectors
   - Show brute force becomes impractical
   - Introduce need for ANN
   - Key insight: "Good enough" beats "perfect but slow"

4. **Part 4: ANN Algorithms Overview**
   - HNSW (Hierarchical Navigable Small World) - used by Qdrant
   - LSH (Locality Sensitive Hashing)
   - IVF (Inverted File Index)
   - Visual explanation of HNSW graph structure
   - No implementation (complex) - just understanding

5. **Part 5: Top-K Parameter**
   - Retrieve k=1, 5, 10, 20, 50 results
   - Compare relevance
   - Precision/recall trade-off
   - Exercise: Optimal k for your use case?

6. **Part 6: Retrieval Quality**
   - Define "good" retrieval (precision, recall, MRR)
   - Test queries on sample vault
   - Calculate metrics
   - Exercise: How does chunk size affect retrieval?

7. **Insights & Takeaways**
   - Speed vs accuracy fundamental trade-off
   - Why ANN is standard in production
   - How to choose top-k

---

## Notebook 05: Sparse Retrieval (BM25)

**File**: `05-sparse-retrieval.ipynb`

### Learning Objectives
- Understand keyword-based search (BM25, TF-IDF)
- Implement simple BM25 scorer
- Compare sparse vs dense retrieval
- Identify when keyword search wins
- Learn complementary strengths

### Key Question
"If embeddings are so good, why use keyword search at all?"

### Structure

1. **Part 1: TF-IDF Foundations**
   - Term Frequency: How often does term appear in document?
   - Inverse Document Frequency: How rare is the term?
   - Implement simple TF-IDF
   - Exercise: Calculate TF-IDF manually for sample sentence

2. **Part 2: BM25 Algorithm**
   - Evolution from TF-IDF
   - BM25 formula (with intuitive explanation, not just math)
   - Parameters: k1 (term saturation), b (length normalization)
   - Implement BM25 using rank-bm25 library
   - Exercise: Tune k1 and b parameters

3. **Part 3: BM25 on Sample Vault**
   - Index all chunks
   - Test queries
   - Show top results with scores
   - Exercise: Compare with your intuition - do scores make sense?

4. **Part 4: Dense vs Sparse Showdown**
   - Same queries on both methods
   - Side-by-side results
   - Cases where dense wins (synonyms, semantic similarity)
   - Cases where sparse wins (exact terms, acronyms, rare words)
   - Exercise: Create queries that favor each method

5. **Part 5: Failure Case Analysis**
   - Query: "machine learning"
     - Dense: might return "AI", "neural networks"
     - Sparse: only exact term matches
   - Query: "ML algorithm"
     - Dense: might miss acronym
     - Sparse: finds exact "ML"
   - Query: "not good" vs "bad"
     - Dense: understands similarity
     - Sparse: different keywords

6. **Part 6: When to Use What**
   - Decision tree visualization
   - Recommendation table
   - Teaser for hybrid approach

7. **Insights & Takeaways**
   - Complementary, not competitive
   - No one-size-fits-all solution
   - Foreshadow: combining both = best of both worlds

---

## Notebook 06: Hybrid Search

**File**: `06-hybrid-search.ipynb`

### Learning Objectives
- Combine dense + sparse retrieval
- Implement Reciprocal Rank Fusion (RRF)
- Prove hybrid > individual methods empirically
- Understand score normalization challenges
- Learn when hybrid is worth the complexity

### Key Question
"Why combine retrieval methods instead of picking the best one?"

### Structure

1. **Part 1: The Motivation**
   - Review dense and sparse strengths/weaknesses from Notebooks 04-05
   - Show queries where each fails
   - Hypothesis: combining gets best of both
   - Exercise: Predict - will hybrid always win?

2. **Part 2: Score Normalization Problem**
   - Dense scores: 0.8, 0.75, 0.7 (cosine similarity)
   - Sparse scores: 14.2, 8.5, 3.1 (BM25 scores)
   - Can't just add them! Different scales
   - Show naive combination failing
   - Exercise: Try min-max normalization - does it work?

3. **Part 3: Reciprocal Rank Fusion**
   - Elegant solution: use ranks, not scores
   - Formula: `score = sum(1 / (k + rank_i))`
   - Implement RRF
   - No normalization needed!
   - Exercise: Implement RRF yourself

4. **Part 4: Hybrid Search Implementation**
   - Retrieve from dense (top-20)
   - Retrieve from sparse (top-20)
   - Fuse with RRF
   - Return top-10
   - Exercise: Does changing k parameter matter?

5. **Part 5: A/B Testing**
   - Create test queries (10-15 examples)
   - Run: dense only, sparse only, hybrid
   - Manual relevance judgment
   - Calculate: precision@5, recall@10, MRR
   - Comparison table and charts

6. **Part 6: Real-World Results**
   - Test on your sample vault
   - Queries that benefit from hybrid:
     - Semantic + exact term requirements
     - Acronyms + context
     - Multi-faceted questions
   - Show concrete examples
   - Exercise: Find a query where hybrid DOESN'T help

7. **Part 7: The Cost/Benefit**
   - Hybrid adds complexity: 2 indexes, 2 retrievals
   - More storage, more computation
   - When is it worth it?
   - Decision framework

8. **Insights & Takeaways**
   - Hybrid typically improves recall
   - RRF is simple and effective
   - Not always necessary (depends on use case)

---

## Notebook 07: End-to-End Pipeline

**File**: `07-end-to-end-pipeline.ipynb`

### Learning Objectives
- Build complete RAG pipeline from scratch
- Apply all learnings from Notebooks 01-06
- Optimize configuration for YOUR data
- Measure end-to-end quality
- Document best practices discovered

### Key Question
"What's the optimal configuration for MY specific use case?"

### Structure

1. **Part 1: Pipeline Architecture**
   - Diagram: Vault → Parse → Chunk → Embed → Store → Query → Retrieve → Generate
   - Decision points at each stage
   - Configuration options recap

2. **Part 2: Ingestion Pipeline**
   - Load documents from sample_vault (or your own!)
   - Parse with ObsidianParser
   - Choose chunking strategy (from Notebook 01)
   - Generate embeddings (from Notebook 02)
   - Store in vector DB (from Notebook 03)
   - Exercise: Implement full ingestion

3. **Part 3: Retrieval Pipeline**
   - Implement query flow
   - Choice: dense, sparse, or hybrid (from Notebooks 04-06)
   - Reranking (optional - Cohere API)
   - Exercise: Build retrieval function

4. **Part 4: Configuration Experiments**
   - Test matrix:
     - Chunk sizes: 300, 500, 800
     - Strategies: recursive, sliding
     - Retrieval: dense, hybrid
     - Top-k: 5, 10, 20
   - Measure retrieval quality for each
   - Find optimal configuration

5. **Part 5: Quality Evaluation**
   - Create test questions for your vault
   - Manual relevance judgments
   - Calculate metrics
   - Error analysis: when does it fail?
   - Exercise: Improve your worst queries

6. **Part 6: Your Own Vault**
   - Apply to your real Obsidian vault
   - Ingest, query, iterate
   - Document what works
   - Surprises and learnings

7. **Part 7: Production Considerations**
   - Incremental updates (not full re-index)
   - Metadata filtering
   - Query optimization
   - Monitoring and logging
   - Cost estimation

8. **Final Reflection**
   - What configuration worked best?
   - What surprised you?
   - What would you do differently?
   - Next steps for your RAG system

9. **Next Steps Beyond Notebooks**
   - Add LLM generation (Claude API)
   - Build simple UI
   - Implement reranking
   - Add semantic chunking (was placeholder)
   - Deploy for real use

---

## Usage Instructions

When the user is ready for a specific notebook:

1. Read this spec file
2. Generate the notebook in Jupyter JSON format
3. Follow the same pedagogical structure as Notebook 01
4. Include:
   - Learning objectives at top
   - Theory/intuition sections
   - "TODO: YOUR CODE HERE" exercise cells
   - Reflection prompts ("✍️ Your Insights")
   - Visualizations
   - Key takeaways at end
5. Keep the tone: curious, exploratory, focused on "why" not just "how"
6. Balance: moderate math depth (formulas with intuition, not proofs)
