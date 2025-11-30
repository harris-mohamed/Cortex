# Obsidian RAG Research Tool

A deep research RAG (Retrieval-Augmented Generation) application built to understand RAG fundamentals while creating a production-quality tool for querying Obsidian vaults.

## Project Philosophy

This project prioritizes **learning and understanding** over using high-level abstractions. By implementing core RAG components from scratch, we develop intuition about:

- Chunking strategies and their trade-offs
- Hybrid search (dense + sparse retrieval)
- Reranking mechanisms
- Retrieval quality evaluation

## Architecture

```
Obsidian Vault → Ingestion Pipeline → Vector DB (Qdrant)
                      ↓
                  - Parse markdown
                  - Smart chunking (configurable)
                  - Generate embeddings
                  - Store with metadata

Query → Hybrid Retrieval → Reranking → Context Assembly → LLM → Response
         ↓
      - Vector similarity (dense)
      - BM25 keyword (sparse)
      - Reciprocal Rank Fusion
```

## Features

### Phase 1: Core RAG Pipeline (Current)
- **Markdown-aware parsing**: Respects Obsidian wiki-links, backlinks, tags, frontmatter
- **Multiple chunking strategies**:
  - Recursive splitting (respects document structure)
  - Semantic chunking (embedding-based breakpoints)
  - Sliding window (baseline with overlap)
- **Hybrid search**: Dense (vector) + Sparse (BM25) retrieval
- **Reranking**: Cohere API or self-hosted cross-encoder
- **Evaluation harness**: Measure retrieval quality empirically

### Phase 2: Production Polish (Planned)
- Web UI
- Monitoring and observability
- Deployment infrastructure

## Installation

### Prerequisites
- Python 3.10+
- Docker (for Qdrant vector database)

### Setup

1. Clone the repository:
```bash
git clone <repo-url>
cd Cortex
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -e .
```

4. Start Qdrant (vector database):
```bash
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant
```

5. Configure environment:
```bash
cp .env.example .env
# Edit .env with your API keys and Obsidian vault path
```

## Configuration

Edit `config/models.yaml` to switch between:
- **Embedding models**: OpenAI vs open-weight (bge-large)
- **LLMs**: Anthropic Claude, OpenAI, Ollama, Groq
- **Chunking strategies**: Recursive, semantic, sliding window
- **Retrieval settings**: Top-k, fusion methods, reranking

## Learning Path (Recommended Start)

**Branch**: `dev/learning`

If you want to learn RAG fundamentals through hands-on experimentation, start with the interactive notebooks. This learning path focuses on understanding the "why" behind each component.

### Setup for Learning

```bash
# Switch to learning branch
git checkout dev/learning

# Install with notebook dependencies
pip install -e ".[notebooks]"

# Start Jupyter
jupyter notebook notebooks/
```

### Interactive Notebooks

Work through these notebooks sequentially:

1. **01-chunking-exploration.ipynb** ✓ *Available now*
   - Why chunking matters
   - Chunk size vs retrieval quality
   - Fixed vs recursive strategies
   - Hands-on: Implement chunking, compare strategies

2. **02-embeddings-deep-dive.ipynb** *Generate on-demand*
   - What embeddings really are
   - Compare OpenAI vs open-weight models
   - Visualize in 2D (UMAP)
   - When embeddings fail

3. **03-vector-db-comparison.ipynb** *Generate on-demand*
   - Build simple vector store from scratch
   - Compare Qdrant, ChromaDB, numpy
   - Speed vs features trade-offs

4. **04-dense-retrieval.ipynb** *Generate on-demand*
   - Cosine similarity mechanics
   - ANN algorithms (HNSW)
   - Top-k parameter effects

5. **05-sparse-retrieval.ipynb** *Generate on-demand*
   - BM25 algorithm
   - When keyword search beats semantic
   - Complementary strengths

6. **06-hybrid-search.ipynb** *Generate on-demand*
   - Reciprocal Rank Fusion
   - Prove hybrid > individual methods
   - Score normalization

7. **07-end-to-end-pipeline.ipynb** *Generate on-demand*
   - Full RAG pipeline
   - Apply to your vault
   - Find optimal configuration

### Sample Vault

Add your own documents to `sample_vault/` or use the provided examples:
- `example_note.md` - Obsidian features demo
- `rag_concepts.md` - RAG terminology
- `sample_research.md` - Long-form content for chunking tests

### Document Your Learning

As you work through notebooks, capture insights in `docs/learning-notes.md`. This becomes your personal reference and portfolio evidence.

---

## Production Usage (When Ready)

### Ingest Obsidian Vault
```bash
python -m src.main ingest --vault-path /path/to/vault
```

### Query
```bash
python -m src.main query "What are the main themes in my research notes?"
```

### Evaluate Retrieval Quality
```bash
python -m src.main evaluate
```

## Project Structure

```
obsidian-rag/
├── src/
│   ├── ingestion/
│   │   ├── parser.py          # Obsidian markdown parser
│   │   ├── chunkers.py        # Multiple chunking strategies
│   │   └── embeddings.py      # Embedding generation
│   ├── retrieval/
│   │   ├── vector_search.py   # Dense retrieval
│   │   ├── bm25_search.py     # Sparse retrieval
│   │   ├── hybrid.py          # Fusion logic
│   │   └── reranker.py        # Reranking implementation
│   ├── evaluation/
│   │   ├── metrics.py         # Precision, recall, MRR
│   │   └── synthetic_qa.py    # Test generation
│   └── main.py                # CLI orchestration
├── tests/
├── docs/                      # Learning documentation
├── config/
│   └── models.yaml            # Model configuration
└── data/                      # Local vault data
```

## Development Roadmap

### Core Components
- [x] Project initialization
- [x] Obsidian markdown parser with frontmatter support
- [x] Chunking strategies (recursive, semantic placeholder, sliding)
- [x] Embedding providers (OpenAI, sentence-transformers)
- [ ] Vector database integration (Qdrant)
- [ ] Dense retrieval (embeddings + cosine similarity)
- [ ] Sparse retrieval (BM25)
- [ ] Hybrid search with RRF
- [ ] Reranking (Cohere API)
- [ ] LLM integration (Claude)
- [ ] Evaluation metrics
- [ ] CLI orchestration

### Learning Materials
- [x] Interactive notebook framework
- [x] Notebook 01: Chunking Exploration
- [x] Notebook specifications (02-07) for on-demand generation
- [x] Sample vault with example documents
- [x] Learning notes template
- [ ] Comparative analysis documentation
- [ ] Best practices guide

## Why This Approach?

**No heavy frameworks initially**: We avoid LangChain/LangGraph to understand core mechanics. Frameworks abstract away the learning objectives.

**Obsidian-native**: Leverages wiki-links, backlinks, tags, and graph structure rather than treating notes as generic documents.

**Empirical evaluation**: Every design decision (chunking size, retrieval method) is measured and documented with real metrics.

**Portfolio quality**: Demonstrates depth of understanding, not just tool proficiency.

## License

MIT

## Learning Resources

See `docs/` for detailed analysis of:
- Chunking strategy comparisons
- Retrieval quality measurements
- Design decisions and trade-offs
