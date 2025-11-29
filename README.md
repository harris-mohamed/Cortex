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

## Usage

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

- [x] Project initialization
- [ ] Obsidian markdown parser with frontmatter support
- [ ] Chunking strategies (recursive, semantic, sliding)
- [ ] Vector database integration (Qdrant)
- [ ] Dense retrieval (embeddings + cosine similarity)
- [ ] Sparse retrieval (BM25)
- [ ] Hybrid search with RRF
- [ ] Reranking (Cohere API)
- [ ] LLM integration (Claude)
- [ ] Evaluation metrics
- [ ] Comparative analysis of strategies
- [ ] Documentation of learnings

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
