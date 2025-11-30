# RAG Learning Notebooks

Welcome to the hands-on learning path for understanding Retrieval-Augmented Generation!

## Philosophy

These notebooks prioritize **understanding WHY** over just knowing HOW. You'll implement key components yourself, run experiments, and discover trade-offs through empirical testing.

## Prerequisites

```bash
# Install dependencies
pip install -e ".[notebooks]"

# Verify installation
jupyter notebook
```

## Notebook Sequence

### ✓ Notebook 01: Chunking Exploration
**Status**: Ready to use
**File**: `01-chunking-exploration.ipynb`

Learn why chunking matters and how chunk size affects retrieval quality.

**You'll discover**:
- Why we can't just embed entire documents
- Small vs large chunks trade-offs
- The boundary problem and why overlap helps
- Fixed-size vs recursive chunking
- Real-world retrieval simulation

**Hands-on**: Implement your own chunker, compare strategies, run experiments

---

### ✓ Notebook 02: Embeddings Deep Dive
**Status**: Ready to use
**File**: `02-embeddings-deep-dive.ipynb`

Understand what embeddings really are and when they fail.

**You'll discover**:
- What 1000+ dimensions represent
- Comparing embedding models empirically
- Visualizing embeddings in 2D with UMAP
- When embeddings fail (acronyms, negation, rare terms)

**Hands-on**: Generate embeddings, visualize semantic space, find failure cases

---

### 📋 Notebook 03: Vector Database Comparison
**Status**: Generate on-demand
**Spec**: See `notebook-specs.md`

Build a vector store from scratch and compare with production databases.

**To generate**: Ask me "Please generate notebook 03"

---

### 📋 Notebook 04: Dense Retrieval
**Status**: Generate on-demand
**Spec**: See `notebook-specs.md`

Master vector similarity search and approximate nearest neighbor algorithms.

**To generate**: Ask me "Please generate notebook 04"

---

### 📋 Notebook 05: Sparse Retrieval (BM25)
**Status**: Generate on-demand
**Spec**: See `notebook-specs.md`

Understand keyword search and when it beats semantic search.

**To generate**: Ask me "Please generate notebook 05"

---

### 📋 Notebook 06: Hybrid Search
**Status**: Generate on-demand
**Spec**: See `notebook-specs.md`

Combine dense and sparse retrieval for best results.

**To generate**: Ask me "Please generate notebook 06"

---

### 📋 Notebook 07: End-to-End Pipeline
**Status**: Generate on-demand
**Spec**: See `notebook-specs.md`

Build the complete RAG pipeline and apply to your vault.

**To generate**: Ask me "Please generate notebook 07"

---

## How to Use These Notebooks

### 1. Work Sequentially
Each notebook builds on concepts from previous ones. Don't skip ahead!

### 2. Do the Exercises
Cells marked "TODO: YOUR CODE HERE" are crucial. Implement them yourself before checking solutions.

### 3. Answer Reflection Prompts
The "✍️ Your Insights" sections help solidify understanding. Actually write answers!

### 4. Experiment
Try the suggested experiments and create your own. Curiosity is key.

### 5. Document Learnings
Use `docs/learning-notes.md` to capture insights as you go.

## Sample Vault

The `sample_vault/` directory contains example documents:
- `example_note.md` - Demonstrates Obsidian features
- `rag_concepts.md` - RAG terminology for testing
- `sample_research.md` - Long-form content for chunking

**Add your own documents** to test with real data!

## Utility Functions

The `utils.py` module provides helpers for:
- Visualization (charts, plots, 2D projections)
- Document loading
- Metrics calculation
- Pretty printing results

Import with: `from utils import *`

## Getting Help

- **Notebook specs**: See `notebook-specs.md` for detailed content plans
- **Stuck on an exercise?**: That's part of learning! Try debugging, then ask for hints
- **Want to go deeper?**: Extend experiments, read the source code in `src/`

## After the Notebooks

Once you've completed the learning path:

1. **Document your findings** in `docs/learning-notes.md`
2. **Build something real** with the production components in `src/`
3. **Share your learnings** - this is portfolio-worthy!

## Tips for Success

- **Take your time**: Understanding beats speed
- **Ask "why?"**: Don't just accept that something works
- **Test your assumptions**: Run experiments to verify intuition
- **Compare results**: Empirical data > opinions
- **Have fun!**: RAG is fascinating once you understand it

Happy learning! 🚀
