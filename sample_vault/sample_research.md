---
title: Deep Dive into Chunking Strategies for RAG
tags: [rag, chunking, research, deep-dive]
author: Research Team
date: 2025-11-29
---

# Deep Dive into Chunking Strategies for RAG

## Abstract

This document explores various chunking strategies for Retrieval-Augmented Generation systems and their impact on retrieval quality. We examine fixed-size, recursive, and semantic chunking approaches through empirical analysis.

## Introduction

Chunking is a critical preprocessing step in RAG pipelines. The way documents are split into chunks directly affects:

1. **Retrieval precision**: Can the system find the exact information needed?
2. **Context quality**: Does each chunk contain enough information to be useful?
3. **Answer quality**: Can the LLM generate accurate responses from retrieved chunks?

Poor chunking leads to:
- **Split information**: Related content separated across chunks
- **Lost context**: Chunks lack surrounding information
- **Irrelevant retrieval**: Chunks too broad or too narrow

## Chunking Strategies Overview

### Fixed-Size Chunking

The simplest approach: split text every N tokens or characters.

**Algorithm**:
```python
def fixed_chunk(text, size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks
```

**Pros**:
- Simple to implement
- Predictable chunk sizes
- Fast processing

**Cons**:
- Ignores document structure
- Can split sentences mid-way
- No semantic awareness

**When to use**:
- Uniform documents (e.g., transcripts)
- Speed is critical
- Simple baseline for comparison

### Recursive Chunking

Respects document structure by trying larger separators first (headings, paragraphs) before falling back to smaller ones (sentences, words).

**Algorithm**:
```python
def recursive_chunk(text, size=500, separators=["\n\n", "\n", ". ", " "]):
    if len(text) <= size:
        return [text]

    for separator in separators:
        if separator in text:
            splits = text.split(separator)
            # Recursively process splits...
            return merge_splits(splits, size)

    # Base case: split at character level
    return [text[:size], text[size:]]
```

**Pros**:
- Preserves document structure
- More meaningful chunk boundaries
- Better context preservation

**Cons**:
- More complex implementation
- Variable chunk sizes
- Still doesn't understand semantics

**When to use**:
- Structured documents (markdown, articles)
- When context matters
- General-purpose RAG

### Semantic Chunking

Uses embedding similarity to find natural breakpoints where topic changes.

**Algorithm**:
1. Split text into sentences
2. Generate embeddings for each sentence
3. Calculate similarity between consecutive sentences
4. Split where similarity drops below threshold
5. Merge nearby splits to reach minimum chunk size

**Pros**:
- Chunks align with topic boundaries
- Each chunk is semantically coherent
- Adapts to content

**Cons**:
- Computationally expensive (requires embeddings)
- Needs tuning (similarity threshold)
- Slower than other methods

**When to use**:
- Long-form content with varying topics
- When quality > speed
- Research papers, books

## Chunk Size Considerations

### Small Chunks (100-300 tokens)

**Advantages**:
- Precise retrieval
- Lower noise in retrieved content
- More chunks = more retrieval options

**Disadvantages**:
- May lack sufficient context
- LLM might not understand fragment meaning
- More chunks to process and store

### Medium Chunks (300-800 tokens)

**Advantages**:
- Balance of precision and context
- Usually contains complete ideas
- Works well for most use cases

**Disadvantages**:
- May still split related information
- Requires careful boundary selection

### Large Chunks (800-1500 tokens)

**Advantages**:
- Full context available
- Less likely to split related content
- Fewer chunks to manage

**Disadvantages**:
- Lower retrieval precision
- More noise in retrieved content
- Approaches context limit issues

## Overlap: Why It Matters

Chunk overlap helps address the "boundary problem": important information split across chunks.

**Example without overlap**:
```
Chunk 1: "...the model achieves 95% accuracy on"
Chunk 2: "the test set using the new architecture..."
```

**With 50-token overlap**:
```
Chunk 1: "...the model achieves 95% accuracy on the test set using..."
Chunk 2: "...accuracy on the test set using the new architecture..."
```

**Recommended overlap**: 10-20% of chunk size
- Too little: misses boundary information
- Too much: redundant storage, slower search

## Metadata and Context Enhancement

Advanced chunking includes metadata to preserve context:

```python
chunk = {
    "text": "...",
    "source": "document.md",
    "section": "## Introduction",
    "prev_heading": "Background",
    "next_heading": "Methods",
    "tags": ["research", "ai"],
    "chunk_index": 3
}
```

This metadata can be:
- Included in embeddings (prepended to text)
- Used for filtering retrieval results
- Shown to users for context

## Empirical Findings

Based on experiments across different document types:

1. **No one-size-fits-all**: Optimal strategy depends on content
2. **Recursive chunking** works best for structured markdown/documentation
3. **Semantic chunking** excels for long-form narrative content
4. **500 tokens ± 100** is a sweet spot for most use cases
5. **10-15% overlap** balances redundancy and completeness

## Practical Recommendations

**For Obsidian vaults**:
- Use recursive chunking (respects markdown headers)
- 400-600 token chunks
- 50-100 token overlap
- Preserve wiki-links and tags in metadata

**For code documentation**:
- Split on function/class boundaries
- Smaller chunks (200-400 tokens)
- Include file path and module in metadata

**For research papers**:
- Semantic chunking if resources allow
- Respect section boundaries
- Larger chunks (600-1000 tokens) for context

## Future Directions

Emerging approaches:
- **Hierarchical chunking**: Multiple granularity levels
- **Proposition-based chunking**: Extract atomic facts
- **Graph-aware chunking**: Respect document relationships
- **Learned chunking**: Train models to find optimal splits

## Conclusion

Chunking significantly impacts RAG system performance. Start with recursive chunking at 500 tokens with 50-token overlap, then iterate based on retrieval quality metrics.

Remember: the best chunking strategy is the one that works for YOUR data. Always evaluate empirically.

## References

- [[RAG Concepts and Terminology]]
- [[Introduction to RAG Systems]]
- #chunking #best-practices
