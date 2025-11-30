# Sample Vault for RAG Learning

This directory is where you'll place documents for testing the RAG pipeline.

## Quick Start

Add your own markdown files here! The notebooks will use these files for learning exercises.

## Structure

You can organize files however you like:
```
sample_vault/
├── notes/
│   ├── research_note.md
│   └── meeting_notes.md
├── projects/
│   └── project_overview.md
└── references/
    └── article_summary.md
```

## Obsidian-Specific Features

If you're using Obsidian files, the parser supports:

### Wiki-links
```markdown
[[Other Note]] or [[Other Note|Display Text]]
```

### Tags
```markdown
#machine-learning #rag #research
```

### Frontmatter
```markdown
---
title: My Note Title
tags: [research, ai]
created: 2025-11-29
---
```

## Example Files Included

- `example_note.md` - A sample note showing Obsidian features
- `rag_concepts.md` - RAG terminology for testing
- `sample_research.md` - Longer document for chunking experiments

## Tips for Learning

1. **Start small**: Use 2-3 documents initially to understand retrieval
2. **Add variety**: Include different document lengths, topics, formats
3. **Test edge cases**: Short documents, very long documents, code blocks
4. **Your own data**: Once comfortable, try your actual Obsidian vault

## What Happens to These Files

The notebooks will:
1. Parse these files
2. Chunk them into smaller pieces
3. Generate embeddings
4. Store in vector database
5. Retrieve relevant chunks for queries

Nothing is modified - these files are read-only for the pipeline.
