"""
Utility functions for RAG learning notebooks

This module provides helper functions to reduce boilerplate in notebooks
while still keeping the learning focus on core concepts.
"""

import re
from pathlib import Path
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def setup_notebook_style():
    """Set up consistent plotting style for all notebooks"""
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['font.size'] = 11


def load_sample_documents(vault_path: str = "../sample_vault") -> Dict[str, str]:
    """
    Load all markdown files from sample vault

    Args:
        vault_path: Path to the sample vault directory

    Returns:
        Dict mapping filename to content
    """
    vault = Path(vault_path)
    documents = {}

    for md_file in vault.glob("*.md"):
        if md_file.name == "README.md":
            continue

        with open(md_file, 'r', encoding='utf-8') as f:
            documents[md_file.stem] = f.read()

    return documents


def count_tokens_simple(text: str) -> int:
    """
    Simple token counter (rough approximation)

    Uses whitespace splitting - good enough for learning purposes.
    For production, use tiktoken.

    Args:
        text: Input text

    Returns:
        Approximate token count
    """
    # Rough approximation: 1 token ≈ 4 characters for English
    return len(text) // 4


def visualize_chunks(chunks: List[str], max_display: int = 5):
    """
    Visualize chunk sizes and content

    Args:
        chunks: List of text chunks
        max_display: Maximum number of chunks to display in detail
    """
    chunk_lengths = [count_tokens_simple(c) for c in chunks]

    # Plot chunk size distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax1.hist(chunk_lengths, bins=20, edgecolor='black', alpha=0.7)
    ax1.axvline(np.mean(chunk_lengths), color='red', linestyle='--',
                label=f'Mean: {np.mean(chunk_lengths):.0f}')
    ax1.set_xlabel('Chunk Size (tokens)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Chunk Sizes')
    ax1.legend()

    # Bar chart of individual chunks
    ax2.bar(range(len(chunks)), chunk_lengths)
    ax2.set_xlabel('Chunk Index')
    ax2.set_ylabel('Size (tokens)')
    ax2.set_title('Size of Each Chunk')

    plt.tight_layout()
    plt.show()

    # Display first few chunks
    print(f"\n{'='*80}")
    print(f"Total Chunks: {len(chunks)}")
    print(f"Average Size: {np.mean(chunk_lengths):.1f} tokens")
    print(f"Min/Max Size: {min(chunk_lengths)} / {max(chunk_lengths)} tokens")
    print(f"{'='*80}\n")

    for i, chunk in enumerate(chunks[:max_display]):
        print(f"--- Chunk {i+1} ({count_tokens_simple(chunk)} tokens) ---")
        # Show first 200 chars
        preview = chunk[:200].replace('\n', ' ')
        print(f"{preview}...")
        print()


def compare_chunking_strategies(
    text: str,
    chunkers: Dict[str, Any],
    strategy_names: List[str]
) -> Dict[str, List[str]]:
    """
    Compare multiple chunking strategies side-by-side

    Args:
        text: Text to chunk
        chunkers: Dict mapping strategy name to chunker function
        strategy_names: List of strategy names to compare

    Returns:
        Dict mapping strategy name to list of chunks
    """
    results = {}

    for name in strategy_names:
        if name in chunkers:
            chunks = chunkers[name](text)
            results[name] = chunks

    # Comparison visualization
    fig, axes = plt.subplots(len(strategy_names), 1, figsize=(12, 4*len(strategy_names)))

    if len(strategy_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, strategy_names):
        if name in results:
            chunk_sizes = [count_tokens_simple(c) for c in results[name]]
            ax.bar(range(len(chunk_sizes)), chunk_sizes, alpha=0.7)
            ax.set_title(f'{name} - {len(chunk_sizes)} chunks, '
                        f'avg {np.mean(chunk_sizes):.0f} tokens')
            ax.set_xlabel('Chunk Index')
            ax.set_ylabel('Size (tokens)')

    plt.tight_layout()
    plt.show()

    return results


def simple_cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors

    Args:
        vec1, vec2: Embedding vectors

    Returns:
        Cosine similarity score (0 to 1, higher = more similar)
    """
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)

    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    return dot_product / (norm1 * norm2)


def visualize_embeddings_2d(
    embeddings: np.ndarray,
    labels: List[str],
    method: str = 'umap'
):
    """
    Visualize high-dimensional embeddings in 2D

    Args:
        embeddings: Array of shape (n_samples, embedding_dim)
        labels: Labels for each embedding
        method: Dimensionality reduction method ('umap' or 'pca')
    """
    if method == 'umap':
        from umap import UMAP
        reducer = UMAP(n_components=2, random_state=42)
    else:
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2, random_state=42)

    # Reduce to 2D
    embeddings_2d = reducer.fit_transform(embeddings)

    # Plot
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                         alpha=0.6, s=100)

    # Add labels
    for i, label in enumerate(labels):
        plt.annotate(label, (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                    fontsize=9, alpha=0.7)

    plt.title(f'Embedding Visualization ({method.upper()})')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def print_retrieval_results(
    query: str,
    results: List[Dict[str, Any]],
    top_k: int = 5
):
    """
    Pretty print retrieval results

    Args:
        query: Original query
        results: List of dicts with 'text' and 'score' keys
        top_k: Number of results to display
    """
    print(f"{'='*80}")
    print(f"Query: {query}")
    print(f"{'='*80}\n")

    for i, result in enumerate(results[:top_k], 1):
        score = result.get('score', 0)
        text = result.get('text', '')
        source = result.get('source', 'unknown')

        print(f"Result {i} | Score: {score:.4f} | Source: {source}")
        print(f"{'-'*80}")
        # Show first 300 chars
        preview = text[:300].replace('\n', ' ')
        print(f"{preview}...")
        print()


def calculate_retrieval_metrics(
    retrieved: List[str],
    relevant: List[str],
    k: int = 10
) -> Dict[str, float]:
    """
    Calculate retrieval metrics

    Args:
        retrieved: List of retrieved document IDs (in order)
        relevant: List of relevant document IDs
        k: Cut-off for metrics

    Returns:
        Dict with precision, recall, and other metrics
    """
    retrieved_at_k = set(retrieved[:k])
    relevant_set = set(relevant)

    # Precision @ k
    precision = len(retrieved_at_k & relevant_set) / k if k > 0 else 0

    # Recall @ k
    recall = len(retrieved_at_k & relevant_set) / len(relevant_set) if relevant_set else 0

    # Mean Reciprocal Rank
    mrr = 0
    for i, doc in enumerate(retrieved, 1):
        if doc in relevant_set:
            mrr = 1 / i
            break

    return {
        'precision@k': precision,
        'recall@k': recall,
        'mrr': mrr,
        'f1': 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    }


def highlight_text_differences(text1: str, text2: str, context: int = 50):
    """
    Show where two texts differ (useful for seeing chunk overlap)

    Args:
        text1: First text
        text2: Second text
        context: Characters of context to show around differences
    """
    # Find common prefix and suffix
    min_len = min(len(text1), len(text2))

    # Common prefix
    prefix_len = 0
    for i in range(min_len):
        if text1[i] == text2[i]:
            prefix_len += 1
        else:
            break

    # Common suffix
    suffix_len = 0
    for i in range(1, min_len - prefix_len + 1):
        if text1[-i] == text2[-i]:
            suffix_len += 1
        else:
            break

    print("Text 1:")
    print(f"...{text1[max(0, prefix_len-context):prefix_len+context]}...")
    print(f"\nText 2:")
    print(f"...{text2[max(0, prefix_len-context):prefix_len+context]}...")
    print(f"\nCommon prefix length: {prefix_len} chars")
    print(f"Common suffix length: {suffix_len} chars")


# Convenience imports for notebooks
def notebook_imports():
    """
    Return string of common imports for notebooks
    Useful for copying into notebook cells
    """
    return """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Add project root to path
sys.path.append('..')

# Import project modules
from src.ingestion import ObsidianParser, get_chunker, get_embedding_provider

# Import notebook utilities
from utils import *

# Set up visualization style
setup_notebook_style()
"""
