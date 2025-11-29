"""
Chunking Strategies for RAG

Implements multiple chunking approaches to compare trade-offs:
1. Recursive: Respects document structure (headers, paragraphs)
2. Semantic: Uses embedding similarity to find natural breakpoints
3. Sliding Window: Fixed-size overlapping windows (baseline)
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional
import tiktoken


@dataclass
class Chunk:
    """Represents a text chunk with metadata"""

    text: str
    chunk_id: str  # Unique identifier
    source_path: str  # Original file path
    chunk_index: int  # Position in document
    metadata: dict  # Additional context (headers, tags, etc.)

    # Chunk boundaries
    start_char: int = 0
    end_char: int = 0

    def __len__(self) -> int:
        """Return token count"""
        return count_tokens(self.text)


def count_tokens(text: str, model: str = "cl100k_base") -> int:
    """Count tokens in text using tiktoken"""
    try:
        encoding = tiktoken.get_encoding(model)
        return len(encoding.encode(text))
    except Exception:
        # Fallback: rough approximation
        return len(text) // 4


class Chunker(ABC):
    """Base class for chunking strategies"""

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """
        Split text into chunks

        Args:
            text: Input text to chunk
            metadata: Optional metadata to attach to chunks

        Returns:
            List of Chunk objects
        """
        pass


class RecursiveChunker(Chunker):
    """
    Recursive chunker that respects document structure

    Tries to split on larger separators first (headers, paragraphs),
    then falls back to smaller separators (sentences, words) if needed.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
    ):
        """
        Initialize recursive chunker

        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks in tokens
            separators: List of separators to try, in order of preference
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Default separators respect markdown structure
        self.separators = separators or [
            "\n## ",  # H2 headers
            "\n### ",  # H3 headers
            "\n#### ",  # H4 headers
            "\n\n",  # Paragraphs
            "\n",  # Lines
            ". ",  # Sentences
            " ",  # Words
            "",  # Characters
        ]

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """Split text recursively by trying separators in order"""
        metadata = metadata or {}
        chunks = []

        # Start recursive splitting
        splits = self._split_text(text, self.separators)

        # Merge splits into chunks of appropriate size
        current_chunk = []
        current_tokens = 0

        for split in splits:
            split_tokens = count_tokens(split)

            # If adding this split exceeds chunk_size, finalize current chunk
            if current_tokens + split_tokens > self.chunk_size and current_chunk:
                chunk_text = "".join(current_chunk)
                chunks.append(self._create_chunk(chunk_text, len(chunks), metadata))

                # Keep overlap from previous chunk
                overlap_text = chunk_text[-self.chunk_overlap * 4 :]  # Rough char estimate
                current_chunk = [overlap_text, split]
                current_tokens = count_tokens(overlap_text) + split_tokens
            else:
                current_chunk.append(split)
                current_tokens += split_tokens

        # Add final chunk
        if current_chunk:
            chunk_text = "".join(current_chunk)
            chunks.append(self._create_chunk(chunk_text, len(chunks), metadata))

        return chunks

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text by separators"""
        if not separators:
            return [text]

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            # Base case: split into characters
            return list(text)

        # Split by current separator
        splits = text.split(separator)

        # Recursively split large chunks
        final_splits = []
        for i, split in enumerate(splits):
            # Re-add separator except for last split
            if i < len(splits) - 1:
                split += separator

            # If split is still too large, recurse
            if count_tokens(split) > self.chunk_size:
                final_splits.extend(self._split_text(split, remaining_separators))
            else:
                final_splits.append(split)

        return final_splits

    def _create_chunk(self, text: str, index: int, metadata: dict) -> Chunk:
        """Create a Chunk object"""
        source_path = metadata.get("source_path", "unknown")
        chunk_id = f"{source_path}:chunk_{index}"

        return Chunk(
            text=text,
            chunk_id=chunk_id,
            source_path=source_path,
            chunk_index=index,
            metadata=metadata,
        )


class SlidingWindowChunker(Chunker):
    """
    Simple sliding window chunker with fixed overlap

    Baseline approach for comparison.
    """

    def __init__(self, window_size: int = 500, overlap: int = 50):
        """
        Initialize sliding window chunker

        Args:
            window_size: Size of each window in tokens
            overlap: Overlap between windows in tokens
        """
        self.window_size = window_size
        self.overlap = overlap

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """Split text into overlapping windows"""
        metadata = metadata or {}
        chunks = []

        # Rough conversion: tokens to characters (1 token ≈ 4 chars)
        window_chars = self.window_size * 4
        overlap_chars = self.overlap * 4

        start = 0
        index = 0

        while start < len(text):
            end = start + window_chars
            chunk_text = text[start:end]

            if chunk_text.strip():  # Skip empty chunks
                chunks.append(self._create_chunk(chunk_text, index, metadata, start, end))
                index += 1

            # Move window forward
            start += window_chars - overlap_chars

            # Prevent infinite loop
            if window_chars <= overlap_chars:
                break

        return chunks

    def _create_chunk(
        self, text: str, index: int, metadata: dict, start: int, end: int
    ) -> Chunk:
        """Create a Chunk object"""
        source_path = metadata.get("source_path", "unknown")
        chunk_id = f"{source_path}:chunk_{index}"

        return Chunk(
            text=text,
            chunk_id=chunk_id,
            source_path=source_path,
            chunk_index=index,
            metadata=metadata,
            start_char=start,
            end_char=end,
        )


class SemanticChunker(Chunker):
    """
    Semantic chunker using embedding similarity

    NOTE: This requires embeddings and will be implemented after
    the embeddings module is ready. Placeholder for now.
    """

    def __init__(
        self,
        min_chunk_size: int = 100,
        max_chunk_size: int = 800,
        similarity_threshold: float = 0.7,
    ):
        """
        Initialize semantic chunker

        Args:
            min_chunk_size: Minimum chunk size in tokens
            max_chunk_size: Maximum chunk size in tokens
            similarity_threshold: Threshold for considering sentences similar
        """
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.similarity_threshold = similarity_threshold

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """
        Split text based on semantic similarity between sentences

        TODO: Implement after embeddings module is ready
        For now, falls back to recursive chunking
        """
        # Placeholder: use recursive chunker
        fallback = RecursiveChunker(
            chunk_size=self.max_chunk_size, chunk_overlap=self.min_chunk_size // 4
        )
        return fallback.chunk(text, metadata)


def get_chunker(strategy: str, config: dict) -> Chunker:
    """
    Factory function to get chunker by strategy name

    Args:
        strategy: One of 'recursive', 'sliding_window', 'semantic'
        config: Configuration dict for the chunker

    Returns:
        Chunker instance
    """
    if strategy == "recursive":
        return RecursiveChunker(
            chunk_size=config.get("chunk_size", 500),
            chunk_overlap=config.get("chunk_overlap", 50),
            separators=config.get("separators"),
        )
    elif strategy == "sliding_window":
        return SlidingWindowChunker(
            window_size=config.get("window_size", 500), overlap=config.get("overlap", 50)
        )
    elif strategy == "semantic":
        return SemanticChunker(
            min_chunk_size=config.get("min_chunk_size", 100),
            max_chunk_size=config.get("max_chunk_size", 800),
            similarity_threshold=config.get("similarity_threshold", 0.7),
        )
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")


def main():
    """Test chunking strategies"""
    sample_text = """# Introduction to RAG

Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation.

## How RAG Works

RAG systems work in two main steps:

1. Retrieval: Find relevant documents from a knowledge base
2. Generation: Use those documents to generate a response

### Dense Retrieval

Dense retrieval uses embeddings to find semantically similar content.

### Sparse Retrieval

Sparse retrieval uses keyword matching like BM25.

## Benefits

RAG provides several advantages over pure language models:
- Access to up-to-date information
- Reduced hallucinations
- Transparent sources
"""

    print("Testing chunking strategies\n")
    print("=" * 80)

    # Test recursive chunker
    print("\n1. Recursive Chunker (chunk_size=200, overlap=20)")
    print("-" * 80)
    recursive = RecursiveChunker(chunk_size=200, chunk_overlap=20)
    chunks = recursive.chunk(sample_text, {"source_path": "test.md"})

    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i + 1} ({len(chunk)} tokens):")
        print(chunk.text[:150] + ("..." if len(chunk.text) > 150 else ""))

    # Test sliding window
    print("\n\n2. Sliding Window Chunker (window=200, overlap=20)")
    print("-" * 80)
    sliding = SlidingWindowChunker(window_size=200, overlap=20)
    chunks = sliding.chunk(sample_text, {"source_path": "test.md"})

    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i + 1} ({len(chunk)} tokens):")
        print(chunk.text[:150] + ("..." if len(chunk.text) > 150 else ""))


if __name__ == "__main__":
    main()
