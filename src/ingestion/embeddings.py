"""
Embedding Generation for RAG

Supports multiple embedding providers:
- OpenAI (text-embedding-3-large)
- Sentence Transformers (open-weight models like bge-large)
"""

from abc import ABC, abstractmethod
from typing import List, Optional
import os


class EmbeddingProvider(ABC):
    """Base class for embedding providers"""

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors (each is a list of floats)
        """
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a single query

        Some models use different prompts for queries vs documents

        Args:
            query: Query text to embed

        Returns:
            Embedding vector
        """
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the dimension of the embeddings"""
        pass


class OpenAIEmbeddings(EmbeddingProvider):
    """OpenAI embeddings (text-embedding-3-large, text-embedding-3-small, etc.)"""

    def __init__(
        self,
        model: str = "text-embedding-3-large",
        dimensions: Optional[int] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initialize OpenAI embeddings

        Args:
            model: OpenAI model name
            dimensions: Optional dimension reduction (only for text-embedding-3-*)
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("OpenAI package not installed. Run: pip install openai")

        self.model = model
        self._dimensions = dimensions
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

        # Set default dimensions based on model
        if self._dimensions is None:
            if "text-embedding-3-large" in model:
                self._dimensions = 3072
            elif "text-embedding-3-small" in model:
                self._dimensions = 1536
            elif "text-embedding-ada-002" in model:
                self._dimensions = 1536

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        # OpenAI API supports batch embedding
        kwargs = {"input": texts, "model": self.model}

        # Only add dimensions for models that support it
        if "text-embedding-3" in self.model and self._dimensions:
            kwargs["dimensions"] = self._dimensions

        response = self.client.embeddings.create(**kwargs)

        return [item.embedding for item in response.data]

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query"""
        # For OpenAI, query and document embeddings use same method
        return self.embed_texts([query])[0]

    @property
    def dimension(self) -> int:
        """Return embedding dimension"""
        if self._dimensions is None:
            raise ValueError("Embedding dimension not set")
        return self._dimensions


class SentenceTransformerEmbeddings(EmbeddingProvider):
    """
    Embeddings using sentence-transformers (HuggingFace)

    Supports open-weight models like:
    - BAAI/bge-large-en-v1.5
    - BAAI/bge-base-en-v1.5
    - thenlper/gte-large
    - sentence-transformers/all-MiniLM-L6-v2
    """

    def __init__(self, model: str = "BAAI/bge-large-en-v1.5", device: Optional[str] = None):
        """
        Initialize SentenceTransformer embeddings

        Args:
            model: HuggingFace model name
            device: Device to run on ('cuda', 'cpu', or None for auto)
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. Run: pip install sentence-transformers"
            )

        self.model_name = model
        self.model = SentenceTransformer(model, device=device)
        self._dimension = self.model.get_sentence_embedding_dimension()

        # Some models like BGE use special query instructions
        self.use_query_instruction = "bge" in model.lower()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts (documents)"""
        # BGE models work best with instruction for passages
        if self.use_query_instruction:
            # For documents, no instruction needed
            pass

        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query"""
        # BGE models use special instruction for queries
        if self.use_query_instruction:
            query = f"Represent this sentence for searching relevant passages: {query}"

        embedding = self.model.encode(query, convert_to_numpy=True)

        return embedding.tolist()

    @property
    def dimension(self) -> int:
        """Return embedding dimension"""
        return self._dimension


def get_embedding_provider(provider: str, config: dict) -> EmbeddingProvider:
    """
    Factory function to get embedding provider by name

    Args:
        provider: One of 'openai', 'sentence_transformers'
        config: Configuration dict for the provider

    Returns:
        EmbeddingProvider instance
    """
    if provider == "openai":
        return OpenAIEmbeddings(
            model=config.get("model", "text-embedding-3-large"),
            dimensions=config.get("dimensions"),
            api_key=config.get("api_key"),
        )
    elif provider == "sentence_transformers":
        return SentenceTransformerEmbeddings(
            model=config.get("model", "BAAI/bge-large-en-v1.5"),
            device=config.get("device"),
        )
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")


def main():
    """Test embedding providers"""
    import numpy as np

    sample_texts = [
        "Retrieval-Augmented Generation combines retrieval with generation.",
        "RAG systems use vector databases to find relevant documents.",
        "Embedding models convert text into numerical vectors.",
    ]

    query = "What is RAG?"

    print("Testing Embedding Providers\n")
    print("=" * 80)

    # Test OpenAI embeddings
    print("\n1. OpenAI Embeddings (text-embedding-3-large)")
    print("-" * 80)
    try:
        openai_emb = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=256)

        doc_embeddings = openai_emb.embed_texts(sample_texts)
        query_embedding = openai_emb.embed_query(query)

        print(f"Dimension: {openai_emb.dimension}")
        print(f"Document embeddings shape: {len(doc_embeddings)} x {len(doc_embeddings[0])}")
        print(f"Query embedding shape: {len(query_embedding)}")

        # Compute similarities
        query_np = np.array(query_embedding)
        for i, doc_emb in enumerate(doc_embeddings):
            doc_np = np.array(doc_emb)
            similarity = np.dot(query_np, doc_np) / (
                np.linalg.norm(query_np) * np.linalg.norm(doc_np)
            )
            print(f"Similarity with doc {i + 1}: {similarity:.3f}")

    except Exception as e:
        print(f"Error: {e}")

    # Test Sentence Transformers (if installed)
    print("\n\n2. Sentence Transformers (bge-base-en-v1.5)")
    print("-" * 80)
    try:
        st_emb = SentenceTransformerEmbeddings(model="BAAI/bge-base-en-v1.5")

        doc_embeddings = st_emb.embed_texts(sample_texts)
        query_embedding = st_emb.embed_query(query)

        print(f"Dimension: {st_emb.dimension}")
        print(f"Document embeddings shape: {len(doc_embeddings)} x {len(doc_embeddings[0])}")
        print(f"Query embedding shape: {len(query_embedding)}")

        # Compute similarities
        query_np = np.array(query_embedding)
        for i, doc_emb in enumerate(doc_embeddings):
            doc_np = np.array(doc_emb)
            similarity = np.dot(query_np, doc_np) / (
                np.linalg.norm(query_np) * np.linalg.norm(doc_np)
            )
            print(f"Similarity with doc {i + 1}: {similarity:.3f}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
