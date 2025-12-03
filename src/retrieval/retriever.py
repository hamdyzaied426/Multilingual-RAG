"""Core retrieval functionality for the RAG system."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np

from ..config import get_settings
from ..embeddings.embedder import MultilingualEmbedder
from ..vectorstore.faiss_store import FAISSVectorStore
from ..data.chunker import Chunk


@dataclass
class RetrievalResult:
    """Result from a retrieval operation."""

    id: str
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
        }


class Retriever:
    """Retriever for finding relevant documents from the vector store."""

    def __init__(
        self,
        embedder: Optional[MultilingualEmbedder] = None,
        vector_store: Optional[FAISSVectorStore] = None,
        default_top_k: Optional[int] = None,
    ):
        """Initialize the retriever.

        Args:
            embedder: Embedder for generating query embeddings.
            vector_store: Vector store for similarity search.
            default_top_k: Default number of results to return.
        """
        settings = get_settings()

        self.embedder = embedder or MultilingualEmbedder()
        self.vector_store = vector_store
        self.default_top_k = default_top_k or settings.default_top_k

        # Initialize vector store if not provided
        if self.vector_store is None:
            self.vector_store = FAISSVectorStore(
                embedding_dim=self.embedder.embedding_dimension
            )

    def index_chunks(
        self,
        chunks: List[Chunk],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> None:
        """Index chunks into the vector store.

        Args:
            chunks: List of chunks to index.
            batch_size: Batch size for embedding generation.
            show_progress: Whether to show progress bar.
        """
        if not chunks:
            return

        # Generate embeddings
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedder.embed_documents(
            texts,
            batch_size=batch_size,
            show_progress=show_progress,
        )

        # Add to vector store
        self.vector_store.add_chunks(chunks, embeddings)

    def index_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> None:
        """Index documents directly (without chunking).

        Args:
            documents: List of document dictionaries with 'id', 'content', and optional 'metadata'.
            batch_size: Batch size for embedding generation.
            show_progress: Whether to show progress bar.
        """
        if not documents:
            return

        ids = [doc["id"] for doc in documents]
        contents = [doc["content"] for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]

        # Generate embeddings
        embeddings = self.embedder.embed_documents(
            contents,
            batch_size=batch_size,
            show_progress=show_progress,
        )

        # Add to vector store
        self.vector_store.add(ids, embeddings, contents, metadatas)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_fn: Optional[callable] = None,
        min_score: Optional[float] = None,
    ) -> List[RetrievalResult]:
        """Retrieve relevant documents for a query.

        Args:
            query: Query string.
            top_k: Number of results to return. Uses default if None.
            filter_fn: Optional function to filter results by metadata.
            min_score: Minimum score threshold for results.

        Returns:
            List of RetrievalResult objects.
        """
        top_k = top_k or self.default_top_k

        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)

        # Search vector store
        results = self.vector_store.search(
            query_embedding,
            top_k=top_k,
            filter_fn=filter_fn,
        )

        # Convert to RetrievalResult objects
        retrieval_results = []
        for result in results:
            # Apply minimum score filter
            if min_score is not None and result["score"] < min_score:
                continue

            retrieval_results.append(
                RetrievalResult(
                    id=result["id"],
                    content=result["content"],
                    score=result["score"],
                    metadata=result["metadata"],
                )
            )

        return retrieval_results

    def retrieve_with_scores(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[tuple]:
        """Retrieve and return results with scores.

        Args:
            query: Query string.
            top_k: Number of results.

        Returns:
            List of (content, score) tuples.
        """
        results = self.retrieve(query, top_k)
        return [(r.content, r.score) for r in results]

    def batch_retrieve(
        self,
        queries: List[str],
        top_k: Optional[int] = None,
    ) -> List[List[RetrievalResult]]:
        """Retrieve for multiple queries.

        Args:
            queries: List of query strings.
            top_k: Number of results per query.

        Returns:
            List of result lists, one per query.
        """
        return [self.retrieve(query, top_k) for query in queries]

    def save(self, directory: Path) -> None:
        """Save the retriever's vector store to disk.

        Args:
            directory: Directory to save to.
        """
        self.vector_store.save(directory)

    def load(self, directory: Path) -> None:
        """Load the retriever's vector store from disk.

        Args:
            directory: Directory to load from.
        """
        self.vector_store = FAISSVectorStore.load(directory)

    def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics.

        Returns:
            Dictionary with retriever statistics.
        """
        return {
            "vector_store": self.vector_store.get_stats() if self.vector_store else {},
            "embedder": self.embedder.get_model_info(),
            "default_top_k": self.default_top_k,
        }


def create_retriever_from_chunks(
    chunks: List[Chunk],
    embedder: Optional[MultilingualEmbedder] = None,
    batch_size: int = 32,
    show_progress: bool = True,
) -> Retriever:
    """Create and initialize a retriever from chunks.

    Args:
        chunks: List of chunks to index.
        embedder: Optional embedder to use.
        batch_size: Batch size for embedding generation.
        show_progress: Whether to show progress bar.

    Returns:
        Initialized Retriever instance.
    """
    retriever = Retriever(embedder=embedder)
    retriever.index_chunks(chunks, batch_size=batch_size, show_progress=show_progress)
    return retriever
