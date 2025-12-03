"""FAISS vector database for efficient similarity search."""

import json
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

from ..config import get_settings
from ..data.chunker import Chunk


class FAISSVectorStore:
    """Vector store using FAISS for efficient similarity search."""

    def __init__(
        self,
        embedding_dim: int,
        index_type: str = "flat",
        metric: str = "cosine",
    ):
        """Initialize the FAISS vector store.

        Args:
            embedding_dim: Dimension of the embeddings.
            index_type: Type of FAISS index ('flat', 'ivf', 'hnsw').
            metric: Distance metric ('cosine', 'l2', 'ip').
        """
        if faiss is None:
            raise ImportError("FAISS is required. Install with: pip install faiss-cpu")

        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.metric = metric

        # Initialize index
        self.index = self._create_index()

        # Metadata storage
        self.id_to_index: Dict[str, int] = {}
        self.index_to_id: Dict[int, str] = {}
        self.metadata: Dict[str, Dict[str, Any]] = {}
        self.documents: Dict[str, str] = {}  # id -> content

        self._current_index = 0

    def _create_index(self) -> "faiss.Index":
        """Create a FAISS index based on configuration.

        Returns:
            FAISS index instance.
        """
        if self.metric == "cosine" or self.metric == "ip":
            # Inner product (for normalized vectors, this is cosine similarity)
            if self.index_type == "flat":
                index = faiss.IndexFlatIP(self.embedding_dim)
            elif self.index_type == "ivf":
                quantizer = faiss.IndexFlatIP(self.embedding_dim)
                index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, 100)
            elif self.index_type == "hnsw":
                index = faiss.IndexHNSWFlat(self.embedding_dim, 32)
            else:
                index = faiss.IndexFlatIP(self.embedding_dim)
        else:
            # L2 distance
            if self.index_type == "flat":
                index = faiss.IndexFlatL2(self.embedding_dim)
            elif self.index_type == "ivf":
                quantizer = faiss.IndexFlatL2(self.embedding_dim)
                index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, 100)
            elif self.index_type == "hnsw":
                index = faiss.IndexHNSWFlat(self.embedding_dim, 32)
            else:
                index = faiss.IndexFlatL2(self.embedding_dim)

        return index

    def add(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Add documents with embeddings to the index.

        Args:
            ids: List of document IDs.
            embeddings: Numpy array of embeddings (n_docs, embedding_dim).
            documents: List of document contents.
            metadatas: Optional list of metadata dictionaries.
        """
        if len(ids) != len(embeddings) or len(ids) != len(documents):
            raise ValueError("ids, embeddings, and documents must have same length")

        if metadatas is None:
            metadatas = [{}] * len(ids)

        # Ensure embeddings are float32 and contiguous
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))

        # Add to FAISS index
        self.index.add(embeddings)

        # Store mappings and metadata
        for i, (doc_id, doc, meta) in enumerate(zip(ids, documents, metadatas)):
            idx = self._current_index + i
            self.id_to_index[doc_id] = idx
            self.index_to_id[idx] = doc_id
            self.metadata[doc_id] = meta
            self.documents[doc_id] = doc

        self._current_index += len(ids)

    def add_chunks(
        self,
        chunks: List[Chunk],
        embeddings: np.ndarray,
    ) -> None:
        """Add chunks with embeddings to the index.

        Args:
            chunks: List of Chunk objects.
            embeddings: Numpy array of embeddings (n_chunks, embedding_dim).
        """
        ids = [chunk.id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        self.add(ids, embeddings, documents, metadatas)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_fn: Optional[callable] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar documents.

        Args:
            query_embedding: Query embedding (embedding_dim,) or (1, embedding_dim).
            top_k: Number of results to return.
            filter_fn: Optional function to filter results by metadata.

        Returns:
            List of dictionaries with 'id', 'content', 'score', and 'metadata'.
        """
        if self.index.ntotal == 0:
            return []

        # Ensure query is 2D and float32
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = np.ascontiguousarray(query_embedding.astype(np.float32))

        # Search with extra results if filtering
        search_k = top_k * 3 if filter_fn else top_k
        search_k = min(search_k, self.index.ntotal)

        distances, indices = self.index.search(query_embedding, search_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # Invalid index
                continue

            doc_id = self.index_to_id.get(idx)
            if doc_id is None:
                continue

            meta = self.metadata.get(doc_id, {})

            # Apply filter if provided
            if filter_fn and not filter_fn(meta):
                continue

            result = {
                "id": doc_id,
                "content": self.documents.get(doc_id, ""),
                "score": float(dist),  # Higher is more similar for IP
                "metadata": meta,
            }
            results.append(result)

            if len(results) >= top_k:
                break

        return results

    def search_with_scores(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[Tuple[str, str, float, Dict[str, Any]]]:
        """Search and return results as tuples.

        Args:
            query_embedding: Query embedding.
            top_k: Number of results.

        Returns:
            List of (id, content, score, metadata) tuples.
        """
        results = self.search(query_embedding, top_k)
        return [
            (r["id"], r["content"], r["score"], r["metadata"])
            for r in results
        ]

    def get_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get a document by its ID.

        Args:
            doc_id: Document ID.

        Returns:
            Document dictionary or None if not found.
        """
        if doc_id not in self.id_to_index:
            return None

        return {
            "id": doc_id,
            "content": self.documents.get(doc_id, ""),
            "metadata": self.metadata.get(doc_id, {}),
        }

    def delete(self, ids: List[str]) -> None:
        """Delete documents by their IDs.

        Note: FAISS doesn't support efficient deletion.
        This marks them as deleted but doesn't remove from index.

        Args:
            ids: List of document IDs to delete.
        """
        for doc_id in ids:
            if doc_id in self.id_to_index:
                idx = self.id_to_index[doc_id]
                del self.id_to_index[doc_id]
                del self.index_to_id[idx]
                del self.metadata[doc_id]
                del self.documents[doc_id]

    def save(self, directory: Path) -> None:
        """Save the index and metadata to disk.

        Args:
            directory: Directory to save files.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(directory / "index.faiss"))

        # Save metadata
        metadata_dict = {
            "id_to_index": self.id_to_index,
            "index_to_id": {int(k): v for k, v in self.index_to_id.items()},
            "metadata": self.metadata,
            "documents": self.documents,
            "current_index": self._current_index,
            "embedding_dim": self.embedding_dim,
            "index_type": self.index_type,
            "metric": self.metric,
        }

        with open(directory / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata_dict, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: Path) -> "FAISSVectorStore":
        """Load index and metadata from disk.

        Args:
            directory: Directory containing saved files.

        Returns:
            Loaded FAISSVectorStore instance.
        """
        directory = Path(directory)

        # Load metadata first to get configuration
        with open(directory / "metadata.json", "r", encoding="utf-8") as f:
            metadata_dict = json.load(f)

        # Create instance with saved configuration
        store = cls(
            embedding_dim=metadata_dict["embedding_dim"],
            index_type=metadata_dict["index_type"],
            metric=metadata_dict["metric"],
        )

        # Load FAISS index
        store.index = faiss.read_index(str(directory / "index.faiss"))

        # Restore metadata
        store.id_to_index = metadata_dict["id_to_index"]
        store.index_to_id = {int(k): v for k, v in metadata_dict["index_to_id"].items()}
        store.metadata = metadata_dict["metadata"]
        store.documents = metadata_dict["documents"]
        store._current_index = metadata_dict["current_index"]

        return store

    def __len__(self) -> int:
        """Return number of documents in the index."""
        return len(self.id_to_index)

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store.

        Returns:
            Dictionary with store statistics.
        """
        return {
            "total_documents": len(self),
            "index_total": self.index.ntotal,
            "embedding_dim": self.embedding_dim,
            "index_type": self.index_type,
            "metric": self.metric,
        }
