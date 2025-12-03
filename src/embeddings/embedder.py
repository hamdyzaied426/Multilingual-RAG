"""Multilingual embeddings using Sentence Transformers."""

from typing import List, Union, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import get_settings


class MultilingualEmbedder:
    """Multilingual text embedder using Sentence Transformers."""

    def __init__(self, model_name: Optional[str] = None):
        """Initialize the embedder.

        Args:
            model_name: Name of the Sentence Transformer model to use.
                       If None, uses the model from settings.
        """
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model."""
        return self.model.get_sentence_embedding_dimension()

    def embed(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Generate embeddings for texts.

        Args:
            texts: Single text or list of texts to embed.
            normalize: Whether to L2-normalize embeddings (for cosine similarity).
            batch_size: Batch size for encoding.
            show_progress: Whether to show progress bar.

        Returns:
            Numpy array of embeddings with shape (n_texts, embedding_dim).
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )

        return embeddings

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Generate embedding for a single query.

        Args:
            query: Query text to embed.
            normalize: Whether to L2-normalize the embedding.

        Returns:
            Numpy array of shape (embedding_dim,).
        """
        embedding = self.embed([query], normalize=normalize)
        return embedding[0]

    def embed_documents(
        self,
        documents: List[str],
        normalize: bool = True,
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Generate embeddings for multiple documents.

        Args:
            documents: List of document texts to embed.
            normalize: Whether to L2-normalize embeddings.
            batch_size: Batch size for encoding.
            show_progress: Whether to show progress bar.

        Returns:
            Numpy array of embeddings with shape (n_docs, embedding_dim).
        """
        return self.embed(
            documents,
            normalize=normalize,
            batch_size=batch_size,
            show_progress=show_progress,
        )

    def compute_similarity(
        self,
        query_embedding: np.ndarray,
        document_embeddings: np.ndarray,
    ) -> np.ndarray:
        """Compute cosine similarity between query and documents.

        Args:
            query_embedding: Query embedding of shape (embedding_dim,).
            document_embeddings: Document embeddings of shape (n_docs, embedding_dim).

        Returns:
            Array of similarity scores with shape (n_docs,).
        """
        # Ensure query is 2D for matrix multiplication
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        # Cosine similarity (assuming normalized embeddings)
        similarities = np.dot(document_embeddings, query_embedding.T).squeeze()

        return similarities

    def get_model_info(self) -> dict:
        """Get information about the loaded model.

        Returns:
            Dictionary with model information.
        """
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "max_seq_length": self.model.max_seq_length,
        }
