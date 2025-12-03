"""Caching strategies for the RAG system."""

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from collections import OrderedDict

from cachetools import TTLCache, LRUCache

from ..config import get_settings


@dataclass
class CacheConfig:
    """Configuration for caching."""

    max_size: int = 1000
    ttl: int = 3600  # seconds
    enable_response_cache: bool = True
    enable_embedding_cache: bool = True
    enable_query_cache: bool = True


@dataclass
class CacheStats:
    """Statistics for cache usage."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate."""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": self.hit_rate,
        }


class CacheManager:
    """Manager for various caching strategies."""

    def __init__(self, config: Optional[CacheConfig] = None):
        """Initialize the cache manager.

        Args:
            config: Cache configuration. Uses defaults if None.
        """
        settings = get_settings()
        self.config = config or CacheConfig(
            max_size=settings.max_cache_size,
            ttl=settings.cache_ttl,
        )

        # Initialize caches
        self._response_cache: TTLCache = TTLCache(
            maxsize=self.config.max_size,
            ttl=self.config.ttl,
        )
        self._embedding_cache: LRUCache = LRUCache(
            maxsize=self.config.max_size * 2,  # Embeddings are smaller
        )
        self._query_cache: TTLCache = TTLCache(
            maxsize=self.config.max_size,
            ttl=self.config.ttl,
        )

        # Statistics
        self._stats = {
            "response": CacheStats(),
            "embedding": CacheStats(),
            "query": CacheStats(),
        }

    def _hash_key(self, key: str) -> str:
        """Create a hash key for cache lookup.

        Args:
            key: Original key string.

        Returns:
            Hashed key string.
        """
        return hashlib.md5(key.encode()).hexdigest()

    # Response cache methods
    def get_response(self, query: str) -> Optional[Dict[str, Any]]:
        """Get a cached response.

        Args:
            query: Query string.

        Returns:
            Cached response dict or None.
        """
        if not self.config.enable_response_cache:
            return None

        key = self._hash_key(query.lower().strip())
        result = self._response_cache.get(key)

        if result is not None:
            self._stats["response"].hits += 1
        else:
            self._stats["response"].misses += 1

        return result

    def set_response(self, query: str, response: Dict[str, Any]) -> None:
        """Cache a response.

        Args:
            query: Query string.
            response: Response dictionary to cache.
        """
        if not self.config.enable_response_cache:
            return

        key = self._hash_key(query.lower().strip())
        self._response_cache[key] = response

    def invalidate_response(self, query: str) -> bool:
        """Invalidate a cached response.

        Args:
            query: Query string.

        Returns:
            True if item was invalidated, False if not found.
        """
        key = self._hash_key(query.lower().strip())
        if key in self._response_cache:
            del self._response_cache[key]
            return True
        return False

    # Embedding cache methods
    def get_embedding(self, text: str) -> Optional[Any]:
        """Get a cached embedding.

        Args:
            text: Text that was embedded.

        Returns:
            Cached embedding or None.
        """
        if not self.config.enable_embedding_cache:
            return None

        key = self._hash_key(text)
        result = self._embedding_cache.get(key)

        if result is not None:
            self._stats["embedding"].hits += 1
        else:
            self._stats["embedding"].misses += 1

        return result

    def set_embedding(self, text: str, embedding: Any) -> None:
        """Cache an embedding.

        Args:
            text: Text that was embedded.
            embedding: Embedding array to cache.
        """
        if not self.config.enable_embedding_cache:
            return

        key = self._hash_key(text)
        self._embedding_cache[key] = embedding

    def get_embeddings_batch(self, texts: List[str]) -> Dict[str, Any]:
        """Get multiple embeddings from cache.

        Args:
            texts: List of texts.

        Returns:
            Dictionary mapping texts to embeddings (for found items).
        """
        results = {}
        for text in texts:
            emb = self.get_embedding(text)
            if emb is not None:
                results[text] = emb
        return results

    def set_embeddings_batch(self, embeddings: Dict[str, Any]) -> None:
        """Cache multiple embeddings.

        Args:
            embeddings: Dictionary mapping texts to embeddings.
        """
        for text, emb in embeddings.items():
            self.set_embedding(text, emb)

    # Query cache methods (for processed queries)
    def get_processed_query(self, query: str) -> Optional[Dict[str, Any]]:
        """Get a cached processed query.

        Args:
            query: Raw query string.

        Returns:
            Cached processed query or None.
        """
        if not self.config.enable_query_cache:
            return None

        key = self._hash_key(query)
        result = self._query_cache.get(key)

        if result is not None:
            self._stats["query"].hits += 1
        else:
            self._stats["query"].misses += 1

        return result

    def set_processed_query(self, query: str, processed: Dict[str, Any]) -> None:
        """Cache a processed query.

        Args:
            query: Raw query string.
            processed: Processed query data.
        """
        if not self.config.enable_query_cache:
            return

        key = self._hash_key(query)
        self._query_cache[key] = processed

    # Cache management methods
    def clear(self) -> None:
        """Clear all caches."""
        self._response_cache.clear()
        self._embedding_cache.clear()
        self._query_cache.clear()

    def clear_responses(self) -> None:
        """Clear only the response cache."""
        self._response_cache.clear()

    def clear_embeddings(self) -> None:
        """Clear only the embedding cache."""
        self._embedding_cache.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics.

        Returns:
            Dictionary with cache statistics.
        """
        return {
            "response_cache": {
                "size": len(self._response_cache),
                "max_size": self.config.max_size,
                "stats": self._stats["response"].to_dict(),
            },
            "embedding_cache": {
                "size": len(self._embedding_cache),
                "max_size": self.config.max_size * 2,
                "stats": self._stats["embedding"].to_dict(),
            },
            "query_cache": {
                "size": len(self._query_cache),
                "max_size": self.config.max_size,
                "stats": self._stats["query"].to_dict(),
            },
            "config": {
                "ttl": self.config.ttl,
                "max_size": self.config.max_size,
            },
        }

    def get_size(self) -> Dict[str, int]:
        """Get current size of each cache.

        Returns:
            Dictionary with cache sizes.
        """
        return {
            "response": len(self._response_cache),
            "embedding": len(self._embedding_cache),
            "query": len(self._query_cache),
            "total": (
                len(self._response_cache)
                + len(self._embedding_cache)
                + len(self._query_cache)
            ),
        }


class SemanticCache:
    """Cache that uses semantic similarity for key matching."""

    def __init__(
        self,
        embedder: Any,
        similarity_threshold: float = 0.95,
        max_size: int = 1000,
    ):
        """Initialize semantic cache.

        Args:
            embedder: Embedder instance for generating embeddings.
            similarity_threshold: Minimum similarity for cache hit.
            max_size: Maximum cache size.
        """
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.max_size = max_size

        self._cache: OrderedDict = OrderedDict()
        self._embeddings: Dict[str, Any] = {}

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        """Get semantically similar cached item.

        Args:
            query: Query string.

        Returns:
            Cached item if similar match found, None otherwise.
        """
        if not self._cache:
            return None

        # Generate query embedding
        query_emb = self.embedder.embed_query(query)

        # Find most similar cached item
        best_match = None
        best_similarity = 0.0

        for key, emb in self._embeddings.items():
            similarity = float(self.embedder.compute_similarity(query_emb, emb.reshape(1, -1)))
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = key

        if best_similarity >= self.similarity_threshold:
            return self._cache.get(best_match)

        return None

    def set(self, query: str, value: Dict[str, Any]) -> None:
        """Set a cache item.

        Args:
            query: Query string.
            value: Value to cache.
        """
        # Enforce size limit
        while len(self._cache) >= self.max_size:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
            del self._embeddings[oldest_key]

        # Add new item
        self._cache[query] = value
        self._embeddings[query] = self.embedder.embed_query(query)

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()
        self._embeddings.clear()
