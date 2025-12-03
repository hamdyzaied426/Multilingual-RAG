"""Reranking and relevance scoring for retrieval results."""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
import numpy as np

from .retriever import RetrievalResult


class RerankerType(str, Enum):
    """Available reranker types."""

    CROSS_ENCODER = "cross_encoder"
    BM25 = "bm25"
    HYBRID = "hybrid"
    NONE = "none"


@dataclass
class RerankerConfig:
    """Configuration for reranking."""

    reranker_type: RerankerType = RerankerType.NONE
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    bm25_weight: float = 0.3
    semantic_weight: float = 0.7
    top_k_rerank: int = 20  # Number of candidates to rerank


class Reranker:
    """Reranker for improving retrieval results."""

    def __init__(self, config: Optional[RerankerConfig] = None):
        """Initialize the reranker.

        Args:
            config: Reranker configuration. Uses defaults if None.
        """
        self.config = config or RerankerConfig()
        self._cross_encoder = None
        self._bm25_model = None

    @property
    def cross_encoder(self):
        """Lazy load cross-encoder model."""
        if self._cross_encoder is None and self.config.reranker_type in [
            RerankerType.CROSS_ENCODER,
            RerankerType.HYBRID,
        ]:
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder(self.config.cross_encoder_model)
        return self._cross_encoder

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Rerank retrieval results.

        Args:
            query: The query string.
            results: List of retrieval results to rerank.
            top_k: Number of top results to return after reranking.

        Returns:
            Reranked list of results.
        """
        if not results or self.config.reranker_type == RerankerType.NONE:
            return results[:top_k] if top_k else results

        if self.config.reranker_type == RerankerType.CROSS_ENCODER:
            return self._cross_encoder_rerank(query, results, top_k)
        elif self.config.reranker_type == RerankerType.BM25:
            return self._bm25_rerank(query, results, top_k)
        elif self.config.reranker_type == RerankerType.HYBRID:
            return self._hybrid_rerank(query, results, top_k)
        else:
            return results[:top_k] if top_k else results

    def _cross_encoder_rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Rerank using cross-encoder model.

        Args:
            query: Query string.
            results: Results to rerank.
            top_k: Number of results to return.

        Returns:
            Reranked results.
        """
        if not self.cross_encoder:
            return results[:top_k] if top_k else results

        # Limit candidates for efficiency
        candidates = results[: self.config.top_k_rerank]

        # Create query-document pairs
        pairs = [(query, r.content) for r in candidates]

        # Get cross-encoder scores
        scores = self.cross_encoder.predict(pairs)

        # Create new results with updated scores
        reranked = []
        for result, score in zip(candidates, scores):
            new_result = RetrievalResult(
                id=result.id,
                content=result.content,
                score=float(score),
                metadata={
                    **result.metadata,
                    "original_score": result.score,
                    "reranker": "cross_encoder",
                },
            )
            reranked.append(new_result)

        # Sort by new scores (descending)
        reranked.sort(key=lambda x: x.score, reverse=True)

        return reranked[:top_k] if top_k else reranked

    def _bm25_rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Rerank using BM25 scoring.

        Args:
            query: Query string.
            results: Results to rerank.
            top_k: Number of results to return.

        Returns:
            Reranked results.
        """
        # Simple BM25-like scoring
        query_terms = set(query.lower().split())

        reranked = []
        for result in results:
            doc_terms = result.content.lower().split()
            doc_term_set = set(doc_terms)

            # Calculate term overlap
            overlap = len(query_terms & doc_term_set)
            tf_score = overlap / (len(doc_terms) + 1)  # Term frequency normalized

            # Combine with original score
            bm25_score = tf_score
            combined_score = (
                self.config.bm25_weight * bm25_score
                + self.config.semantic_weight * result.score
            )

            new_result = RetrievalResult(
                id=result.id,
                content=result.content,
                score=combined_score,
                metadata={
                    **result.metadata,
                    "original_score": result.score,
                    "bm25_score": bm25_score,
                    "reranker": "bm25",
                },
            )
            reranked.append(new_result)

        # Sort by combined score
        reranked.sort(key=lambda x: x.score, reverse=True)

        return reranked[:top_k] if top_k else reranked

    def _hybrid_rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Rerank using hybrid approach (cross-encoder + BM25).

        Args:
            query: Query string.
            results: Results to rerank.
            top_k: Number of results to return.

        Returns:
            Reranked results.
        """
        # First apply BM25 reranking
        bm25_results = self._bm25_rerank(query, results, None)

        # Then apply cross-encoder reranking
        return self._cross_encoder_rerank(query, bm25_results, top_k)

    def compute_relevance_score(
        self,
        query: str,
        document: str,
    ) -> float:
        """Compute relevance score for a single query-document pair.

        Args:
            query: Query string.
            document: Document content.

        Returns:
            Relevance score.
        """
        if self.cross_encoder:
            scores = self.cross_encoder.predict([(query, document)])
            return float(scores[0])
        else:
            # Fallback to simple term overlap
            query_terms = set(query.lower().split())
            doc_terms = set(document.lower().split())
            overlap = len(query_terms & doc_terms)
            return overlap / (len(query_terms) + 1)


def normalize_scores(results: List[RetrievalResult]) -> List[RetrievalResult]:
    """Normalize scores to 0-1 range.

    Args:
        results: List of results with scores.

    Returns:
        Results with normalized scores.
    """
    if not results:
        return results

    scores = [r.score for r in results]
    min_score = min(scores)
    max_score = max(scores)

    if max_score == min_score:
        # All scores are the same
        return [
            RetrievalResult(
                id=r.id,
                content=r.content,
                score=1.0,
                metadata={**r.metadata, "raw_score": r.score},
            )
            for r in results
        ]

    normalized = []
    for result in results:
        norm_score = (result.score - min_score) / (max_score - min_score)
        normalized.append(
            RetrievalResult(
                id=result.id,
                content=result.content,
                score=norm_score,
                metadata={**result.metadata, "raw_score": result.score},
            )
        )

    return normalized


def reciprocal_rank_fusion(
    result_lists: List[List[RetrievalResult]],
    k: int = 60,
    top_n: Optional[int] = None,
) -> List[RetrievalResult]:
    """Combine multiple result lists using Reciprocal Rank Fusion.

    Args:
        result_lists: List of result lists to combine.
        k: RRF parameter (default 60).
        top_n: Number of top results to return.

    Returns:
        Fused results.
    """
    # Calculate RRF scores
    rrf_scores: Dict[str, float] = {}
    doc_contents: Dict[str, str] = {}
    doc_metadata: Dict[str, Dict] = {}

    for result_list in result_lists:
        for rank, result in enumerate(result_list):
            doc_id = result.id
            rrf_score = 1.0 / (k + rank + 1)

            if doc_id in rrf_scores:
                rrf_scores[doc_id] += rrf_score
            else:
                rrf_scores[doc_id] = rrf_score
                doc_contents[doc_id] = result.content
                doc_metadata[doc_id] = result.metadata

    # Sort by RRF score
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    # Create result list
    fused_results = [
        RetrievalResult(
            id=doc_id,
            content=doc_contents[doc_id],
            score=rrf_scores[doc_id],
            metadata={**doc_metadata[doc_id], "fusion": "rrf"},
        )
        for doc_id in sorted_ids
    ]

    return fused_results[:top_n] if top_n else fused_results
