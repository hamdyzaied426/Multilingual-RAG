"""Main RAG pipeline orchestration."""

import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum

from ..config import get_settings
from ..embeddings.embedder import MultilingualEmbedder
from ..vectorstore.faiss_store import FAISSVectorStore
from ..retrieval.retriever import Retriever, RetrievalResult
from ..retrieval.reranker import Reranker, RerankerConfig, RerankerType
from ..query.processor import QueryProcessor, ProcessedQuery, ConversationContext
from ..query.expander import QueryExpander, ExpansionConfig, ExpansionMethod
from ..generation.llm_client import LLMClient, LLMResponse
from ..generation.prompts import PromptTemplates, build_rag_prompt
from ..cache.cache_manager import CacheManager


class ResponseQuality(str, Enum):
    """Quality level of a RAG response."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    FALLBACK = "fallback"


@dataclass
class RAGResponse:
    """Complete response from the RAG pipeline."""

    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 1.0
    quality: ResponseQuality = ResponseQuality.HIGH
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "answer": self.answer,
            "sources": self.sources,
            "confidence": self.confidence,
            "quality": self.quality.value,
            "metadata": self.metadata,
        }


@dataclass
class RAGConfig:
    """Configuration for the RAG pipeline."""

    # Retrieval settings
    top_k: int = 5
    min_score: float = 0.3
    use_reranking: bool = False
    reranker_type: RerankerType = RerankerType.NONE

    # Query processing
    use_query_expansion: bool = False
    expansion_method: ExpansionMethod = ExpansionMethod.NONE

    # Generation settings
    prompt_type: str = "rag_answer"
    temperature: float = 0.7
    max_tokens: int = 1024

    # Caching
    use_cache: bool = True
    cache_ttl: int = 3600

    # Fallback settings
    confidence_threshold: float = 0.4
    use_fallback: bool = True


class RAGPipeline:
    """Main RAG pipeline for question answering."""

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_client: Optional[LLMClient] = None,
        config: Optional[RAGConfig] = None,
    ):
        """Initialize the RAG pipeline.

        Args:
            retriever: Retriever instance for document retrieval.
            llm_client: LLM client for answer generation.
            config: Pipeline configuration.
        """
        self.config = config or RAGConfig()

        # Initialize components
        self.retriever = retriever or Retriever()
        self.llm_client = llm_client or LLMClient()
        self.query_processor = QueryProcessor()
        self.query_expander = QueryExpander(
            ExpansionConfig(method=self.config.expansion_method)
        )
        self.reranker = Reranker(
            RerankerConfig(reranker_type=self.config.reranker_type)
        )
        self.cache = CacheManager() if self.config.use_cache else None

        # Conversation tracking
        self.conversations: Dict[str, ConversationContext] = {}

    def query(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        top_k: Optional[int] = None,
        use_cache: Optional[bool] = None,
    ) -> RAGResponse:
        """Process a query through the RAG pipeline.

        Args:
            question: User question.
            conversation_id: Optional conversation ID for multi-turn.
            top_k: Override for number of results to retrieve.
            use_cache: Override for cache usage.

        Returns:
            RAGResponse object.
        """
        start_time = time.time()
        top_k = top_k or self.config.top_k
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        # Check cache
        if use_cache and self.cache:
            cached = self.cache.get_response(question)
            if cached:
                cached["metadata"]["from_cache"] = True
                return RAGResponse(**cached)

        # Get conversation context
        context = None
        if conversation_id:
            context = self.conversations.get(conversation_id)
            if context is None:
                context = ConversationContext()
                self.conversations[conversation_id] = context

        # Step 1: Process query
        processed_query = self.query_processor.process(question, context)

        # Step 2: Expand query (optional)
        search_queries = [processed_query.normalized]
        if self.config.use_query_expansion:
            expanded = self.query_expander.expand(processed_query.normalized)
            search_queries = expanded.get_all_queries()

        # Step 3: Retrieve documents
        all_results = []
        for q in search_queries:
            results = self.retriever.retrieve(
                q,
                top_k=top_k * 2 if self.config.use_reranking else top_k,
                min_score=self.config.min_score,
            )
            all_results.extend(results)

        # Deduplicate results
        seen_ids = set()
        unique_results = []
        for r in all_results:
            if r.id not in seen_ids:
                seen_ids.add(r.id)
                unique_results.append(r)

        # Step 4: Rerank (optional)
        if self.config.use_reranking and unique_results:
            unique_results = self.reranker.rerank(
                processed_query.normalized,
                unique_results,
                top_k=top_k,
            )
        else:
            unique_results = unique_results[:top_k]

        # Step 5: Check if we have sufficient context
        if not unique_results:
            return self._create_fallback_response(
                question,
                "No relevant documents found",
                time.time() - start_time,
            )

        # Calculate confidence based on retrieval scores
        avg_score = sum(r.score for r in unique_results) / len(unique_results)
        confidence = min(1.0, avg_score / 0.8)  # Normalize to 0-1

        # Step 6: Generate answer
        context_texts = [r.content for r in unique_results]

        # Get conversation history if available
        conversation_history = None
        if context:
            conversation_history = context.history

        prompt, system_prompt = build_rag_prompt(
            query=question,
            context=context_texts,
            prompt_type=self.config.prompt_type,
            conversation_history=conversation_history,
        )

        try:
            llm_response = self.llm_client.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
        except Exception as e:
            return self._create_fallback_response(
                question,
                f"LLM generation failed: {str(e)}",
                time.time() - start_time,
            )

        # Step 7: Validate response
        validation = self.llm_client.validate_response(
            llm_response.content,
            question,
            context_texts,
        )

        # Adjust confidence based on validation
        confidence *= validation["confidence"]

        # Determine quality level
        quality = self._determine_quality(confidence, validation)

        # Handle low confidence responses
        if quality == ResponseQuality.LOW and self.config.use_fallback:
            return self._create_fallback_response(
                question,
                "Low confidence in generated answer",
                time.time() - start_time,
                partial_answer=llm_response.content,
                sources=unique_results,
            )

        # Step 8: Build response
        sources = [
            {
                "id": r.id,
                "content": r.content[:500],  # Truncate for response
                "score": r.score,
                "metadata": r.metadata,
            }
            for r in unique_results
        ]

        total_time = time.time() - start_time

        response = RAGResponse(
            answer=llm_response.content,
            sources=sources,
            confidence=confidence,
            quality=quality,
            metadata={
                "query": question,
                "processed_query": processed_query.normalized,
                "retrieval_count": len(unique_results),
                "avg_retrieval_score": avg_score,
                "llm_latency_ms": llm_response.latency_ms,
                "total_latency_ms": total_time * 1000,
                "llm_usage": llm_response.usage,
                "validation": validation,
            },
        )

        # Update conversation context
        if context:
            context.add_turn("user", question)
            context.add_turn("assistant", llm_response.content)

        # Cache response
        if use_cache and self.cache:
            self.cache.set_response(question, response.to_dict())

        return response

    async def aquery(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> RAGResponse:
        """Async version of query.

        Args:
            question: User question.
            conversation_id: Optional conversation ID.
            top_k: Override for number of results.

        Returns:
            RAGResponse object.
        """
        start_time = time.time()
        top_k = top_k or self.config.top_k

        # Process query
        processed_query = self.query_processor.process(question)

        # Retrieve documents
        results = self.retriever.retrieve(
            processed_query.normalized,
            top_k=top_k,
            min_score=self.config.min_score,
        )

        if not results:
            return self._create_fallback_response(
                question,
                "No relevant documents found",
                time.time() - start_time,
            )

        # Generate answer
        context_texts = [r.content for r in results]

        prompt, system_prompt = build_rag_prompt(
            query=question,
            context=context_texts,
            prompt_type=self.config.prompt_type,
        )

        llm_response = await self.llm_client.agenerate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        # Build response
        sources = [
            {"id": r.id, "content": r.content[:500], "score": r.score}
            for r in results
        ]

        avg_score = sum(r.score for r in results) / len(results)
        confidence = min(1.0, avg_score / 0.8)

        return RAGResponse(
            answer=llm_response.content,
            sources=sources,
            confidence=confidence,
            quality=self._determine_quality(confidence, {"confidence": 1.0}),
            metadata={
                "total_latency_ms": (time.time() - start_time) * 1000,
                "llm_latency_ms": llm_response.latency_ms,
            },
        )

    def _determine_quality(
        self,
        confidence: float,
        validation: Dict[str, Any],
    ) -> ResponseQuality:
        """Determine response quality level.

        Args:
            confidence: Overall confidence score.
            validation: Validation results.

        Returns:
            ResponseQuality enum value.
        """
        if confidence >= 0.7 and validation.get("is_valid", True):
            return ResponseQuality.HIGH
        elif confidence >= 0.4:
            return ResponseQuality.MEDIUM
        elif confidence >= self.config.confidence_threshold:
            return ResponseQuality.LOW
        else:
            return ResponseQuality.FALLBACK

    def _create_fallback_response(
        self,
        question: str,
        reason: str,
        elapsed_time: float,
        partial_answer: Optional[str] = None,
        sources: Optional[List[RetrievalResult]] = None,
    ) -> RAGResponse:
        """Create a fallback response.

        Args:
            question: Original question.
            reason: Reason for fallback.
            elapsed_time: Time elapsed.
            partial_answer: Any partial answer generated.
            sources: Any sources retrieved.

        Returns:
            RAGResponse with fallback content.
        """
        if partial_answer:
            answer = f"Note: This answer may be incomplete or uncertain.\n\n{partial_answer}"
        else:
            answer = (
                "I apologize, but I couldn't find enough relevant information to "
                "confidently answer your question. Please try rephrasing your question "
                "or ask about a different topic."
            )

        source_list = []
        if sources:
            source_list = [
                {"id": r.id, "content": r.content[:500], "score": r.score}
                for r in sources
            ]

        return RAGResponse(
            answer=answer,
            sources=source_list,
            confidence=0.0,
            quality=ResponseQuality.FALLBACK,
            metadata={
                "query": question,
                "fallback_reason": reason,
                "total_latency_ms": elapsed_time * 1000,
            },
        )

    def clear_conversation(self, conversation_id: str) -> None:
        """Clear a conversation's history.

        Args:
            conversation_id: ID of conversation to clear.
        """
        if conversation_id in self.conversations:
            self.conversations[conversation_id].clear()

    def get_conversation_history(
        self,
        conversation_id: str,
    ) -> Optional[List[Dict[str, str]]]:
        """Get conversation history.

        Args:
            conversation_id: ID of conversation.

        Returns:
            List of conversation turns or None.
        """
        context = self.conversations.get(conversation_id)
        if context:
            return context.history
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics.

        Returns:
            Dictionary with pipeline stats.
        """
        stats = {
            "config": {
                "top_k": self.config.top_k,
                "use_reranking": self.config.use_reranking,
                "use_query_expansion": self.config.use_query_expansion,
                "use_cache": self.config.use_cache,
            },
            "retriever": self.retriever.get_stats(),
            "llm": self.llm_client.get_model_info(),
            "active_conversations": len(self.conversations),
        }

        if self.cache:
            stats["cache"] = self.cache.get_stats()

        return stats
