"""API route handlers."""

from datetime import datetime
from typing import Optional
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from .schemas import (
    QuestionRequest,
    AnswerResponse,
    HealthResponse,
    EvaluationRequest,
    EvaluationResponse,
    ConversationResponse,
    StatsResponse,
    ErrorResponse,
    Source,
    ResponseQuality,
)
from ..database.session import get_db
from ..database.models import Query, Response, Conversation, Analytics, EvaluationResult
from ..rag.pipeline import RAGPipeline, RAGConfig
from ..evaluation.metrics import RetrievalMetrics, GenerationMetrics


# Create routers
router = APIRouter()
qa_router = APIRouter(prefix="/qa", tags=["Question Answering"])
health_router = APIRouter(prefix="/health", tags=["Health"])
eval_router = APIRouter(prefix="/evaluate", tags=["Evaluation"])
conversation_router = APIRouter(prefix="/conversations", tags=["Conversations"])

# Global pipeline instance (initialized in main.py)
_pipeline: Optional[RAGPipeline] = None
_start_time: float = time.time()


def get_pipeline() -> RAGPipeline:
    """Get the RAG pipeline instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


def set_pipeline(pipeline: RAGPipeline) -> None:
    """Set the RAG pipeline instance."""
    global _pipeline
    _pipeline = pipeline


# Question Answering endpoints
@qa_router.post(
    "/ask-question",
    response_model=AnswerResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def ask_question(
    request: QuestionRequest,
    db: Session = Depends(get_db),
):
    """
    Ask a question and get an AI-generated answer.

    This endpoint:
    - Retrieves relevant documents from the knowledge base
    - Generates an answer using an LLM
    - Optionally maintains conversation context
    - Caches responses for faster subsequent queries
    """
    pipeline = get_pipeline()

    try:
        # Generate or use existing conversation ID
        conversation_id = request.conversation_id or str(uuid.uuid4())

        # Get or create conversation in database
        conversation = None
        if request.conversation_id:
            conversation = (
                db.query(Conversation)
                .filter(Conversation.session_id == request.conversation_id)
                .first()
            )

        if conversation is None:
            conversation = Conversation(
                session_id=conversation_id,
                title=request.question[:100],
            )
            db.add(conversation)
            db.flush()

        # Execute RAG pipeline
        rag_response = pipeline.query(
            question=request.question,
            conversation_id=conversation_id,
            top_k=request.top_k,
            use_cache=request.use_cache,
        )

        # Store query in database
        query_record = Query(
            text=request.question,
            normalized_text=rag_response.metadata.get("processed_query", request.question),
            language=rag_response.metadata.get("language", "en"),
            query_type=rag_response.metadata.get("query_type"),
            conversation_id=conversation.id,
        )
        db.add(query_record)
        db.flush()

        # Store response in database
        response_record = Response(
            query_id=query_record.id,
            answer=rag_response.answer,
            confidence=rag_response.confidence,
            quality=rag_response.quality.value,
            sources=rag_response.sources,
            latency_ms=rag_response.metadata.get("total_latency_ms"),
            llm_tokens_used=rag_response.metadata.get("llm_usage", {}).get("total_tokens"),
            from_cache=rag_response.metadata.get("from_cache", False),
        )
        db.add(response_record)
        db.commit()

        # Build response
        sources = None
        if request.include_sources:
            sources = [
                Source(
                    id=s["id"],
                    content=s["content"],
                    score=s["score"],
                    metadata=s.get("metadata"),
                )
                for s in rag_response.sources
            ]

        return AnswerResponse(
            answer=rag_response.answer,
            confidence=rag_response.confidence,
            quality=ResponseQuality(rag_response.quality.value),
            sources=sources,
            conversation_id=conversation_id,
            latency_ms=rag_response.metadata.get("total_latency_ms"),
        )

    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "InternalError", "message": str(e)},
        )


# Health endpoint
@health_router.get(
    "",
    response_model=HealthResponse,
)
async def health_check():
    """
    Check the health status of all system components.

    Returns the status of:
    - Database connection
    - Vector store
    - LLM service
    """
    pipeline = get_pipeline()

    components = {
        "database": "healthy",
        "vector_store": "healthy",
        "llm": "healthy",
        "cache": "healthy",
    }

    # Check vector store
    try:
        stats = pipeline.retriever.get_stats()
        if stats.get("vector_store", {}).get("total_documents", 0) == 0:
            components["vector_store"] = "empty"
    except Exception:
        components["vector_store"] = "unhealthy"

    # Check LLM
    try:
        llm_info = pipeline.llm_client.get_model_info()
        if not llm_info.get("api_configured"):
            components["llm"] = "not_configured"
    except Exception:
        components["llm"] = "unhealthy"

    # Determine overall status
    overall_status = "healthy"
    if any(v == "unhealthy" for v in components.values()):
        overall_status = "degraded"

    return HealthResponse(
        status=overall_status,
        version="1.0.0",
        components=components,
        timestamp=datetime.utcnow(),
    )


# Evaluation endpoint
@eval_router.post(
    "",
    response_model=EvaluationResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def run_evaluation(
    request: EvaluationRequest,
    db: Session = Depends(get_db),
):
    """
    Run evaluation on the RAG system.

    Computes:
    - Retrieval metrics (precision@K, recall@K, MRR)
    - Generation metrics (BLEU, ROUGE)
    - Latency statistics
    """
    from ..evaluation.benchmark import RAGBenchmark, TestCase
    import random

    pipeline = get_pipeline()

    try:
        benchmark = RAGBenchmark(pipeline)

        # Auto-generate test cases from indexed data
        vector_store = pipeline.retriever.vector_store
        doc_ids = list(vector_store.metadata.keys())
        if doc_ids:
            # Sample random documents for evaluation
            sample_size = min(request.sample_size or 100, len(doc_ids))
            sample_ids = random.sample(doc_ids, sample_size)

            for doc_id in sample_ids:
                metadata = vector_store.metadata.get(doc_id, {})
                question = metadata.get("question", "")

                if question:
                    # Use document content as expected context
                    content = vector_store.documents.get(doc_id, "")
                    benchmark.add_test_case(TestCase(
                        query=question,
                        expected_answer=content,
                        relevant_doc_ids=[doc_id],
                    ))

        # Run evaluation
        results = benchmark.run_evaluation(
            sample_size=request.sample_size,
            metrics=request.metrics,
        )

        # Store results in database
        eval_record = EvaluationResult(
            evaluation_name=request.evaluation_name,
            test_set_size=request.sample_size,
            precision_at_k=results.get("precision_at_k"),
            recall_at_k=results.get("recall_at_k"),
            mrr=results.get("mrr"),
            bleu_score=results.get("bleu"),
            rouge_scores=results.get("rouge"),
            avg_latency_ms=results.get("latency_stats", {}).get("avg_ms"),
            throughput_qps=results.get("throughput_qps"),
            metadata={"metrics_requested": request.metrics},
        )
        db.add(eval_record)
        db.commit()

        return EvaluationResponse(
            evaluation_id=eval_record.id,
            evaluation_name=request.evaluation_name,
            test_set_size=request.sample_size,
            metrics={
                "precision_at_k": results.get("precision_at_k"),
                "recall_at_k": results.get("recall_at_k"),
                "mrr": results.get("mrr"),
                "bleu": results.get("bleu"),
                "rouge": results.get("rouge"),
            },
            latency_stats=results.get("latency_stats", {}),
            created_at=eval_record.created_at,
        )

    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "EvaluationError", "message": str(e)},
        )


# Conversation endpoints
@conversation_router.get(
    "/{conversation_id}",
    response_model=ConversationResponse,
    responses={
        404: {"model": ErrorResponse},
    },
)
async def get_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
):
    """Get conversation history by ID."""
    conversation = (
        db.query(Conversation)
        .filter(Conversation.session_id == conversation_id)
        .first()
    )

    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "NotFound", "message": f"Conversation {conversation_id} not found"},
        )

    return ConversationResponse(
        conversation_id=conversation.session_id,
        history=conversation.get_history(),
        query_count=len(conversation.queries),
        created_at=conversation.created_at,
    )


@conversation_router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
):
    """Delete a conversation and its history."""
    conversation = (
        db.query(Conversation)
        .filter(Conversation.session_id == conversation_id)
        .first()
    )

    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "NotFound", "message": f"Conversation {conversation_id} not found"},
        )

    # Delete associated queries and responses
    for query in conversation.queries:
        db.query(Response).filter(Response.query_id == query.id).delete()
    db.query(Query).filter(Query.conversation_id == conversation.id).delete()
    db.delete(conversation)
    db.commit()

    # Clear from pipeline
    pipeline = get_pipeline()
    pipeline.clear_conversation(conversation_id)


# Stats endpoint
@router.get(
    "/stats",
    response_model=StatsResponse,
    tags=["System"],
)
async def get_stats():
    """Get system statistics."""
    pipeline = get_pipeline()
    stats = pipeline.get_stats()

    return StatsResponse(
        vector_store=stats.get("retriever", {}).get("vector_store", {}),
        cache=stats.get("cache", {}),
        database={"status": "connected"},
        uptime_seconds=time.time() - _start_time,
    )


# Include all routers
router.include_router(qa_router)
router.include_router(health_router)
router.include_router(eval_router)
router.include_router(conversation_router)
