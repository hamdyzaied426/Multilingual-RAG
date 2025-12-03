"""Pydantic schemas for API request/response validation."""

from datetime import datetime
from typing import List, Dict, Any, Optional
from enum import Enum

from pydantic import BaseModel, Field


class ResponseQuality(str, Enum):
    """Quality level of a response."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    FALLBACK = "fallback"


# Request schemas
class QuestionRequest(BaseModel):
    """Request schema for asking questions."""

    question: str = Field(..., min_length=1, max_length=2000, description="The question to ask")
    conversation_id: Optional[str] = Field(None, description="Conversation ID for multi-turn")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of documents to retrieve")
    use_cache: Optional[bool] = Field(True, description="Whether to use cached responses")
    include_sources: Optional[bool] = Field(True, description="Whether to include sources")

    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is machine learning?",
                "conversation_id": "session-123",
                "top_k": 5,
                "use_cache": True,
                "include_sources": True,
            }
        }


class EvaluationRequest(BaseModel):
    """Request schema for model evaluation."""

    evaluation_name: str = Field(..., description="Name for this evaluation run")
    test_data_path: Optional[str] = Field(None, description="Path to test data file")
    sample_size: Optional[int] = Field(100, ge=1, le=10000, description="Number of samples")
    metrics: Optional[List[str]] = Field(
        ["precision", "recall", "bleu", "rouge"],
        description="Metrics to compute"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "evaluation_name": "v1.0-eval",
                "sample_size": 100,
                "metrics": ["precision", "recall", "bleu", "rouge"],
            }
        }


class IndexRequest(BaseModel):
    """Request schema for indexing documents."""

    documents: List[Dict[str, Any]] = Field(..., description="Documents to index")
    batch_size: Optional[int] = Field(32, description="Batch size for processing")


# Response schemas
class Source(BaseModel):
    """Schema for a source document."""

    id: str
    content: str
    score: float
    metadata: Optional[Dict[str, Any]] = None


class AnswerResponse(BaseModel):
    """Response schema for question answers."""

    answer: str = Field(..., description="The generated answer")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score")
    quality: ResponseQuality = Field(..., description="Response quality level")
    sources: Optional[List[Source]] = Field(None, description="Source documents")
    conversation_id: Optional[str] = Field(None, description="Conversation ID")
    latency_ms: Optional[float] = Field(None, description="Total latency in milliseconds")

    class Config:
        json_schema_extra = {
            "example": {
                "answer": "Machine learning is a subset of artificial intelligence...",
                "confidence": 0.85,
                "quality": "high",
                "sources": [
                    {
                        "id": "doc_1",
                        "content": "Machine learning is...",
                        "score": 0.92,
                    }
                ],
                "conversation_id": "session-123",
                "latency_ms": 234.5,
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    components: Dict[str, str] = Field(..., description="Component statuses")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "components": {
                    "database": "healthy",
                    "vector_store": "healthy",
                    "llm": "healthy",
                },
                "timestamp": "2024-01-01T00:00:00Z",
            }
        }


class EvaluationResponse(BaseModel):
    """Response schema for evaluation results."""

    evaluation_id: int
    evaluation_name: str
    test_set_size: int
    metrics: Dict[str, Any]
    latency_stats: Dict[str, float]
    created_at: datetime

    class Config:
        json_schema_extra = {
            "example": {
                "evaluation_id": 1,
                "evaluation_name": "v1.0-eval",
                "test_set_size": 100,
                "metrics": {
                    "precision@5": 0.82,
                    "recall@5": 0.75,
                    "bleu": 0.45,
                    "rouge-l": 0.52,
                },
                "latency_stats": {
                    "avg_ms": 245.3,
                    "p95_ms": 412.1,
                    "p99_ms": 523.8,
                },
                "created_at": "2024-01-01T00:00:00Z",
            }
        }


class ConversationResponse(BaseModel):
    """Response schema for conversation history."""

    conversation_id: str
    history: List[Dict[str, str]]
    query_count: int
    created_at: Optional[datetime] = None

    class Config:
        json_schema_extra = {
            "example": {
                "conversation_id": "session-123",
                "history": [
                    {"role": "user", "content": "What is AI?"},
                    {"role": "assistant", "content": "AI is..."},
                ],
                "query_count": 1,
            }
        }


class StatsResponse(BaseModel):
    """Response schema for system statistics."""

    vector_store: Dict[str, Any]
    cache: Dict[str, Any]
    database: Dict[str, Any]
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Response schema for errors."""

    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional details")

    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Question cannot be empty",
                "details": {"field": "question"},
            }
        }
