"""SQLAlchemy models for the RAG system."""

from datetime import datetime
from typing import Optional, List
import json

from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    Float,
    DateTime,
    Boolean,
    ForeignKey,
    JSON,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Query(Base):
    """Model for storing queries."""

    __tablename__ = "queries"

    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=False)
    normalized_text = Column(Text)
    language = Column(String(10), default="en")
    query_type = Column(String(50))
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    responses = relationship("Response", back_populates="query")
    conversation = relationship("Conversation", back_populates="queries")

    def to_dict(self):
        """Convert to dictionary."""
        return {
            "id": self.id,
            "text": self.text,
            "normalized_text": self.normalized_text,
            "language": self.language,
            "query_type": self.query_type,
            "conversation_id": self.conversation_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Response(Base):
    """Model for storing responses."""

    __tablename__ = "responses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    query_id = Column(Integer, ForeignKey("queries.id"), nullable=False)
    answer = Column(Text, nullable=False)
    confidence = Column(Float, default=1.0)
    quality = Column(String(20), default="high")
    sources = Column(JSON)  # List of source documents
    latency_ms = Column(Float)
    llm_tokens_used = Column(Integer)
    from_cache = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    query = relationship("Query", back_populates="responses")

    def to_dict(self):
        """Convert to dictionary."""
        return {
            "id": self.id,
            "query_id": self.query_id,
            "answer": self.answer,
            "confidence": self.confidence,
            "quality": self.quality,
            "sources": self.sources,
            "latency_ms": self.latency_ms,
            "llm_tokens_used": self.llm_tokens_used,
            "from_cache": self.from_cache,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Conversation(Base):
    """Model for storing conversations."""

    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(100), unique=True, nullable=False)
    title = Column(String(255))
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    queries = relationship("Query", back_populates="conversation", order_by="Query.created_at")

    def to_dict(self):
        """Convert to dictionary."""
        return {
            "id": self.id,
            "session_id": self.session_id,
            "title": self.title,
            "is_active": self.is_active,
            "query_count": len(self.queries) if self.queries else 0,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def get_history(self) -> List[dict]:
        """Get conversation history as list of turns."""
        history = []
        for query in self.queries:
            history.append({"role": "user", "content": query.text})
            if query.responses:
                latest_response = query.responses[-1]
                history.append({"role": "assistant", "content": latest_response.answer})
        return history


class Analytics(Base):
    """Model for storing analytics data."""

    __tablename__ = "analytics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(DateTime, default=datetime.utcnow)
    metric_name = Column(String(100), nullable=False)
    metric_value = Column(Float, nullable=False)
    extra_data = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        """Convert to dictionary."""
        return {
            "id": self.id,
            "date": self.date.isoformat() if self.date else None,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "extra_data": self.extra_data,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class EvaluationResult(Base):
    """Model for storing evaluation results."""

    __tablename__ = "evaluation_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evaluation_name = Column(String(255), nullable=False)
    test_set_size = Column(Integer)
    precision_at_k = Column(JSON)  # {"1": 0.8, "3": 0.7, "5": 0.6}
    recall_at_k = Column(JSON)
    mrr = Column(Float)  # Mean Reciprocal Rank
    bleu_score = Column(Float)
    rouge_scores = Column(JSON)  # {"rouge1": 0.5, "rouge2": 0.3, "rougeL": 0.4}
    avg_latency_ms = Column(Float)
    throughput_qps = Column(Float)  # Queries per second
    extra_data = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        """Convert to dictionary."""
        return {
            "id": self.id,
            "evaluation_name": self.evaluation_name,
            "test_set_size": self.test_set_size,
            "precision_at_k": self.precision_at_k,
            "recall_at_k": self.recall_at_k,
            "mrr": self.mrr,
            "bleu_score": self.bleu_score,
            "rouge_scores": self.rouge_scores,
            "avg_latency_ms": self.avg_latency_ms,
            "throughput_qps": self.throughput_qps,
            "extra_data": self.extra_data,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
