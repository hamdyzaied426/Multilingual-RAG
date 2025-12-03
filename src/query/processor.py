"""Query preprocessing and normalization."""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


class QueryType(str, Enum):
    """Types of queries."""

    FACTUAL = "factual"
    DEFINITIONAL = "definitional"
    PROCEDURAL = "procedural"
    COMPARATIVE = "comparative"
    CAUSAL = "causal"
    OTHER = "other"


@dataclass
class ProcessedQuery:
    """Represents a processed query with metadata."""

    original: str
    normalized: str
    language: str = "en"
    query_type: QueryType = QueryType.OTHER
    keywords: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "original": self.original,
            "normalized": self.normalized,
            "language": self.language,
            "query_type": self.query_type.value,
            "keywords": self.keywords,
            "entities": self.entities,
            "metadata": self.metadata,
        }


@dataclass
class ConversationContext:
    """Context from multi-turn conversations."""

    history: List[Dict[str, str]] = field(default_factory=list)
    current_topic: Optional[str] = None
    entities_mentioned: List[str] = field(default_factory=list)

    def add_turn(self, role: str, content: str) -> None:
        """Add a conversation turn."""
        self.history.append({"role": role, "content": content})

    def get_last_n_turns(self, n: int = 3) -> List[Dict[str, str]]:
        """Get the last n conversation turns."""
        return self.history[-n:] if len(self.history) >= n else self.history

    def clear(self) -> None:
        """Clear conversation history."""
        self.history.clear()
        self.current_topic = None
        self.entities_mentioned.clear()


class QueryProcessor:
    """Processor for query preprocessing and normalization."""

    # Common English stopwords
    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "need", "dare",
        "ought", "used", "to", "of", "in", "for", "on", "with", "at", "by",
        "from", "as", "into", "through", "during", "before", "after", "above",
        "below", "between", "under", "again", "further", "then", "once",
        "here", "there", "when", "where", "why", "how", "all", "each", "few",
        "more", "most", "other", "some", "such", "no", "nor", "not", "only",
        "own", "same", "so", "than", "too", "very", "just", "also",
    }

    def __init__(
        self,
        remove_stopwords: bool = False,
        lowercase: bool = True,
        detect_language: bool = True,
    ):
        """Initialize the query processor.

        Args:
            remove_stopwords: Whether to remove stopwords from keywords.
            lowercase: Whether to lowercase the normalized query.
            detect_language: Whether to detect query language.
        """
        self.remove_stopwords = remove_stopwords
        self.lowercase = lowercase
        self.detect_language = detect_language

    def process(
        self,
        query: str,
        context: Optional[ConversationContext] = None,
    ) -> ProcessedQuery:
        """Process a query.

        Args:
            query: Raw query string.
            context: Optional conversation context.

        Returns:
            ProcessedQuery object.
        """
        # Normalize query
        normalized = self._normalize(query)

        # Detect language
        language = self._detect_language(query) if self.detect_language else "en"

        # Classify query type
        query_type = self._classify_query_type(query)

        # Extract keywords
        keywords = self._extract_keywords(normalized)

        # Extract potential entities (simple heuristic)
        entities = self._extract_entities(query)

        # Build metadata
        metadata = {
            "word_count": len(normalized.split()),
            "char_count": len(normalized),
            "has_question_mark": "?" in query,
        }

        # Add context information if available
        if context:
            metadata["context_turns"] = len(context.history)
            if context.current_topic:
                metadata["topic"] = context.current_topic

            # Incorporate context into query if needed
            normalized = self._incorporate_context(normalized, context)

        return ProcessedQuery(
            original=query,
            normalized=normalized,
            language=language,
            query_type=query_type,
            keywords=keywords,
            entities=entities,
            metadata=metadata,
        )

    def _normalize(self, query: str) -> str:
        """Normalize query text.

        Args:
            query: Raw query.

        Returns:
            Normalized query.
        """
        # Strip whitespace
        normalized = query.strip()

        # Normalize whitespace
        normalized = re.sub(r"\s+", " ", normalized)

        # Remove excessive punctuation
        normalized = re.sub(r"[?!.]+$", "?", normalized)

        # Lowercase if configured
        if self.lowercase:
            normalized = normalized.lower()

        return normalized

    def _detect_language(self, text: str) -> str:
        """Detect language of text.

        Args:
            text: Text to detect language for.

        Returns:
            Language code.
        """
        try:
            from langdetect import detect
            if len(text) > 10:
                return detect(text)
        except Exception:
            pass
        return "en"

    def _classify_query_type(self, query: str) -> QueryType:
        """Classify the type of query.

        Args:
            query: Query text.

        Returns:
            QueryType enum value.
        """
        query_lower = query.lower()

        # Definitional queries
        if re.search(r"\b(what is|what are|define|definition|meaning of)\b", query_lower):
            return QueryType.DEFINITIONAL

        # Procedural queries
        if re.search(r"\b(how to|how do|how can|steps to|way to)\b", query_lower):
            return QueryType.PROCEDURAL

        # Comparative queries
        if re.search(r"\b(compare|difference|similar|versus|vs|better)\b", query_lower):
            return QueryType.COMPARATIVE

        # Causal queries
        if re.search(r"\b(why|cause|reason|because|effect|result)\b", query_lower):
            return QueryType.CAUSAL

        # Factual queries (who, when, where, which, how many)
        if re.search(r"\b(who|when|where|which|how many|how much)\b", query_lower):
            return QueryType.FACTUAL

        return QueryType.OTHER

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text.

        Args:
            text: Text to extract keywords from.

        Returns:
            List of keywords.
        """
        # Split into words
        words = re.findall(r"\b\w+\b", text.lower())

        # Remove stopwords if configured
        if self.remove_stopwords:
            words = [w for w in words if w not in self.STOPWORDS]

        # Remove very short words and numbers
        words = [w for w in words if len(w) > 2 and not w.isdigit()]

        # Return unique keywords preserving order
        seen = set()
        keywords = []
        for w in words:
            if w not in seen:
                seen.add(w)
                keywords.append(w)

        return keywords

    def _extract_entities(self, text: str) -> List[str]:
        """Extract potential named entities from text.

        Args:
            text: Text to extract entities from.

        Returns:
            List of potential entities.
        """
        # Simple heuristic: words starting with capital letters
        # (not at sentence start)
        entities = []

        # Split into sentences
        sentences = re.split(r"[.!?]", text)

        for sentence in sentences:
            words = sentence.split()
            for i, word in enumerate(words):
                # Skip first word of sentence
                if i == 0:
                    continue
                # Check if starts with capital
                clean_word = re.sub(r"[^\w]", "", word)
                if clean_word and clean_word[0].isupper():
                    entities.append(clean_word)

        return list(set(entities))

    def _incorporate_context(
        self,
        query: str,
        context: ConversationContext,
    ) -> str:
        """Incorporate conversation context into query.

        Args:
            query: Current query.
            context: Conversation context.

        Returns:
            Query with context incorporated.
        """
        # Check for anaphora (pronouns referring to previous context)
        pronouns = ["it", "they", "them", "this", "that", "these", "those", "he", "she"]

        query_lower = query.lower()
        has_pronoun = any(
            re.search(rf"\b{p}\b", query_lower) for p in pronouns
        )

        if has_pronoun and context.entities_mentioned:
            # Add context hint
            last_entity = context.entities_mentioned[-1]
            return f"{query} (referring to: {last_entity})"

        return query

    def create_context_aware_query(
        self,
        query: str,
        context: ConversationContext,
    ) -> str:
        """Create a context-aware query for retrieval.

        Args:
            query: Current query.
            context: Conversation context.

        Returns:
            Context-enhanced query string.
        """
        if not context.history:
            return query

        # Get recent turns
        recent_turns = context.get_last_n_turns(2)

        # Build context string
        context_parts = []
        for turn in recent_turns:
            if turn["role"] == "user":
                context_parts.append(f"Previous question: {turn['content']}")
            elif turn["role"] == "assistant":
                # Extract key info from assistant response (first sentence)
                first_sentence = turn["content"].split(".")[0]
                if len(first_sentence) < 200:
                    context_parts.append(f"Context: {first_sentence}")

        if context_parts:
            context_str = " | ".join(context_parts)
            return f"{context_str} | Current question: {query}"

        return query
