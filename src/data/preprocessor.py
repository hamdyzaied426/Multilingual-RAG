"""Text preprocessing and metadata enrichment for the RAG system."""

import re
import html
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum

from .dataset_loader import Document


class QuestionType(str, Enum):
    """Types of questions based on their interrogative word."""

    WHAT = "what"
    WHO = "who"
    WHERE = "where"
    WHEN = "when"
    WHY = "why"
    HOW = "how"
    WHICH = "which"
    WHOSE = "whose"
    YES_NO = "yes_no"
    OTHER = "other"


class DifficultyLevel(str, Enum):
    """Difficulty level of a question based on answer complexity."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class PreprocessingConfig:
    """Configuration for text preprocessing."""

    remove_html: bool = True
    normalize_whitespace: bool = True
    lowercase: bool = False
    remove_special_chars: bool = False
    min_content_length: int = 10
    detect_language: bool = True


class TextPreprocessor:
    """Preprocessor for cleaning and enriching text data."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """Initialize the preprocessor.

        Args:
            config: Preprocessing configuration. Uses defaults if None.
        """
        self.config = config or PreprocessingConfig()
        self._language_detector = None

    def preprocess_documents(self, documents: List[Document]) -> List[Document]:
        """Preprocess a list of documents.

        Args:
            documents: List of documents to preprocess.

        Returns:
            List of preprocessed documents with enriched metadata.
        """
        processed = []
        for doc in documents:
            processed_doc = self.preprocess_document(doc)
            if processed_doc:
                processed.append(processed_doc)
        return processed

    def preprocess_document(self, document: Document) -> Optional[Document]:
        """Preprocess a single document.

        Args:
            document: Document to preprocess.

        Returns:
            Preprocessed document or None if content is too short.
        """
        # Clean content
        cleaned_content = self.clean_text(document.content)
        cleaned_question = self.clean_text(document.question)

        # Skip if content is too short
        if len(cleaned_content) < self.config.min_content_length:
            return None

        # Clean answers if present
        cleaned_short = None
        if document.short_answer:
            cleaned_short = self.clean_text(document.short_answer)

        cleaned_long = None
        if document.long_answer:
            cleaned_long = self.clean_text(document.long_answer)

        # Enrich metadata
        enriched_metadata = self._enrich_metadata(
            cleaned_question, cleaned_content, document.metadata
        )

        return Document(
            id=document.id,
            content=cleaned_content,
            question=cleaned_question,
            short_answer=cleaned_short,
            long_answer=cleaned_long,
            metadata=enriched_metadata,
        )

    def clean_text(self, text: str) -> str:
        """Clean and normalize text.

        Args:
            text: Text to clean.

        Returns:
            Cleaned text.
        """
        if not text:
            return ""

        # Decode HTML entities
        if self.config.remove_html:
            text = html.unescape(text)
            # Remove HTML tags
            text = re.sub(r"<[^>]+>", " ", text)

        # Normalize whitespace
        if self.config.normalize_whitespace:
            text = re.sub(r"\s+", " ", text)
            text = text.strip()

        # Remove special characters (optional)
        if self.config.remove_special_chars:
            text = re.sub(r"[^\w\s.,!?;:'\"-]", "", text)

        # Lowercase (optional)
        if self.config.lowercase:
            text = text.lower()

        return text

    def _enrich_metadata(
        self, question: str, content: str, existing_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Enrich document metadata with derived fields.

        Args:
            question: The question text.
            content: The content text.
            existing_metadata: Existing metadata to extend.

        Returns:
            Enriched metadata dictionary.
        """
        metadata = existing_metadata.copy()

        # Classify question type
        metadata["question_type"] = self._classify_question_type(question)

        # Estimate difficulty
        metadata["difficulty"] = self._estimate_difficulty(question, content)

        # Detect domain (basic heuristics)
        metadata["domain"] = self._detect_domain(question, content)

        # Add content statistics
        metadata["content_length"] = len(content)
        metadata["word_count"] = len(content.split())
        metadata["question_length"] = len(question)

        # Detect language if enabled
        if self.config.detect_language:
            metadata["language"] = self._detect_language(content)

        return metadata

    def _classify_question_type(self, question: str) -> str:
        """Classify the type of question.

        Args:
            question: The question text.

        Returns:
            Question type as string.
        """
        question_lower = question.lower().strip()

        # Check for interrogative words at the start
        patterns = [
            (r"^what\b", QuestionType.WHAT),
            (r"^who\b", QuestionType.WHO),
            (r"^where\b", QuestionType.WHERE),
            (r"^when\b", QuestionType.WHEN),
            (r"^why\b", QuestionType.WHY),
            (r"^how\b", QuestionType.HOW),
            (r"^which\b", QuestionType.WHICH),
            (r"^whose\b", QuestionType.WHOSE),
            (r"^(is|are|was|were|do|does|did|can|could|will|would|should|has|have|had)\b", QuestionType.YES_NO),
        ]

        for pattern, qtype in patterns:
            if re.match(pattern, question_lower):
                return qtype.value

        return QuestionType.OTHER.value

    def _estimate_difficulty(self, question: str, content: str) -> str:
        """Estimate the difficulty level of a question.

        Args:
            question: The question text.
            content: The answer content.

        Returns:
            Difficulty level as string.
        """
        # Simple heuristics based on content length and complexity
        word_count = len(content.split())
        question_words = len(question.split())

        # Check for complex question indicators
        complex_indicators = ["explain", "describe", "compare", "analyze", "evaluate", "discuss"]
        has_complex_verb = any(ind in question.lower() for ind in complex_indicators)

        if word_count < 50 and question_words < 10 and not has_complex_verb:
            return DifficultyLevel.EASY.value
        elif word_count > 200 or has_complex_verb:
            return DifficultyLevel.HARD.value
        else:
            return DifficultyLevel.MEDIUM.value

    def _detect_domain(self, question: str, content: str) -> str:
        """Detect the domain/topic of the content.

        Args:
            question: The question text.
            content: The content text.

        Returns:
            Detected domain as string.
        """
        combined_text = f"{question} {content}".lower()

        # Domain keyword patterns
        domain_patterns = {
            "science": ["science", "scientific", "research", "experiment", "hypothesis", "theory", "physics", "chemistry", "biology"],
            "history": ["history", "historical", "century", "war", "ancient", "medieval", "dynasty", "empire", "revolution"],
            "geography": ["country", "continent", "ocean", "mountain", "river", "capital", "population", "climate", "region"],
            "technology": ["technology", "computer", "software", "internet", "digital", "programming", "algorithm", "data"],
            "arts": ["art", "music", "painting", "sculpture", "literature", "poetry", "novel", "author", "artist"],
            "sports": ["sport", "game", "team", "player", "championship", "olympic", "tournament", "score", "match"],
            "politics": ["government", "president", "minister", "election", "political", "law", "congress", "parliament"],
            "entertainment": ["movie", "film", "actor", "actress", "director", "television", "show", "celebrity"],
            "health": ["health", "medical", "disease", "treatment", "doctor", "hospital", "symptom", "medicine"],
            "business": ["business", "company", "market", "economy", "financial", "investment", "stock", "trade"],
        }

        domain_scores = {}
        for domain, keywords in domain_patterns.items():
            score = sum(1 for kw in keywords if kw in combined_text)
            if score > 0:
                domain_scores[domain] = score

        if domain_scores:
            return max(domain_scores, key=domain_scores.get)
        return "general"

    def _detect_language(self, text: str) -> str:
        """Detect the language of the text.

        Args:
            text: Text to detect language for.

        Returns:
            Detected language code or 'en' as default.
        """
        try:
            from langdetect import detect
            if len(text) > 20:  # Need enough text for reliable detection
                return detect(text)
        except Exception:
            pass
        return "en"  # Default to English

    def get_preprocessing_stats(self, original: List[Document], processed: List[Document]) -> Dict[str, Any]:
        """Get statistics about preprocessing results.

        Args:
            original: Original documents.
            processed: Processed documents.

        Returns:
            Dictionary with preprocessing statistics.
        """
        removed = len(original) - len(processed)

        # Count question types
        question_types = {}
        difficulties = {}
        domains = {}
        languages = {}

        for doc in processed:
            qtype = doc.metadata.get("question_type", "unknown")
            question_types[qtype] = question_types.get(qtype, 0) + 1

            diff = doc.metadata.get("difficulty", "unknown")
            difficulties[diff] = difficulties.get(diff, 0) + 1

            domain = doc.metadata.get("domain", "unknown")
            domains[domain] = domains.get(domain, 0) + 1

            lang = doc.metadata.get("language", "unknown")
            languages[lang] = languages.get(lang, 0) + 1

        return {
            "original_count": len(original),
            "processed_count": len(processed),
            "removed_count": removed,
            "removal_rate": removed / len(original) if original else 0,
            "question_types": question_types,
            "difficulties": difficulties,
            "domains": domains,
            "languages": languages,
        }
