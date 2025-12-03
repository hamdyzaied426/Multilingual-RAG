"""Text chunking strategies for optimal retrieval."""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum

from .dataset_loader import Document


class ChunkingStrategy(str, Enum):
    """Available chunking strategies."""

    FIXED_SIZE = "fixed_size"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    SEMANTIC = "semantic"


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""

    id: str
    content: str
    document_id: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to dictionary."""
        return {
            "id": self.id,
            "content": self.content,
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        """Create chunk from dictionary."""
        return cls(
            id=data["id"],
            content=data["content"],
            document_id=data["document_id"],
            chunk_index=data["chunk_index"],
            start_char=data["start_char"],
            end_char=data["end_char"],
            metadata=data.get("metadata", {}),
        )


@dataclass
class ChunkerConfig:
    """Configuration for text chunking."""

    strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE
    chunk_size: int = 512
    chunk_overlap: int = 50
    min_chunk_size: int = 50
    include_question_in_chunk: bool = True
    preserve_sentences: bool = True


class TextChunker:
    """Chunker for splitting documents into smaller pieces for retrieval."""

    def __init__(self, config: Optional[ChunkerConfig] = None):
        """Initialize the chunker.

        Args:
            config: Chunking configuration. Uses defaults if None.
        """
        self.config = config or ChunkerConfig()

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """Chunk a list of documents.

        Args:
            documents: List of documents to chunk.

        Returns:
            List of chunks.
        """
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        return all_chunks

    def chunk_document(self, document: Document) -> List[Chunk]:
        """Chunk a single document.

        Args:
            document: Document to chunk.

        Returns:
            List of chunks from this document.
        """
        strategy = self.config.strategy

        if strategy == ChunkingStrategy.FIXED_SIZE:
            return self._fixed_size_chunk(document)
        elif strategy == ChunkingStrategy.SENTENCE:
            return self._sentence_chunk(document)
        elif strategy == ChunkingStrategy.PARAGRAPH:
            return self._paragraph_chunk(document)
        elif strategy == ChunkingStrategy.SEMANTIC:
            return self._semantic_chunk(document)
        else:
            return self._fixed_size_chunk(document)

    def _fixed_size_chunk(self, document: Document) -> List[Chunk]:
        """Split document into fixed-size chunks with overlap.

        Args:
            document: Document to chunk.

        Returns:
            List of fixed-size chunks.
        """
        content = document.content
        chunks = []

        # Optionally prepend question
        prefix = ""
        if self.config.include_question_in_chunk and document.question:
            prefix = f"Question: {document.question}\n\nContext: "

        # Calculate effective chunk size
        chunk_size = self.config.chunk_size
        overlap = self.config.chunk_overlap

        if self.config.preserve_sentences:
            return self._fixed_size_with_sentence_preservation(document, prefix)

        start = 0
        chunk_index = 0

        while start < len(content):
            end = min(start + chunk_size, len(content))

            chunk_content = prefix + content[start:end]

            # Skip if chunk is too small (unless it's the last chunk)
            if len(chunk_content) >= self.config.min_chunk_size or end == len(content):
                chunk = Chunk(
                    id=f"{document.id}_chunk_{chunk_index}",
                    content=chunk_content,
                    document_id=document.id,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                    metadata={
                        **document.metadata,
                        "question": document.question,
                        "chunking_strategy": ChunkingStrategy.FIXED_SIZE.value,
                    },
                )
                chunks.append(chunk)
                chunk_index += 1

            # Move start position
            start = end - overlap if end < len(content) else len(content)

        return chunks

    def _fixed_size_with_sentence_preservation(
        self, document: Document, prefix: str
    ) -> List[Chunk]:
        """Fixed-size chunking that tries to preserve sentence boundaries.

        Args:
            document: Document to chunk.
            prefix: Prefix to add to each chunk.

        Returns:
            List of chunks with preserved sentence boundaries.
        """
        content = document.content
        sentences = self._split_sentences(content)
        chunks = []

        current_chunk = prefix
        current_start = 0
        chunk_index = 0
        char_position = 0

        for sentence in sentences:
            sentence_with_space = sentence + " "

            # If adding this sentence exceeds chunk size
            if len(current_chunk) + len(sentence_with_space) > self.config.chunk_size:
                # Save current chunk if it has content beyond prefix
                if len(current_chunk) > len(prefix) + self.config.min_chunk_size:
                    chunk = Chunk(
                        id=f"{document.id}_chunk_{chunk_index}",
                        content=current_chunk.strip(),
                        document_id=document.id,
                        chunk_index=chunk_index,
                        start_char=current_start,
                        end_char=char_position,
                        metadata={
                            **document.metadata,
                            "question": document.question,
                            "chunking_strategy": ChunkingStrategy.FIXED_SIZE.value,
                        },
                    )
                    chunks.append(chunk)
                    chunk_index += 1

                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk, prefix)
                current_chunk = prefix + overlap_text
                current_start = max(0, char_position - len(overlap_text))

            current_chunk += sentence_with_space
            char_position += len(sentence_with_space)

        # Don't forget the last chunk
        if len(current_chunk) > len(prefix):
            chunk = Chunk(
                id=f"{document.id}_chunk_{chunk_index}",
                content=current_chunk.strip(),
                document_id=document.id,
                chunk_index=chunk_index,
                start_char=current_start,
                end_char=len(content),
                metadata={
                    **document.metadata,
                    "question": document.question,
                    "chunking_strategy": ChunkingStrategy.FIXED_SIZE.value,
                },
            )
            chunks.append(chunk)

        return chunks

    def _sentence_chunk(self, document: Document) -> List[Chunk]:
        """Split document into sentence-based chunks.

        Args:
            document: Document to chunk.

        Returns:
            List of sentence-based chunks.
        """
        content = document.content
        sentences = self._split_sentences(content)
        chunks = []

        prefix = ""
        if self.config.include_question_in_chunk and document.question:
            prefix = f"Question: {document.question}\n\nContext: "

        # Group sentences to reach target chunk size
        current_sentences = []
        current_length = len(prefix)
        chunk_index = 0
        start_char = 0
        current_char = 0

        for sentence in sentences:
            sentence_len = len(sentence) + 1  # +1 for space

            if current_length + sentence_len > self.config.chunk_size and current_sentences:
                # Create chunk from accumulated sentences
                chunk_content = prefix + " ".join(current_sentences)
                chunk = Chunk(
                    id=f"{document.id}_chunk_{chunk_index}",
                    content=chunk_content,
                    document_id=document.id,
                    chunk_index=chunk_index,
                    start_char=start_char,
                    end_char=current_char,
                    metadata={
                        **document.metadata,
                        "question": document.question,
                        "chunking_strategy": ChunkingStrategy.SENTENCE.value,
                        "sentence_count": len(current_sentences),
                    },
                )
                chunks.append(chunk)
                chunk_index += 1

                # Keep last sentence for overlap
                current_sentences = [current_sentences[-1]] if self.config.chunk_overlap > 0 else []
                current_length = len(prefix) + (len(current_sentences[0]) + 1 if current_sentences else 0)
                start_char = current_char - (len(current_sentences[0]) + 1 if current_sentences else 0)

            current_sentences.append(sentence)
            current_length += sentence_len
            current_char += sentence_len

        # Handle remaining sentences
        if current_sentences:
            chunk_content = prefix + " ".join(current_sentences)
            chunk = Chunk(
                id=f"{document.id}_chunk_{chunk_index}",
                content=chunk_content,
                document_id=document.id,
                chunk_index=chunk_index,
                start_char=start_char,
                end_char=len(content),
                metadata={
                    **document.metadata,
                    "question": document.question,
                    "chunking_strategy": ChunkingStrategy.SENTENCE.value,
                    "sentence_count": len(current_sentences),
                },
            )
            chunks.append(chunk)

        return chunks

    def _paragraph_chunk(self, document: Document) -> List[Chunk]:
        """Split document into paragraph-based chunks.

        Args:
            document: Document to chunk.

        Returns:
            List of paragraph-based chunks.
        """
        content = document.content
        paragraphs = self._split_paragraphs(content)
        chunks = []

        prefix = ""
        if self.config.include_question_in_chunk and document.question:
            prefix = f"Question: {document.question}\n\nContext: "

        current_paragraphs = []
        current_length = len(prefix)
        chunk_index = 0
        start_char = 0
        current_char = 0

        for paragraph in paragraphs:
            para_len = len(paragraph) + 2  # +2 for newlines

            if current_length + para_len > self.config.chunk_size and current_paragraphs:
                # Create chunk
                chunk_content = prefix + "\n\n".join(current_paragraphs)
                chunk = Chunk(
                    id=f"{document.id}_chunk_{chunk_index}",
                    content=chunk_content,
                    document_id=document.id,
                    chunk_index=chunk_index,
                    start_char=start_char,
                    end_char=current_char,
                    metadata={
                        **document.metadata,
                        "question": document.question,
                        "chunking_strategy": ChunkingStrategy.PARAGRAPH.value,
                        "paragraph_count": len(current_paragraphs),
                    },
                )
                chunks.append(chunk)
                chunk_index += 1

                current_paragraphs = []
                current_length = len(prefix)
                start_char = current_char

            current_paragraphs.append(paragraph)
            current_length += para_len
            current_char += para_len

        # Handle remaining paragraphs
        if current_paragraphs:
            chunk_content = prefix + "\n\n".join(current_paragraphs)
            chunk = Chunk(
                id=f"{document.id}_chunk_{chunk_index}",
                content=chunk_content,
                document_id=document.id,
                chunk_index=chunk_index,
                start_char=start_char,
                end_char=len(content),
                metadata={
                    **document.metadata,
                    "question": document.question,
                    "chunking_strategy": ChunkingStrategy.PARAGRAPH.value,
                    "paragraph_count": len(current_paragraphs),
                },
            )
            chunks.append(chunk)

        return chunks

    def _semantic_chunk(self, document: Document) -> List[Chunk]:
        """Split document using semantic boundaries.

        This is a simplified semantic chunking that uses paragraph
        boundaries with sentence-level refinement.

        Args:
            document: Document to chunk.

        Returns:
            List of semantically-aware chunks.
        """
        # For now, use paragraph chunking as base
        # In a full implementation, this would use embeddings to detect semantic shifts
        return self._paragraph_chunk(document)

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences.

        Args:
            text: Text to split.

        Returns:
            List of sentences.
        """
        # Simple sentence splitting (handles common cases)
        sentence_endings = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
        sentences = sentence_endings.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def _split_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs.

        Args:
            text: Text to split.

        Returns:
            List of paragraphs.
        """
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def _get_overlap_text(self, chunk: str, prefix: str) -> str:
        """Get overlap text from the end of a chunk.

        Args:
            chunk: Current chunk content.
            prefix: Prefix that was added to chunk.

        Returns:
            Text to use as overlap for next chunk.
        """
        content = chunk[len(prefix):] if chunk.startswith(prefix) else chunk
        if len(content) <= self.config.chunk_overlap:
            return content
        return content[-self.config.chunk_overlap:]

    def get_chunking_stats(self, chunks: List[Chunk]) -> Dict[str, Any]:
        """Get statistics about chunking results.

        Args:
            chunks: List of chunks to analyze.

        Returns:
            Dictionary with chunking statistics.
        """
        if not chunks:
            return {"total_chunks": 0}

        lengths = [len(c.content) for c in chunks]
        docs = set(c.document_id for c in chunks)

        return {
            "total_chunks": len(chunks),
            "unique_documents": len(docs),
            "avg_chunk_length": sum(lengths) / len(lengths),
            "max_chunk_length": max(lengths),
            "min_chunk_length": min(lengths),
            "chunks_per_document": len(chunks) / len(docs) if docs else 0,
        }
