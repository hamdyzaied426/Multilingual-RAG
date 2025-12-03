"""Dataset loader for Natural Questions dataset."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Iterator
import pandas as pd

from ..config import get_settings


@dataclass
class Document:
    """Represents a document in the RAG system."""

    id: str
    content: str
    question: str
    short_answer: Optional[str] = None
    long_answer: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary."""
        return {
            "id": self.id,
            "content": self.content,
            "question": self.question,
            "short_answer": self.short_answer,
            "long_answer": self.long_answer,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        """Create document from dictionary."""
        return cls(
            id=data["id"],
            content=data["content"],
            question=data["question"],
            short_answer=data.get("short_answer"),
            long_answer=data.get("long_answer"),
            metadata=data.get("metadata", {}),
        )


class DatasetLoader:
    """Loader for Natural Questions dataset from Kaggle."""

    def __init__(self, data_path: Optional[Path] = None):
        """Initialize the dataset loader.

        Args:
            data_path: Path to the dataset file. If None, uses default from settings.
        """
        settings = get_settings()
        self.data_path = data_path or settings.raw_data_dir
        self.documents: List[Document] = []

    def load_csv(self, filename: str = "natural_questions.csv") -> List[Document]:
        """Load dataset from CSV file.

        Args:
            filename: Name of the CSV file.

        Returns:
            List of Document objects.
        """
        filepath = self.data_path / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset file not found: {filepath}")

        df = pd.read_csv(filepath)
        self.documents = self._parse_dataframe(df, filename)
        return self.documents

    def load_json(self, filename: str = "natural_questions.json") -> List[Document]:
        """Load dataset from JSON file.

        Args:
            filename: Name of the JSON file.

        Returns:
            List of Document objects.
        """
        filepath = self.data_path / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.documents = [
            self._create_document(item, idx) for idx, item in enumerate(data)
        ]
        return self.documents

    def load_jsonl(self, filename: str = "natural_questions.jsonl") -> List[Document]:
        """Load dataset from JSONL file (one JSON per line).

        Args:
            filename: Name of the JSONL file.

        Returns:
            List of Document objects.
        """
        filepath = self.data_path / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset file not found: {filepath}")

        self.documents = []
        with open(filepath, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if line.strip():
                    item = json.loads(line)
                    self.documents.append(self._create_document(item, idx))

        return self.documents

    def _parse_dataframe(self, df: pd.DataFrame, filename: str = "unknown") -> List[Document]:
        """Parse pandas DataFrame into Document objects.

        Args:
            df: DataFrame with question-answer data.
            filename: Name of the source file.

        Returns:
            List of Document objects.
        """
        documents = []

        # Try to identify columns (handle various column naming conventions)
        question_col = self._find_column(df, ["question", "query", "text", "question_text"])
        answer_col = self._find_column(df, ["answer", "short_answer", "short_answers", "response", "answer_text"])
        long_answer_col = self._find_column(df, ["long_answer", "long_answers", "context", "document", "passage"])

        if question_col is None:
            raise ValueError("Could not find question column in dataset")

        for idx, row in df.iterrows():
            question = str(row[question_col]) if pd.notna(row[question_col]) else ""

            short_answer = None
            if answer_col and pd.notna(row.get(answer_col)):
                short_answer = str(row[answer_col])

            long_answer = None
            if long_answer_col and pd.notna(row.get(long_answer_col)):
                long_answer = str(row[long_answer_col])

            # Content is the long answer if available, otherwise short answer
            content = long_answer or short_answer or question

            doc = Document(
                id=f"doc_{idx}",
                content=content,
                question=question,
                short_answer=short_answer,
                long_answer=long_answer,
                metadata={
                    "source": "natural_questions",
                    "source_file": filename,
                    "index": idx,
                },
            )
            documents.append(doc)

        return documents

    def _create_document(self, item: Dict[str, Any], idx: int) -> Document:
        """Create a Document from a dictionary item.

        Args:
            item: Dictionary containing document data.
            idx: Index of the document.

        Returns:
            Document object.
        """
        # Handle various JSON structures
        question = item.get("question", item.get("query", item.get("question_text", "")))
        short_answer = item.get("short_answer", item.get("answer", item.get("short_answers")))
        long_answer = item.get("long_answer", item.get("context", item.get("document_text")))

        # Handle list-type answers
        if isinstance(short_answer, list):
            short_answer = " ".join(str(a) for a in short_answer if a)
        if isinstance(long_answer, list):
            long_answer = " ".join(str(a) for a in long_answer if a)

        content = long_answer or short_answer or question

        return Document(
            id=item.get("id", f"doc_{idx}"),
            content=str(content) if content else "",
            question=str(question) if question else "",
            short_answer=str(short_answer) if short_answer else None,
            long_answer=str(long_answer) if long_answer else None,
            metadata={
                "source": "natural_questions",
                "index": idx,
                **{k: v for k, v in item.items() if k not in ["question", "answer", "short_answer", "long_answer", "context", "id"]},
            },
        )

    def _find_column(self, df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        """Find a column in DataFrame from a list of candidate names.

        Args:
            df: DataFrame to search.
            candidates: List of possible column names.

        Returns:
            The found column name or None.
        """
        df_columns_lower = {col.lower(): col for col in df.columns}
        for candidate in candidates:
            if candidate.lower() in df_columns_lower:
                return df_columns_lower[candidate.lower()]
        return None

    def iter_documents(self, batch_size: int = 100) -> Iterator[List[Document]]:
        """Iterate over documents in batches.

        Args:
            batch_size: Number of documents per batch.

        Yields:
            Batches of Document objects.
        """
        for i in range(0, len(self.documents), batch_size):
            yield self.documents[i : i + batch_size]

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the loaded dataset.

        Returns:
            Dictionary with dataset statistics.
        """
        if not self.documents:
            return {"total_documents": 0}

        content_lengths = [len(doc.content) for doc in self.documents]
        question_lengths = [len(doc.question) for doc in self.documents]

        return {
            "total_documents": len(self.documents),
            "with_short_answer": sum(1 for doc in self.documents if doc.short_answer),
            "with_long_answer": sum(1 for doc in self.documents if doc.long_answer),
            "avg_content_length": sum(content_lengths) / len(content_lengths),
            "max_content_length": max(content_lengths),
            "min_content_length": min(content_lengths),
            "avg_question_length": sum(question_lengths) / len(question_lengths),
        }

    def save_processed(self, filepath: Path) -> None:
        """Save processed documents to JSON file.

        Args:
            filepath: Path to save the processed documents.
        """
        data = [doc.to_dict() for doc in self.documents]
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load_processed(self, filepath: Path) -> List[Document]:
        """Load previously processed documents from JSON file.

        Args:
            filepath: Path to the processed documents file.

        Returns:
            List of Document objects.
        """
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.documents = [Document.from_dict(item) for item in data]
        return self.documents
