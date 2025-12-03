"""Query expansion techniques for improved retrieval."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


class ExpansionMethod(str, Enum):
    """Available query expansion methods."""

    SYNONYM = "synonym"
    LLM = "llm"
    HYDE = "hyde"  # Hypothetical Document Embeddings
    NONE = "none"


@dataclass
class ExpansionConfig:
    """Configuration for query expansion."""

    method: ExpansionMethod = ExpansionMethod.NONE
    max_expansions: int = 3
    include_original: bool = True
    llm_client: Optional[Any] = None  # Will be set if LLM expansion is used


@dataclass
class ExpandedQuery:
    """Result of query expansion."""

    original: str
    expanded_queries: List[str] = field(default_factory=list)
    expansion_method: ExpansionMethod = ExpansionMethod.NONE
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_all_queries(self, include_original: bool = True) -> List[str]:
        """Get all queries including original if specified."""
        queries = list(self.expanded_queries)
        if include_original and self.original not in queries:
            queries.insert(0, self.original)
        return queries


class QueryExpander:
    """Expander for generating query variations."""

    # Simple synonym dictionary for common terms
    SYNONYMS = {
        "what": ["which", "describe"],
        "how": ["in what way", "by what means"],
        "why": ["for what reason", "what causes"],
        "best": ["top", "optimal", "recommended"],
        "create": ["make", "build", "generate"],
        "find": ["locate", "search", "discover"],
        "use": ["utilize", "employ", "apply"],
        "show": ["display", "present", "demonstrate"],
        "get": ["obtain", "retrieve", "acquire"],
        "change": ["modify", "alter", "update"],
        "remove": ["delete", "eliminate", "clear"],
        "add": ["insert", "include", "append"],
        "problem": ["issue", "error", "bug"],
        "solution": ["fix", "answer", "resolution"],
        "example": ["sample", "instance", "demonstration"],
        "different": ["various", "distinct", "alternative"],
    }

    def __init__(self, config: Optional[ExpansionConfig] = None):
        """Initialize the query expander.

        Args:
            config: Expansion configuration. Uses defaults if None.
        """
        self.config = config or ExpansionConfig()

    def expand(self, query: str) -> ExpandedQuery:
        """Expand a query using configured method.

        Args:
            query: Query to expand.

        Returns:
            ExpandedQuery object with expansions.
        """
        if self.config.method == ExpansionMethod.NONE:
            return ExpandedQuery(
                original=query,
                expanded_queries=[query],
                expansion_method=ExpansionMethod.NONE,
            )

        if self.config.method == ExpansionMethod.SYNONYM:
            return self._synonym_expansion(query)
        elif self.config.method == ExpansionMethod.LLM:
            return self._llm_expansion(query)
        elif self.config.method == ExpansionMethod.HYDE:
            return self._hyde_expansion(query)
        else:
            return ExpandedQuery(
                original=query,
                expanded_queries=[query],
                expansion_method=ExpansionMethod.NONE,
            )

    def _synonym_expansion(self, query: str) -> ExpandedQuery:
        """Expand query using synonyms.

        Args:
            query: Query to expand.

        Returns:
            ExpandedQuery with synonym-based expansions.
        """
        expanded = []
        query_lower = query.lower()

        # Find and replace synonyms
        for word, synonyms in self.SYNONYMS.items():
            if word in query_lower:
                for syn in synonyms[: self.config.max_expansions]:
                    # Create variation
                    variation = query_lower.replace(word, syn)
                    if variation != query_lower and variation not in expanded:
                        expanded.append(variation)

                    if len(expanded) >= self.config.max_expansions:
                        break

            if len(expanded) >= self.config.max_expansions:
                break

        # If no expansions found, return original
        if not expanded:
            expanded = [query]

        return ExpandedQuery(
            original=query,
            expanded_queries=expanded,
            expansion_method=ExpansionMethod.SYNONYM,
            metadata={"num_expansions": len(expanded)},
        )

    def _llm_expansion(self, query: str) -> ExpandedQuery:
        """Expand query using LLM.

        Args:
            query: Query to expand.

        Returns:
            ExpandedQuery with LLM-generated expansions.
        """
        if self.config.llm_client is None:
            return ExpandedQuery(
                original=query,
                expanded_queries=[query],
                expansion_method=ExpansionMethod.LLM,
                metadata={"error": "LLM client not configured"},
            )

        try:
            # Generate expansion prompt
            prompt = self._get_expansion_prompt(query)

            # Call LLM (assuming llm_client has a generate method)
            response = self.config.llm_client.generate(prompt)

            # Parse expansions from response
            expansions = self._parse_llm_expansions(response)

            return ExpandedQuery(
                original=query,
                expanded_queries=expansions[: self.config.max_expansions],
                expansion_method=ExpansionMethod.LLM,
                metadata={"raw_response": response},
            )

        except Exception as e:
            return ExpandedQuery(
                original=query,
                expanded_queries=[query],
                expansion_method=ExpansionMethod.LLM,
                metadata={"error": str(e)},
            )

    def _hyde_expansion(self, query: str) -> ExpandedQuery:
        """Generate hypothetical document for query (HyDE).

        Args:
            query: Query to expand.

        Returns:
            ExpandedQuery with hypothetical document.
        """
        if self.config.llm_client is None:
            return ExpandedQuery(
                original=query,
                expanded_queries=[query],
                expansion_method=ExpansionMethod.HYDE,
                metadata={"error": "LLM client not configured"},
            )

        try:
            # Generate HyDE prompt
            prompt = self._get_hyde_prompt(query)

            # Call LLM
            hypothetical_doc = self.config.llm_client.generate(prompt)

            return ExpandedQuery(
                original=query,
                expanded_queries=[hypothetical_doc],
                expansion_method=ExpansionMethod.HYDE,
                metadata={"hypothetical_document": hypothetical_doc},
            )

        except Exception as e:
            return ExpandedQuery(
                original=query,
                expanded_queries=[query],
                expansion_method=ExpansionMethod.HYDE,
                metadata={"error": str(e)},
            )

    def _get_expansion_prompt(self, query: str) -> str:
        """Generate prompt for LLM query expansion.

        Args:
            query: Original query.

        Returns:
            Prompt string.
        """
        return f"""Generate {self.config.max_expansions} alternative phrasings of the following question.
Each alternative should capture the same intent but use different words.
Return only the alternatives, one per line.

Original question: {query}

Alternative phrasings:"""

    def _get_hyde_prompt(self, query: str) -> str:
        """Generate prompt for HyDE (Hypothetical Document Embeddings).

        Args:
            query: Original query.

        Returns:
            Prompt string for generating hypothetical document.
        """
        return f"""Write a short passage that would answer the following question.
The passage should be informative and factual, as if from a reference document.

Question: {query}

Answer passage:"""

    def _parse_llm_expansions(self, response: str) -> List[str]:
        """Parse LLM response to extract query expansions.

        Args:
            response: LLM response text.

        Returns:
            List of expanded queries.
        """
        # Split by newlines and clean
        lines = response.strip().split("\n")
        expansions = []

        for line in lines:
            # Clean line
            cleaned = line.strip()

            # Remove numbering (e.g., "1.", "1)", "-")
            cleaned = cleaned.lstrip("0123456789.-) ")

            if cleaned and len(cleaned) > 5:
                expansions.append(cleaned)

        return expansions

    def multi_query_expand(
        self,
        query: str,
        num_variations: int = 3,
    ) -> List[str]:
        """Generate multiple query variations for multi-query retrieval.

        Args:
            query: Original query.
            num_variations: Number of variations to generate.

        Returns:
            List of query variations.
        """
        # Start with original
        queries = [query]

        # Add synonym variations
        synonym_result = self._synonym_expansion(query)
        queries.extend(synonym_result.expanded_queries)

        # Add structural variations
        structural = self._generate_structural_variations(query)
        queries.extend(structural)

        # Return unique queries
        seen = set()
        unique_queries = []
        for q in queries:
            q_lower = q.lower()
            if q_lower not in seen:
                seen.add(q_lower)
                unique_queries.append(q)

        return unique_queries[:num_variations]

    def _generate_structural_variations(self, query: str) -> List[str]:
        """Generate structural variations of query.

        Args:
            query: Original query.

        Returns:
            List of structural variations.
        """
        variations = []
        query_lower = query.lower()

        # Question to statement
        if query_lower.startswith("what is"):
            statement = query_lower.replace("what is", "information about", 1)
            variations.append(statement.strip("?").strip())

        if query_lower.startswith("how to"):
            statement = query_lower.replace("how to", "steps to", 1)
            variations.append(statement.strip("?").strip())

        if query_lower.startswith("why"):
            statement = query_lower.replace("why", "the reason", 1)
            variations.append(statement.strip("?").strip())

        # Add "explain" prefix
        if not query_lower.startswith(("explain", "describe", "what")):
            variations.append(f"explain {query.strip('?').strip()}")

        return variations
