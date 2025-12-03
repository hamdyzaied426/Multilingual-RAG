"""Prompt templates for RAG system."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from string import Template


@dataclass
class RAGPrompt:
    """A RAG prompt with template and metadata."""

    template: str
    system_prompt: Optional[str] = None
    name: str = ""
    description: str = ""
    variables: List[str] = field(default_factory=list)

    def format(self, **kwargs) -> str:
        """Format the prompt template with variables.

        Args:
            **kwargs: Variables to substitute in template.

        Returns:
            Formatted prompt string.
        """
        return Template(self.template).safe_substitute(**kwargs)

    def format_with_context(
        self,
        query: str,
        context: List[str],
        **kwargs,
    ) -> str:
        """Format prompt with query and context.

        Args:
            query: User query.
            context: List of context passages.
            **kwargs: Additional variables.

        Returns:
            Formatted prompt string.
        """
        context_str = "\n\n".join(
            f"[{i+1}] {passage}" for i, passage in enumerate(context)
        )
        return self.format(query=query, context=context_str, **kwargs)


class PromptTemplates:
    """Collection of prompt templates for the RAG system."""

    # Main RAG prompt
    RAG_ANSWER = RAGPrompt(
        name="rag_answer",
        description="Standard RAG prompt for answering questions",
        template="""Based on the following context, answer the question accurately and concisely.
If the context doesn't contain enough information to answer the question, say so.

Context:
$context

Question: $query

Answer:""",
        system_prompt="""You are a helpful assistant that answers questions based on provided context.
Always base your answers on the context given. If the context doesn't contain relevant information,
acknowledge this and provide what information you can. Be accurate and concise.""",
        variables=["query", "context"],
    )

    # Detailed RAG prompt
    RAG_DETAILED = RAGPrompt(
        name="rag_detailed",
        description="RAG prompt for detailed, comprehensive answers",
        template="""You are given several passages of text as context. Use them to provide a detailed,
comprehensive answer to the question.

Context passages:
$context

Question: $query

Instructions:
1. Analyze all provided context carefully
2. Synthesize information from multiple passages if relevant
3. Provide a well-structured, detailed answer
4. Cite which passage(s) support your answer when possible
5. If the context is insufficient, explain what's missing

Detailed Answer:""",
        system_prompt="""You are an expert assistant providing detailed, well-researched answers.
Your responses should be comprehensive, accurate, and well-organized.
Always cite your sources from the provided context.""",
        variables=["query", "context"],
    )

    # Concise RAG prompt
    RAG_CONCISE = RAGPrompt(
        name="rag_concise",
        description="RAG prompt for brief, direct answers",
        template="""Context:
$context

Question: $query

Provide a brief, direct answer in 1-2 sentences:""",
        system_prompt="You are a helpful assistant. Provide brief, accurate answers based on the context.",
        variables=["query", "context"],
    )

    # Multi-turn conversation prompt
    CONVERSATION = RAGPrompt(
        name="conversation",
        description="Prompt for multi-turn conversations with context",
        template="""Conversation history:
$history

Current context:
$context

Current question: $query

Based on the conversation history and current context, provide a helpful response:""",
        system_prompt="""You are a helpful assistant engaged in a conversation.
Consider the conversation history when responding. Be consistent with previous answers
and acknowledge when the user is following up on earlier topics.""",
        variables=["query", "context", "history"],
    )

    # Query expansion prompt
    QUERY_EXPANSION = RAGPrompt(
        name="query_expansion",
        description="Prompt for generating query variations",
        template="""Generate $num_variations alternative phrasings of the following question.
Each alternative should capture the same intent but use different words.
Return only the alternatives, one per line.

Original question: $query

Alternative phrasings:""",
        system_prompt="You are an assistant that generates alternative phrasings of questions.",
        variables=["query", "num_variations"],
    )

    # HyDE (Hypothetical Document Embeddings) prompt
    HYDE = RAGPrompt(
        name="hyde",
        description="Prompt for generating hypothetical documents",
        template="""Write a short, informative passage that would answer the following question.
The passage should be factual and read like it's from a reference document or encyclopedia.

Question: $query

Informative passage:""",
        system_prompt="You are an assistant that generates informative text passages.",
        variables=["query"],
    )

    # Answer validation prompt
    VALIDATION = RAGPrompt(
        name="validation",
        description="Prompt for validating answer quality",
        template="""Evaluate the following answer for quality and accuracy.

Question: $query

Context provided:
$context

Generated answer: $answer

Evaluate on these criteria (score 1-5):
1. Relevance: Does the answer address the question?
2. Accuracy: Is the answer consistent with the context?
3. Completeness: Does the answer fully address the question?
4. Clarity: Is the answer clear and well-written?

Provide your evaluation as JSON:
{{"relevance": X, "accuracy": X, "completeness": X, "clarity": X, "overall": X, "issues": []}}""",
        system_prompt="You are an assistant that evaluates answer quality.",
        variables=["query", "context", "answer"],
    )

    # Fallback response prompt
    FALLBACK = RAGPrompt(
        name="fallback",
        description="Prompt for generating fallback responses",
        template="""The following question could not be answered with high confidence from the available context.

Question: $query

Available context (may be incomplete or irrelevant):
$context

Generate a helpful response that:
1. Acknowledges the limitation
2. Provides any relevant information that IS available
3. Suggests how the user might find better information

Response:""",
        system_prompt="""You are a helpful assistant. When you cannot fully answer a question,
be transparent about limitations while still being as helpful as possible.""",
        variables=["query", "context"],
    )

    @classmethod
    def get_prompt(cls, name: str) -> Optional[RAGPrompt]:
        """Get a prompt template by name.

        Args:
            name: Name of the prompt template.

        Returns:
            RAGPrompt if found, None otherwise.
        """
        prompt_map = {
            "rag_answer": cls.RAG_ANSWER,
            "rag_detailed": cls.RAG_DETAILED,
            "rag_concise": cls.RAG_CONCISE,
            "conversation": cls.CONVERSATION,
            "query_expansion": cls.QUERY_EXPANSION,
            "hyde": cls.HYDE,
            "validation": cls.VALIDATION,
            "fallback": cls.FALLBACK,
        }
        return prompt_map.get(name)

    @classmethod
    def list_prompts(cls) -> List[Dict[str, str]]:
        """List all available prompt templates.

        Returns:
            List of prompt info dictionaries.
        """
        return [
            {"name": "rag_answer", "description": cls.RAG_ANSWER.description},
            {"name": "rag_detailed", "description": cls.RAG_DETAILED.description},
            {"name": "rag_concise", "description": cls.RAG_CONCISE.description},
            {"name": "conversation", "description": cls.CONVERSATION.description},
            {"name": "query_expansion", "description": cls.QUERY_EXPANSION.description},
            {"name": "hyde", "description": cls.HYDE.description},
            {"name": "validation", "description": cls.VALIDATION.description},
            {"name": "fallback", "description": cls.FALLBACK.description},
        ]


def format_conversation_history(
    history: List[Dict[str, str]],
    max_turns: int = 5,
) -> str:
    """Format conversation history for prompts.

    Args:
        history: List of conversation turns with 'role' and 'content'.
        max_turns: Maximum number of turns to include.

    Returns:
        Formatted history string.
    """
    recent = history[-max_turns:] if len(history) > max_turns else history

    formatted = []
    for turn in recent:
        role = turn.get("role", "user").capitalize()
        content = turn.get("content", "")
        formatted.append(f"{role}: {content}")

    return "\n".join(formatted)


def build_rag_prompt(
    query: str,
    context: List[str],
    prompt_type: str = "rag_answer",
    conversation_history: Optional[List[Dict[str, str]]] = None,
    **kwargs,
) -> tuple:
    """Build a complete RAG prompt.

    Args:
        query: User query.
        context: List of context passages.
        prompt_type: Type of prompt to use.
        conversation_history: Optional conversation history.
        **kwargs: Additional variables.

    Returns:
        Tuple of (formatted_prompt, system_prompt).
    """
    prompt_template = PromptTemplates.get_prompt(prompt_type)

    if prompt_template is None:
        prompt_template = PromptTemplates.RAG_ANSWER

    # Handle conversation prompts
    if prompt_type == "conversation" and conversation_history:
        history_str = format_conversation_history(conversation_history)
        formatted = prompt_template.format_with_context(
            query=query,
            context=context,
            history=history_str,
            **kwargs,
        )
    else:
        formatted = prompt_template.format_with_context(
            query=query,
            context=context,
            **kwargs,
        )

    return formatted, prompt_template.system_prompt
