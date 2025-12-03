"""LLM client for answer generation using Groq API."""

import asyncio
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, AsyncIterator
import time

from ..config import get_settings


@dataclass
class LLMResponse:
    """Response from LLM generation."""

    content: str
    model: str
    usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "model": self.model,
            "usage": self.usage,
            "latency_ms": self.latency_ms,
            "metadata": self.metadata,
        }


class LLMClient:
    """Client for LLM API (Groq) interactions."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        timeout: float = 30.0,
    ):
        """Initialize the LLM client.

        Args:
            api_key: Groq API key. If None, uses settings.
            model: Model to use. If None, uses settings.
            max_retries: Maximum number of retries on failure.
            timeout: Request timeout in seconds.
        """
        settings = get_settings()

        self.api_key = api_key or settings.groq_api_key
        self.model = model or settings.llm_model
        self.max_retries = max_retries
        self.timeout = timeout

        self._client = None
        self._async_client = None

    @property
    def client(self):
        """Lazy load synchronous Groq client."""
        if self._client is None:
            from groq import Groq
            self._client = Groq(api_key=self.api_key)
        return self._client

    @property
    def async_client(self):
        """Lazy load async Groq client."""
        if self._async_client is None:
            from groq import AsyncGroq
            self._async_client = AsyncGroq(api_key=self.api_key)
        return self._async_client

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        """Generate a response from the LLM.

        Args:
            prompt: User prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stop: Optional stop sequences.

        Returns:
            LLMResponse object.
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        start_time = time.time()

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stop=stop,
                )

                latency_ms = (time.time() - start_time) * 1000

                return LLMResponse(
                    content=response.choices[0].message.content,
                    model=response.model,
                    usage={
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    },
                    latency_ms=latency_ms,
                    metadata={"attempt": attempt + 1},
                )

            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"LLM generation failed after {self.max_retries} attempts: {e}")
                time.sleep(2 ** attempt)  # Exponential backoff

        raise RuntimeError("LLM generation failed")

    async def agenerate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        """Async generate a response from the LLM.

        Args:
            prompt: User prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stop: Optional stop sequences.

        Returns:
            LLMResponse object.
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        start_time = time.time()

        for attempt in range(self.max_retries):
            try:
                response = await self.async_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stop=stop,
                )

                latency_ms = (time.time() - start_time) * 1000

                return LLMResponse(
                    content=response.choices[0].message.content,
                    model=response.model,
                    usage={
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    },
                    latency_ms=latency_ms,
                    metadata={"attempt": attempt + 1},
                )

            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"LLM generation failed after {self.max_retries} attempts: {e}")
                await asyncio.sleep(2 ** attempt)

        raise RuntimeError("LLM generation failed")

    def generate_with_context(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Generate a response with retrieved context.

        Args:
            query: User query.
            context: List of context passages.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            LLMResponse object.
        """
        # Format context
        context_str = "\n\n".join(
            f"[{i+1}] {passage}" for i, passage in enumerate(context)
        )

        # Build prompt
        prompt = f"""Based on the following context, answer the question.

Context:
{context_str}

Question: {query}

Answer:"""

        return self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def agenerate_with_context(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Async generate a response with retrieved context.

        Args:
            query: User query.
            context: List of context passages.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            LLMResponse object.
        """
        context_str = "\n\n".join(
            f"[{i+1}] {passage}" for i, passage in enumerate(context)
        )

        prompt = f"""Based on the following context, answer the question.

Context:
{context_str}

Question: {query}

Answer:"""

        return await self.agenerate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def astream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Stream response tokens asynchronously.

        Args:
            prompt: User prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Yields:
            Response tokens as they are generated.
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        stream = await self.async_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def validate_response(
        self,
        response: str,
        query: str,
        context: List[str],
    ) -> Dict[str, Any]:
        """Validate response quality.

        Args:
            response: Generated response.
            query: Original query.
            context: Retrieved context.

        Returns:
            Validation results dictionary.
        """
        # Basic validation heuristics
        validation = {
            "is_valid": True,
            "confidence": 1.0,
            "issues": [],
        }

        # Check for empty or too short response
        if not response or len(response.strip()) < 10:
            validation["is_valid"] = False
            validation["confidence"] = 0.0
            validation["issues"].append("Response is too short")
            return validation

        # Check for "I don't know" type responses
        uncertain_phrases = [
            "i don't know",
            "i'm not sure",
            "i cannot find",
            "no information",
            "not mentioned",
            "unable to determine",
        ]

        response_lower = response.lower()
        for phrase in uncertain_phrases:
            if phrase in response_lower:
                validation["confidence"] *= 0.5
                validation["issues"].append(f"Contains uncertain language: '{phrase}'")

        # Check if response seems to use context
        context_text = " ".join(context).lower()
        response_words = set(response_lower.split())
        context_words = set(context_text.split())
        overlap = len(response_words & context_words)

        if overlap < 5:
            validation["confidence"] *= 0.7
            validation["issues"].append("Low overlap with context")

        # Set validity based on confidence
        if validation["confidence"] < 0.3:
            validation["is_valid"] = False

        return validation

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the configured model.

        Returns:
            Dictionary with model information.
        """
        return {
            "model": self.model,
            "max_retries": self.max_retries,
            "timeout": self.timeout,
            "api_configured": bool(self.api_key),
        }
