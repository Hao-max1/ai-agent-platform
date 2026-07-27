from __future__ import annotations

"""Base adapter interface for all LLM inference backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator


@dataclass
class ChatMessage:
    """A single chat message."""

    role: str  # system, user, assistant, tool
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


@dataclass
class ChatChoice:
    """A single choice in a chat completion response."""

    index: int
    message: ChatMessage
    finish_reason: str | None = None  # stop, length, tool_calls


@dataclass
class TokenUsage:
    """Token usage information."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ChatResponse:
    """Complete chat completion response."""

    id: str
    model: str
    choices: list[ChatChoice]
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: int = 0


@dataclass
class EmbeddingResponse:
    """Embedding response."""

    embeddings: list[list[float]]
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass
class ModelInfo:
    """Model information from the inference server."""

    model_id: str
    max_context_length: int = 8192
    max_output_tokens: int = 2048
    supports_streaming: bool = True
    supports_tools: bool = True
    supports_vision: bool = False


@dataclass
class HealthStatus:
    """Health check result for a model instance."""

    is_healthy: bool
    model_id: str
    latency_ms: float = 0.0
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


class BaseLLMAdapter(ABC):
    """Abstract base for LLM inference engine adapters.

    Each adapter wraps a specific inference engine (vLLM, TGI, Ollama, etc.)
    and provides a unified interface for the LLM gateway.
    """

    def __init__(self, endpoint: str, api_key: str | None = None) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key

    @abstractmethod
    async def chat_completion(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """Send a chat completion request.

        Args:
            messages: Conversation messages.
            model: Model identifier.
            temperature: Sampling temperature (0-2).
            max_tokens: Maximum tokens in the response.
            tools: Available tools for function calling.
            tool_choice: Tool selection strategy ('auto', 'none', or specific).

        Returns:
            ChatResponse with the model's reply.
        """
        ...

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream a chat completion response.

        Yields content chunks as they arrive.
        """
        ...

    @abstractmethod
    async def create_embedding(
        self, texts: list[str], model: str | None = None
    ) -> EmbeddingResponse:
        """Create embeddings for input texts."""
        ...

    @abstractmethod
    async def get_model_info(self, model: str) -> ModelInfo:
        """Get information about a specific model."""
        ...

    @abstractmethod
    async def health_check(self) -> HealthStatus:
        """Check the health of the inference server."""
        ...
