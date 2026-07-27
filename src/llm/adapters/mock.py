from __future__ import annotations

"""Mock adapter for testing without a real LLM backend."""

import time
import uuid
from typing import Any, AsyncIterator

from src.llm.adapters.base import (
    BaseLLMAdapter,
    ChatChoice,
    ChatMessage,
    ChatResponse,
    EmbeddingResponse,
    HealthStatus,
    ModelInfo,
    TokenUsage,
)


class MockAdapter(BaseLLMAdapter):
    """Mock adapter that returns canned responses for testing."""

    def __init__(
        self,
        endpoint: str = "mock://",
        api_key: str | None = None,
        default_response: str = "This is a mock response from the AI agent.",
    ) -> None:
        super().__init__(endpoint, api_key)
        self.default_response = default_response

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
        return ChatResponse(
            id=f"mock-{uuid.uuid4().hex[:8]}",
            model=model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        content=self.default_response,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            latency_ms=10,
        )

    async def stream_chat(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        for word in self.default_response.split():
            yield word + " "

    async def create_embedding(
        self, texts: list[str], model: str | None = None
    ) -> EmbeddingResponse:
        return EmbeddingResponse(
            embeddings=[[0.1] * 1024 for _ in texts],
            model=model or "mock-embedding",
        )

    async def get_model_info(self, model: str) -> ModelInfo:
        return ModelInfo(model_id=model)

    async def health_check(self) -> HealthStatus:
        return HealthStatus(is_healthy=True, model_id="mock")
