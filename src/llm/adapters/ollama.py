from __future__ import annotations

"""Ollama adapter for local LLM inference."""

import json
import time
from typing import Any, AsyncIterator

import httpx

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


class OllamaAdapter(BaseLLMAdapter):
    """Adapter for Ollama local inference server."""

    def __init__(
        self, endpoint: str, api_key: str | None = None, timeout: int = 300
    ) -> None:
        super().__init__(endpoint, api_key)
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.endpoint,
                timeout=httpx.Timeout(self.timeout),
            )
        return self._client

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
        client = await self._get_client()
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }

        start = time.monotonic()
        response = await client.post("/api/chat", json=body)
        latency = int((time.monotonic() - start) * 1000)

        if response.status_code != 200:
            raise RuntimeError(f"Ollama request failed: {response.text}")

        data = response.json()
        return ChatResponse(
            id=f"ollama-{int(start)}",
            model=model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        content=data["message"]["content"],
                    ),
                    finish_reason="stop",
                )
            ],
            usage=TokenUsage(
                prompt_tokens=data.get("prompt_eval_count", 0),
                completion_tokens=data.get("eval_count", 0),
                total_tokens=data.get("prompt_eval_count", 0)
                + data.get("eval_count", 0),
            ),
            latency_ms=latency,
        )

    async def stream_chat(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        client = await self._get_client()
        body = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }

        async with client.stream("POST", "/api/chat", json=body) as response:
            async for line in response.aiter_lines():
                if line:
                    chunk = json.loads(line)
                    if chunk.get("message", {}).get("content"):
                        yield chunk["message"]["content"]

    async def create_embedding(
        self, texts: list[str], model: str | None = None
    ) -> EmbeddingResponse:
        client = await self._get_client()
        # Ollama embeds one text at a time
        embeddings = []
        for text in texts:
            response = await client.post(
                "/api/embeddings",
                json={"model": model or "nomic-embed-text", "prompt": text},
            )
            if response.status_code != 200:
                raise RuntimeError(f"Ollama embedding failed: {response.text}")
            embeddings.append(response.json()["embedding"])

        return EmbeddingResponse(embeddings=embeddings, model=model or "")

    async def get_model_info(self, model: str) -> ModelInfo:
        client = await self._get_client()
        response = await client.get("/api/show", params={"name": model})
        if response.status_code != 200:
            raise RuntimeError(f"Failed: {response.text}")
        return ModelInfo(model_id=model)

    async def health_check(self) -> HealthStatus:
        try:
            start = time.monotonic()
            client = await self._get_client()
            response = await client.get("/api/tags")
            latency = (time.monotonic() - start) * 1000
            return HealthStatus(
                is_healthy=response.status_code == 200,
                model_id="ollama",
                latency_ms=latency,
            )
        except Exception as e:
            return HealthStatus(is_healthy=False, model_id="ollama", error=str(e))

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
