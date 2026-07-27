from __future__ import annotations

"""vLLM adapter - high performance LLM inference engine.

vLLM provides:
- PagedAttention for efficient KV cache management
- Continuous batching for high throughput
- OpenAI-compatible API
"""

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


class VLLMAdapter(BaseLLMAdapter):
    """Adapter for vLLM inference engine (OpenAI-compatible API)."""

    def __init__(
        self,
        endpoint: str,
        api_key: str | None = None,
        timeout: int = 300,
    ) -> None:
        super().__init__(endpoint, api_key)
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers: dict[str, str] = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.endpoint,
                timeout=httpx.Timeout(self.timeout),
                headers=headers,
            )
        return self._client

    def _build_request(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None,
        stream: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build OpenAI-compatible request body."""
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    **({"name": m.name} if m.name else {}),
                    **(
                        {"tool_calls": m.tool_calls}
                        if m.tool_calls
                        else {}
                    ),
                    **(
                        {"tool_call_id": m.tool_call_id}
                        if m.tool_call_id
                        else {}
                    ),
                }
                for m in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
        body.update(kwargs)
        return body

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
        body = self._build_request(
            messages, model, temperature, max_tokens, tools, tool_choice, **kwargs
        )

        start = time.monotonic()
        response = await client.post("/chat/completions", json=body)
        latency = int((time.monotonic() - start) * 1000)

        if response.status_code != 200:
            raise RuntimeError(
                f"vLLM request failed ({response.status_code}): {response.text}"
            )

        data = response.json()
        return ChatResponse(
            id=data["id"],
            model=data["model"],
            choices=[
                ChatChoice(
                    index=c["index"],
                    message=ChatMessage(**c["message"]),
                    finish_reason=c.get("finish_reason"),
                )
                for c in data["choices"]
            ],
            usage=TokenUsage(**data.get("usage", {})),
            latency_ms=latency,
        )

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        client = await self._get_client()
        body = self._build_request(
            messages, model, temperature, max_tokens, tools, None, stream=True, **kwargs
        )

        async with client.stream("POST", "/chat/completions", json=body) as response:
            if response.status_code != 200:
                raise RuntimeError(f"vLLM stream failed: {await response.aread()}")

            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[len("data: "):]
                    if data_str.strip() == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if chunk["choices"] and chunk["choices"][0].get("delta", {}).get(
                        "content"
                    ):
                        yield chunk["choices"][0]["delta"]["content"]

    async def create_embedding(
        self, texts: list[str], model: str | None = None
    ) -> EmbeddingResponse:
        client = await self._get_client()
        response = await client.post(
            "/embeddings",
            json={
                "model": model or "bge-large-zh-v1.5",
                "input": texts,
            },
        )
        if response.status_code != 200:
            raise RuntimeError(f"Embedding failed: {response.text}")

        data = response.json()
        return EmbeddingResponse(
            embeddings=[d["embedding"] for d in data["data"]],
            model=data["model"],
            usage=TokenUsage(**data.get("usage", {})),
        )

    async def get_model_info(self, model: str) -> ModelInfo:
        client = await self._get_client()
        response = await client.get("/models")
        if response.status_code != 200:
            raise RuntimeError(f"Failed to list models: {response.text}")

        models = response.json()["data"]
        return ModelInfo(
            model_id=model,
            max_context_length=32768,
            max_output_tokens=4096,
            supports_streaming=True,
            supports_tools=True,
        )

    async def health_check(self) -> HealthStatus:
        try:
            start = time.monotonic()
            client = await self._get_client()
            response = await client.get("/models")
            latency = (time.monotonic() - start) * 1000

            if response.status_code == 200:
                return HealthStatus(
                    is_healthy=True,
                    model_id="vllm",
                    latency_ms=latency,
                    details={"models": len(response.json().get("data", []))},
                )
            return HealthStatus(
                is_healthy=False,
                model_id="vllm",
                error=f"HTTP {response.status_code}",
            )
        except Exception as e:
            return HealthStatus(is_healthy=False, model_id="vllm", error=str(e))

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
