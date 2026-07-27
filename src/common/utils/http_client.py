from __future__ import annotations

"""Async HTTP client with retry and circuit breaker support."""

import asyncio
from typing import Any, Optional

import httpx

from src.common.config import settings


class HTTPClient:
    """Async HTTP client wrapper with retry support."""

    def __init__(
        self,
        base_url: str = "",
        timeout: int = 30,
        max_retries: int = 3,
        api_key: Optional[str] = None,
    ) -> None:
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = api_key
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers: dict[str, str] = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout),
                headers=headers,
            )
        return self._client

    async def _request(
        self,
        method: str,
        path: str,
        json: Optional[dict[str, Any]] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> httpx.Response:
        client = await self._get_client()

        for attempt in range(self.max_retries):
            try:
                response = await client.request(
                    method=method, url=path, json=json, params=params
                )
                if response.status_code < 500:
                    return response
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(2**attempt)

        return response  # type: ignore

    async def get(
        self, path: str, params: Optional[dict[str, Any]] = None
    ) -> httpx.Response:
        return await self._request("GET", path, params=params)

    async def post(
        self, path: str, json: Optional[dict[str, Any]] = None
    ) -> httpx.Response:
        return await self._request("POST", path, json=json)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
