from __future__ import annotations

"""Multi-level rate limiting for LLM gateway.

Provides three tiers of rate limiting:
1. Global: system-wide request throughput
2. User/Tenant: per-user or per-tenant limits
3. Model: per-model-instance concurrency limits
"""

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum


class LimitScope(str, Enum):
    GLOBAL = "global"
    TENANT = "tenant"
    USER = "user"
    MODEL = "model"


@dataclass
class RateLimitConfig:
    """Configuration for a rate limit rule."""

    scope: LimitScope
    max_requests: int
    window_seconds: float = 1.0
    enabled: bool = True


class TokenBucket:
    """Token bucket rate limiter implementation."""

    def __init__(self, rate: float, capacity: int | None = None) -> None:
        self.rate = rate  # tokens per second
        self.capacity = capacity or int(rate)
        self.tokens = float(self.capacity)
        self.last_refill = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.last_refill = now

    def consume(self, tokens: int = 1) -> bool:
        """Try to consume tokens. Returns True if allowed."""
        self._refill()
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

    @property
    def available(self) -> float:
        self._refill()
        return self.tokens


class SlidingWindowLimiter:
    """Sliding window rate limiter using in-memory tracking."""

    def __init__(self, max_requests: int, window_seconds: float = 1.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._windows: dict[str, list[float]] = defaultdict(list)

    def is_allowed(self, key: str) -> tuple[bool, int]:
        """Check if request is allowed for the given key.

        Returns:
            Tuple of (allowed, remaining_requests).
        """
        now = time.monotonic()
        window = self._windows[key]

        # Remove expired entries
        cutoff = now - self.window_seconds
        while window and window[0] < cutoff:
            window.pop(0)

        if len(window) < self.max_requests:
            window.append(now)
            return True, self.max_requests - len(window)
        return False, 0


class RateLimiter:
    """Multi-level rate limiter for the LLM gateway."""

    def __init__(self, global_qps: int = 1000, default_user_qps: int = 10) -> None:
        self.global_bucket = TokenBucket(rate=global_qps, capacity=global_qps * 2)
        self.user_limiter = SlidingWindowLimiter(default_user_qps)
        self.tenant_limiters: dict[str, SlidingWindowLimiter] = {}
        self._model_semaphores: dict[str, asyncio.Semaphore] = {}

    async def acquire(self, scope: LimitScope, key: str = "") -> bool:
        """Check rate limit at the specified scope.

        Args:
            scope: The limit scope to check.
            key: Key for scoped limits (tenant_id, user_id, model_name).

        Returns:
            True if the request is allowed.
        """
        if scope == LimitScope.GLOBAL:
            return self.global_bucket.consume()

        if scope == LimitScope.USER:
            allowed, _ = self.user_limiter.is_allowed(key)
            return allowed

        if scope == LimitScope.TENANT:
            if key not in self.tenant_limiters:
                self.tenant_limiters[key] = SlidingWindowLimiter(100, 1.0)
            allowed, _ = self.tenant_limiters[key].is_allowed(key)
            return allowed

        return True

    async def acquire_model(self, model_name: str) -> bool:
        """Acquire a model concurrency slot. Non-blocking."""
        if model_name not in self._model_semaphores:
            self._model_semaphores[model_name] = asyncio.Semaphore(10)
        return self._model_semaphores[model_name].locked() is False

    async def release_model(self, model_name: str) -> None:
        """Release a model concurrency slot."""
        if model_name in self._model_semaphores:
            self._model_semaphores[model_name].release()
