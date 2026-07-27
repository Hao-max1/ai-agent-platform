from __future__ import annotations

"""Redis connection and utility functions.

Provides:
- Async Redis client with connection pooling
- Common Redis operations (cache, session store, rate limiting, pub/sub)
- Graceful shutdown handling
"""

from typing import Any, Optional, Union

import redis.asyncio as aioredis

from src.common.config import settings

# Redis connection pool
_redis_pool: Optional[aioredis.ConnectionPool] = None
_redis_client: Optional[aioredis.Redis] = None


async def get_redis_pool() -> aioredis.ConnectionPool:
    """Get or create Redis connection pool."""
    global _redis_pool
    if _redis_pool is None:
        _redis_pool = aioredis.ConnectionPool.from_url(
            settings.redis.url,
            password=settings.redis.password,
            max_connections=settings.redis.max_connections,
            decode_responses=True,
        )
    return _redis_pool


async def get_redis() -> aioredis.Redis:
    """Get Redis client instance.

    Returns:
        Async Redis client connected to the configured Redis server.
    """
    global _redis_client
    if _redis_client is None:
        pool = await get_redis_pool()
        _redis_client = aioredis.Redis(connection_pool=pool)
    return _redis_client


async def close_redis() -> None:
    """Close Redis connections gracefully."""
    global _redis_client, _redis_pool
    if _redis_client is not None:
        await _redis_client.close()
        _redis_client = None
    if _redis_pool is not None:
        await _redis_pool.disconnect()
        _redis_pool = None


async def check_redis_connection() -> bool:
    """Check if Redis is reachable."""
    try:
        r = await get_redis()
        await r.ping()
        return True
    except Exception:
        return False


# ===== Caching Utilities =====


async def cache_get(key: str) -> Optional[str]:
    """Get a cached value."""
    r = await get_redis()
    return await r.get(key)


async def cache_set(
    key: str, value: Union[str, bytes], ttl: int = 3600
) -> None:
    """Set a cached value with TTL in seconds."""
    r = await get_redis()
    await r.set(key, value, ex=ttl)


async def cache_delete(key: str) -> None:
    """Delete a cached value."""
    r = await get_redis()
    await r.delete(key)


async def cache_exists(key: str) -> bool:
    """Check if a key exists in cache."""
    r = await get_redis()
    return await r.exists(key) > 0


# ===== Rate Limiting =====


async def check_rate_limit(
    key: str, max_requests: int, window_seconds: int = 1
) -> tuple[bool, int]:
    """Sliding window rate limiter.

    Args:
        key: Rate limit key (e.g., user_id or IP).
        max_requests: Maximum requests allowed in the window.
        window_seconds: Time window in seconds.

    Returns:
        Tuple of (allowed: bool, remaining: int).
    """
    r = await get_redis()
    now = await r.time()
    current = int(now[0])  # seconds

    # Use sorted set for sliding window
    pipe = r.pipeline()
    # Remove expired entries
    pipe.zremrangebyscore(key, 0, current - window_seconds)
    # Count current requests
    pipe.zcard(key)
    # Add current request
    pipe.zadd(key, {str(current): current})
    # Set expiry on the key
    pipe.expire(key, window_seconds + 1)

    _, count, _, _ = await pipe.execute()

    allowed = count <= max_requests
    remaining = max(0, max_requests - count)
    return allowed, remaining


# ===== Session Store =====


async def session_get(session_id: str) -> Optional[dict[str, Any]]:
    """Get session data from Redis."""
    import json

    r = await get_redis()
    data = await r.get(f"session:{session_id}")
    return json.loads(data) if data else None


async def session_set(
    session_id: str, data: dict[str, Any], ttl: int = 1800
) -> None:
    """Store session data in Redis with TTL."""
    import json

    r = await get_redis()
    await r.set(f"session:{session_id}", json.dumps(data, default=str), ex=ttl)


async def session_delete(session_id: str) -> None:
    """Delete session data from Redis."""
    r = await get_redis()
    await r.delete(f"session:{session_id}")
