from __future__ import annotations

"""Memory Manager - coordinates three-tier memory system.

Tiers:
1. Working Memory (Redis, TTL 30min) - current conversation context
2. Short-term Memory (Redis, TTL 24h) - session summaries and topics
3. Long-term Memory (PostgreSQL + Vector) - user profiles, facts, history
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from src.common.config import settings


@dataclass
class MemoryContext:
    """Assembled memory context for an LLM call."""

    system_prompt: str = ""
    recent_messages: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    user_profile: dict[str, Any] = field(default_factory=dict)
    key_facts: list[str] = field(default_factory=list)
    estimated_tokens: int = 0


class MemoryManager:
    """Coordinates working, short-term, and long-term memory.

    Provides a unified interface for reading and writing memory at all tiers,
    with automatic compression when context windows get full.
    """

    def __init__(
        self,
        redis_client: Any = None,
        db_session_factory: Any = None,
        vector_store: Any = None,
        max_working_messages: int = 20,
        max_context_tokens: int = 6000,
        compression_trigger_pct: float = 0.7,
    ) -> None:
        self.redis = redis_client
        self.db_factory = db_session_factory
        self.vector_store = vector_store
        self.max_working_messages = max_working_messages
        self.max_context_tokens = max_context_tokens
        self.compression_trigger_pct = compression_trigger_pct

    async def load_context(
        self,
        session_id: str,
        user_id: str,
        tenant_id: str,
        system_prompt: str = "",
    ) -> MemoryContext:
        """Load full memory context for a session.

        Assembles working memory (recent messages), short-term memory
        (session summaries), and long-term memory (user profile, facts).
        """
        context = MemoryContext(system_prompt=system_prompt)

        # Load working memory (recent messages)
        context.recent_messages = await self._load_working_memory(session_id)

        # Load short-term memory (summary)
        context.summary = await self._load_short_term_summary(session_id)

        # Load long-term memory (user profile + facts)
        context.user_profile = await self._load_user_profile(user_id)
        context.key_facts = await self._load_user_facts(user_id, tenant_id)

        # Estimate token usage
        context.estimated_tokens = self._estimate_tokens(context)

        return context

    async def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Save a message to working memory and trigger compression if needed."""
        key = f"working:{session_id}"
        message = {
            "role": role,
            "content": content,
            "timestamp": time.time(),
            "metadata": metadata or {},
        }

        if self.redis:
            # Push to list
            await self.redis.rpush(key, json.dumps(message, default=str))
            # Trim to max size
            await self.redis.ltrim(key, -self.max_working_messages, -1)
            # Set TTL
            await self.redis.expire(key, 1800)  # 30 minutes

            # Check if compression needed
            msg_count = await self.redis.llen(key)
            if msg_count > self.max_working_messages * self.compression_trigger_pct:
                await self._compress_working_memory(session_id)

    async def save_user_fact(
        self,
        user_id: str,
        fact: str,
        category: str = "general",
        importance: float = 0.5,
    ) -> None:
        """Save a long-term memory fact for a user."""
        key = f"facts:{user_id}"
        fact_data = json.dumps({
            "fact": fact,
            "category": category,
            "importance": importance,
            "timestamp": time.time(),
        })

        if self.redis:
            await self.redis.lpush(key, fact_data)
            await self.redis.ltrim(key, 0, 99)  # Keep last 100 facts

    async def generate_summary(
        self,
        session_id: str,
        llm_adapter: Any = None,
    ) -> str:
        """Generate a summary of the current conversation."""
        messages = await self._load_working_memory(session_id)
        if not messages or not llm_adapter:
            return ""

        conversation = "\n".join(
            f"{m['role']}: {m['content'][:200]}" for m in messages
        )

        try:
            from src.llm.adapters.base import ChatMessage

            response = await llm_adapter.chat_completion(
                messages=[
                    ChatMessage(
                        role="system",
                        content="Summarize this conversation in 2-3 sentences. Capture key topics, user needs, and decisions made.",
                    ),
                    ChatMessage(role="user", content=conversation),
                ],
                model=settings.llm.fallback_model,
                temperature=0.3,
                max_tokens=200,
            )
            summary = response.choices[0].message.content

            # Store summary
            if self.redis:
                await self.redis.setex(
                    f"summary:{session_id}", 86400, summary  # 24h TTL
                )

            return summary
        except Exception:
            return ""

    async def _load_working_memory(self, session_id: str) -> list[dict[str, Any]]:
        """Load recent messages from working memory."""
        if not self.redis:
            return []

        try:
            raw = await self.redis.lrange(
                f"working:{session_id}", 0, self.max_working_messages
            )
            return [json.loads(m) for m in raw]
        except Exception:
            return []

    async def _load_short_term_summary(self, session_id: str) -> str:
        """Load conversation summary from short-term memory."""
        if not self.redis:
            return ""

        try:
            summary = await self.redis.get(f"summary:{session_id}")
            return summary or ""
        except Exception:
            return ""

    async def _load_user_profile(self, user_id: str) -> dict[str, Any]:
        """Load user profile from long-term memory."""
        if not self.redis:
            return {}

        try:
            raw = await self.redis.get(f"profile:{user_id}")
            return json.loads(raw) if raw else {}
        except Exception:
            return {}

    async def _load_user_facts(
        self, user_id: str, tenant_id: str
    ) -> list[str]:
        """Load key facts about the user."""
        if not self.redis:
            return []

        try:
            raw = await self.redis.lrange(f"facts:{user_id}", 0, 9)
            facts = []
            for r in raw:
                data = json.loads(r)
                facts.append(data.get("fact", ""))
            return facts
        except Exception:
            return []

    async def _compress_working_memory(self, session_id: str) -> None:
        """Compress working memory by summarizing oldest messages."""
        # Generate summary of oldest 30% of messages
        if not self.redis:
            return

        total = await self.redis.llen(f"working:{session_id}")
        compress_count = max(1, int(total * 0.3))

        old_messages = await self.redis.lrange(
            f"working:{session_id}", 0, compress_count
        )

        # Remove compressed messages from the front
        await self.redis.ltrim(
            f"working:{session_id}", compress_count, -1
        )

        # Store compressed messages as summary (in production, use LLM summarizer)
        if old_messages:
            brief = f"[{len(old_messages)} earlier messages compressed]"
            await self.redis.lpush(f"working:{session_id}", json.dumps({
                "role": "system",
                "content": brief,
                "timestamp": time.time(),
            }))

    def _estimate_tokens(self, context: MemoryContext) -> int:
        """Rough estimate of total tokens in assembled context."""
        total = len(context.system_prompt.split()) if context.system_prompt else 0
        for msg in context.recent_messages:
            total += len(msg.get("content", "").split())
        total += len(context.summary.split()) if context.summary else 0
        total += len(str(context.user_profile).split())
        for fact in context.key_facts:
            total += len(fact.split())
        # Chinese text rough adjustment
        return int(total * 1.5)
