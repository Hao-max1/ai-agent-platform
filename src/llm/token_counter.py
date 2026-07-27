from __future__ import annotations

"""Token counting and quota enforcement for LLM gateway."""

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TokenUsage:
    """Aggregated token usage for a period."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, prompt: int = 0, completion: int = 0) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += prompt + completion


@dataclass
class TokenQuota:
    """Token quota configuration for a tenant."""

    daily_limit: int = 1_000_000
    monthly_limit: int = 30_000_000
    hard_limit: bool = True  # If True, reject when exceeded
    soft_limit_pct: float = 0.8  # Alert when 80% reached


class TokenCounter:
    """Tracks token usage and enforces quotas per tenant."""

    def __init__(self) -> None:
        # tenant_id -> TokenUsage
        self._daily_usage: dict[str, TokenUsage] = defaultdict(TokenUsage)
        self._monthly_usage: dict[str, TokenUsage] = defaultdict(TokenUsage)
        # tenant_id -> TokenQuota
        self._quotas: dict[str, TokenQuota] = {}
        self._last_reset_day: Optional[int] = None
        self._last_reset_month: Optional[int] = None

    def set_quota(self, tenant_id: str, quota: TokenQuota) -> None:
        """Set token quota for a tenant."""
        self._quotas[tenant_id] = quota

    def record_usage(
        self, tenant_id: str, prompt_tokens: int, completion_tokens: int
    ) -> None:
        """Record token usage for a tenant.

        Args:
            tenant_id: The tenant identifier.
            prompt_tokens: Number of prompt tokens consumed.
            completion_tokens: Number of completion tokens consumed.
        """
        self._maybe_reset()

        self._daily_usage[tenant_id].add(prompt_tokens, completion_tokens)
        self._monthly_usage[tenant_id].add(prompt_tokens, completion_tokens)

    def check_quota(self, tenant_id: str) -> tuple[bool, str]:
        """Check if tenant has remaining token quota.

        Args:
            tenant_id: The tenant identifier.

        Returns:
            Tuple of (allowed: bool, status_message: str).
        """
        self._maybe_reset()

        quota = self._quotas.get(
            tenant_id,
            TokenQuota(),
        )

        daily = self._daily_usage[tenant_id].total_tokens
        monthly = self._monthly_usage[tenant_id].total_tokens

        # Hard limit checks
        if quota.hard_limit:
            if daily >= quota.daily_limit:
                return False, f"Daily token limit exceeded: {daily}/{quota.daily_limit}"
            if monthly >= quota.monthly_limit:
                return False, f"Monthly token limit exceeded: {monthly}/{quota.monthly_limit}"

        # Soft limit warnings
        if daily >= quota.daily_limit * quota.soft_limit_pct:
            return True, f"Warning: {daily}/{quota.daily_limit} daily tokens used"

        return True, "OK"

    def get_usage(self, tenant_id: str) -> dict[str, TokenUsage]:
        """Get current usage for a tenant."""
        self._maybe_reset()
        return {
            "daily": self._daily_usage[tenant_id],
            "monthly": self._monthly_usage[tenant_id],
        }

    def _maybe_reset(self) -> None:
        """Reset counters when day/month changes."""
        now = time.localtime()
        current_day = now.tm_yday
        current_month = now.tm_mon

        if self._last_reset_day is not None and current_day != self._last_reset_day:
            self._daily_usage.clear()
        if self._last_reset_month is not None and current_month != self._last_reset_month:
            self._monthly_usage.clear()

        self._last_reset_day = current_day
        self._last_reset_month = current_month
