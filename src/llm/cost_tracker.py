from __future__ import annotations

"""Cost tracking and attribution for LLM usage."""

from dataclasses import dataclass, field


@dataclass
class ModelPricing:
    """Pricing for a model (per 1M tokens)."""

    model_name: str
    input_price_per_1m: float = 0.0
    output_price_per_1m: float = 0.0


@dataclass
class CostRecord:
    """Accumulated cost for a tenant/session/task."""

    tenant_id: str
    input_cost: float = 0.0
    output_cost: float = 0.0
    total_cost: float = 0.0
    total_tokens: int = 0
    call_count: int = 0


class CostTracker:
    """Tracks and attributes LLM API costs."""

    def __init__(self) -> None:
        self._pricing: dict[str, ModelPricing] = {}
        self._records: dict[str, CostRecord] = {}

        # Default pricing for common models (CNY per 1M tokens)
        self._register_default_pricing()

    def _register_default_pricing(self) -> None:
        """Register default model pricing."""
        defaults = [
            ModelPricing("qwen2.5-72b-instruct", 4.0, 12.0),
            ModelPricing("qwen2.5-32b-instruct", 3.0, 9.0),
            ModelPricing("qwen2.5-7b-instruct", 1.0, 2.0),
            ModelPricing("qwen2.5-1.5b-instruct", 0.5, 1.0),
            ModelPricing("bge-large-zh-v1.5", 0.5, 0.0),
            ModelPricing("bge-reranker-v2-m3", 0.5, 0.0),
        ]
        for p in defaults:
            self._pricing[p.model_name] = p

    def set_pricing(self, model_name: str, input_price: float, output_price: float) -> None:
        """Set or update pricing for a model."""
        self._pricing[model_name] = ModelPricing(
            model_name=model_name,
            input_price_per_1m=input_price,
            output_price_per_1m=output_price,
        )

    def record_call(
        self,
        tenant_id: str,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        session_id: str = "",
    ) -> CostRecord:
        """Record a model call and compute its cost.

        Args:
            tenant_id: The tenant.
            model_name: The model used.
            prompt_tokens: Number of prompt tokens.
            completion_tokens: Number of completion tokens.
            session_id: Optional session for attribution.

        Returns:
            The CostRecord for this call.
        """
        pricing = self._pricing.get(model_name, ModelPricing(model_name))
        input_cost = (prompt_tokens / 1_000_000) * pricing.input_price_per_1m
        output_cost = (completion_tokens / 1_000_000) * pricing.output_price_per_1m

        key = f"{tenant_id}:{session_id}" if session_id else tenant_id
        if key not in self._records:
            self._records[key] = CostRecord(tenant_id=tenant_id)

        record = self._records[key]
        record.input_cost += input_cost
        record.output_cost += output_cost
        record.total_cost += input_cost + output_cost
        record.total_tokens += prompt_tokens + completion_tokens
        record.call_count += 1

        return CostRecord(
            tenant_id=tenant_id,
            input_cost=input_cost,
            output_cost=output_cost,
            total_cost=input_cost + output_cost,
            total_tokens=prompt_tokens + completion_tokens,
            call_count=1,
        )

    def get_cost(self, tenant_id: str, session_id: str = "") -> CostRecord:
        """Get accumulated cost for a tenant/session."""
        key = f"{tenant_id}:{session_id}" if session_id else tenant_id
        return self._records.get(key, CostRecord(tenant_id=tenant_id))

    def reset_tenant(self, tenant_id: str) -> None:
        """Reset cost tracking for a tenant."""
        keys_to_remove = [
            k for k in self._records if k.startswith(tenant_id)
        ]
        for k in keys_to_remove:
            del self._records[k]
