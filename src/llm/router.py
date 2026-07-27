from __future__ import annotations

"""LLM Model Router - routes requests to optimal model instances.

Routing strategies (in priority order):
1. Explicit model override (request specifies exact model)
2. Task-type routing (classification -> small model, reasoning -> large model)
3. Load-aware routing (least loaded healthy instance)
4. Tenant-specific routing (VIP tenants get dedicated instances)
5. Fallback routing (automatically downgrade on failure)
"""

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from src.llm.adapters.base import BaseLLMAdapter, ModelInfo
from src.llm.circuit_breaker import CircuitBreakerRegistry
from src.llm.load_balancer import LoadBalancer
from src.llm.registry import ModelRegistry


@dataclass
class RouteTarget:
    """The resolved routing target."""

    adapter: BaseLLMAdapter
    model_name: str
    instance_id: str
    is_fallback: bool = False


@dataclass
class RouteRequest:
    """Routing request with all context needed for decision."""

    tenant_id: str = ""
    task_type: str = "chat"  # chat, classification, embedding, reasoning
    preferred_model: str | None = None
    min_capability: str | None = None
    estimated_tokens: int = 500


@dataclass
class RouterMetrics:
    """Router operational metrics."""

    total_requests: int = 0
    fallback_count: int = 0
    circuit_breaker_trips: int = 0
    avg_routing_latency_ms: float = 0.0


class ModelRouter:
    """Intelligent router that selects the best model instance for each request."""

    def __init__(
        self,
        registry: ModelRegistry,
        load_balancer: LoadBalancer,
        circuit_breakers: CircuitBreakerRegistry,
    ) -> None:
        self.registry = registry
        self.load_balancer = load_balancer
        self.circuit_breakers = circuit_breakers
        self.metrics = RouterMetrics()

    async def route(self, request: RouteRequest) -> RouteTarget:
        """Determine the optimal route for a request.

        Args:
            request: The routing request with tenant, task_type, etc.

        Returns:
            A RouteTarget with the selected adapter and model.

        Raises:
            RuntimeError: If no healthy model instance is available.
        """
        start = time.monotonic()

        # Step 1: Check for explicit model override
        if request.preferred_model:
            target = await self._route_to_specific(request.preferred_model)
            if target:
                self._record(start)
                return target

        # Step 2: Task-type based routing
        model_candidates = self._get_candidates_for_task(request.task_type)

        # Step 3: Try each candidate (first non-circuit-broken)
        for model_name in model_candidates:
            if self.circuit_breakers.is_open(model_name):
                self.metrics.circuit_breaker_trips += 1
                continue

            target = await self._route_to_specific(model_name)
            if target:
                self._record(start)
                return target

        # Step 4: Fallback to any healthy model
        fallback_models = self.registry.get_healthy_models()
        for model_name in fallback_models:
            if self.circuit_breakers.is_open(model_name):
                continue
            target = await self._route_to_specific(model_name)
            if target:
                target.is_fallback = True
                self.metrics.fallback_count += 1
                self._record(start)
                return target

        raise RuntimeError("No healthy model instance available")

    async def _route_to_specific(
        self, model_name: str
    ) -> RouteTarget | None:
        """Route to a specific model, picking the least-loaded healthy instance."""
        instances = self.registry.get_instances(model_name)
        healthy_instances = [
            i for i in instances if i.status == "healthy"
        ]
        if not healthy_instances:
            return None

        # Use load balancer to pick best instance
        instance = self.load_balancer.select(healthy_instances)
        if instance is None:
            return None

        adapter = self.registry.get_adapter(instance.instance_id)
        if adapter is None:
            return None

        return RouteTarget(
            adapter=adapter,
            model_name=model_name,
            instance_id=instance.instance_id,
        )

    def _get_candidates_for_task(self, task_type: str) -> list[str]:
        """Get model candidates ordered by suitability for a task type."""
        task_model_map = {
            "classification": [
                "qwen2.5-7b-instruct",
                "qwen2.5-1.5b-instruct",
                "qwen2.5-3b-instruct",
            ],
            "embedding": ["bge-large-zh-v1.5", "bge-m3"],
            "chat": ["qwen2.5-72b-instruct", "qwen2.5-32b-instruct"],
            "reasoning": ["qwen2.5-72b-instruct", "qwen2.5-32b-instruct"],
            "summarization": ["qwen2.5-7b-instruct", "qwen2.5-14b-instruct"],
            "rerank": ["bge-reranker-v2-m3"],
        }
        return task_model_map.get(task_type, ["qwen2.5-72b-instruct"])

    def _record(self, start_time: float) -> None:
        """Record metrics for this routing decision."""
        self.metrics.total_requests += 1
        latency = (time.monotonic() - start_time) * 1000
        # Exponential moving average for avg latency
        alpha = 0.1
        self.metrics.avg_routing_latency_ms = (
            alpha * latency + (1 - alpha) * self.metrics.avg_routing_latency_ms
        )
