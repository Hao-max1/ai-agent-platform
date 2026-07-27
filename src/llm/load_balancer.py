from __future__ import annotations

"""Load balancer strategies for distributing requests across model instances."""

import random
from enum import Enum

from src.llm.registry import ModelInstance


class BalanceStrategy(str, Enum):
    """Available load balancing strategies."""

    LEAST_CONNECTIONS = "least_connections"
    ROUND_ROBIN = "round_robin"
    WEIGHTED_RANDOM = "weighted_random"
    LATENCY_AWARE = "latency_aware"


class LoadBalancer:
    """Distributes requests across model instances based on configured strategy."""

    def __init__(self, strategy: BalanceStrategy = BalanceStrategy.LEAST_CONNECTIONS) -> None:
        self.strategy = strategy
        self._round_robin_counters: dict[str, int] = {}

    def select(self, instances: list[ModelInstance]) -> ModelInstance | None:
        """Select the best instance from a list of healthy candidates.

        Args:
            instances: List of healthy model instances.

        Returns:
            The selected instance or None if the list is empty.
        """
        if not instances:
            return None
        if len(instances) == 1:
            return instances[0]

        strategy_map = {
            BalanceStrategy.LEAST_CONNECTIONS: self._least_connections,
            BalanceStrategy.ROUND_ROBIN: self._round_robin,
            BalanceStrategy.LATENCY_AWARE: self._latency_aware,
        }
        selector = strategy_map.get(self.strategy, self._least_connections)
        return selector(instances)

    def _least_connections(self, instances: list[ModelInstance]) -> ModelInstance:
        """Pick instance with lowest concurrency ratio (current / max)."""
        return min(instances, key=lambda i: i.current_concurrency / max(i.max_concurrency, 1))

    def _round_robin(self, instances: list[ModelInstance]) -> ModelInstance:
        """Round-robin across instances per model name."""
        key = instances[0].model_name
        idx = self._round_robin_counters.get(key, 0) % len(instances)
        self._round_robin_counters[key] = idx + 1
        return instances[idx]

    def _latency_aware(self, instances: list[ModelInstance]) -> ModelInstance:
        """Pick instance with lowest average latency."""
        return min(instances, key=lambda i: i.avg_latency_ms or float("inf"))
