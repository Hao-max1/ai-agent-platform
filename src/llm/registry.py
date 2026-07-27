from __future__ import annotations

"""Model registry - maintains the inventory of available model instances."""

from dataclasses import dataclass, field
from typing import Any, Optional

from src.llm.adapters.base import BaseLLMAdapter


@dataclass
class ModelInstance:
    """Represents a single running model instance."""

    instance_id: str
    model_name: str
    endpoint: str
    status: str = "unknown"  # healthy, degraded, unhealthy
    max_concurrency: int = 10
    current_concurrency: int = 0
    avg_latency_ms: float = 0.0
    error_rate: float = 0.0
    gpu_memory_mb: int = 0
    tags: dict[str, str] = field(default_factory=dict)


class ModelRegistry:
    """Central registry tracking all available model instances and their adapters."""

    def __init__(self) -> None:
        self._instances: dict[str, list[ModelInstance]] = {}
        self._adapters: dict[str, BaseLLMAdapter] = {}

    def register(
        self,
        instance: ModelInstance,
        adapter: BaseLLMAdapter,
    ) -> None:
        """Register a model instance with its adapter.

        Args:
            instance: The model instance metadata.
            adapter: The adapter that can communicate with this instance.
        """
        if instance.model_name not in self._instances:
            self._instances[instance.model_name] = []
        self._instances[instance.model_name].append(instance)
        self._adapters[instance.instance_id] = adapter

    def deregister(self, instance_id: str) -> None:
        """Remove a model instance from the registry."""
        for model_name, instances in self._instances.items():
            self._instances[model_name] = [
                i for i in instances if i.instance_id != instance_id
            ]
        self._adapters.pop(instance_id, None)

    def get_instances(self, model_name: str) -> list[ModelInstance]:
        """Get all instances for a given model name."""
        return self._instances.get(model_name, [])

    def get_adapter(self, instance_id: str) -> BaseLLMAdapter | None:
        """Get the adapter for a specific instance."""
        return self._adapters.get(instance_id)

    def get_healthy_models(self) -> list[str]:
        """Get list of model names that have at least one healthy instance."""
        healthy = []
        for model_name, instances in self._instances.items():
            if any(i.status == "healthy" for i in instances):
                healthy.append(model_name)
        return healthy

    def update_instance_status(
        self,
        instance_id: str,
        status: str,
        metrics: Optional[dict[str, Any]] = None,
    ) -> None:
        """Update the health status and metrics of an instance."""
        for instances in self._instances.values():
            for instance in instances:
                if instance.instance_id == instance_id:
                    instance.status = status
                    if metrics:
                        for key, value in metrics.items():
                            if hasattr(instance, key):
                                setattr(instance, key, value)
                    return

    def get_all_instances(self) -> list[ModelInstance]:
        """Get all registered instances across all models."""
        return [i for instances in self._instances.values() for i in instances]

    def get_model_health_summary(self) -> dict[str, dict[str, int]]:
        """Get health summary per model: {model_name: {healthy: n, degraded: n, unhealthy: n}}."""
        summary: dict[str, dict[str, int]] = {}
        for model_name, instances in self._instances.items():
            counts: dict[str, int] = {"healthy": 0, "degraded": 0, "unhealthy": 0}
            for inst in instances:
                counts[inst.status] = counts.get(inst.status, 0) + 1
            summary[model_name] = counts
        return summary
