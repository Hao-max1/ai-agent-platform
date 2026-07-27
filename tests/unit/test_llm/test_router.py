"""Unit tests for the LLM Model Router."""

import pytest

from src.llm.circuit_breaker import CircuitBreakerRegistry
from src.llm.load_balancer import LoadBalancer
from src.llm.registry import ModelInstance, ModelRegistry
from src.llm.router import ModelRouter, RouteRequest


@pytest.fixture
def router():
    """Create a test router with mock registry."""
    registry = ModelRegistry()
    lb = LoadBalancer()
    cb = CircuitBreakerRegistry()
    return ModelRouter(registry, lb, cb)


@pytest.mark.asyncio
async def test_router_selects_model(router, mock_llm_adapter):
    """Test basic routing with a registered model."""
    instance = ModelInstance(
        instance_id="inst_test",
        model_name="qwen2.5-7b-instruct",
        endpoint="http://localhost:8080/v1",
        status="healthy",
    )
    router.registry.register(instance, mock_llm_adapter)

    request = RouteRequest(
        task_type="chat",
        preferred_model="qwen2.5-7b-instruct",
    )

    target = await router.route(request)

    assert target is not None
    assert target.model_name == "qwen2.5-7b-instruct"
    assert target.adapter is not None


@pytest.mark.asyncio
async def test_router_raises_when_no_healthy(router):
    """Test that router raises when no healthy instances exist."""
    request = RouteRequest(task_type="chat")

    with pytest.raises(RuntimeError, match="No healthy model instance"):
        await router.route(request)
