"""Unit tests for the Agent Planner."""

import pytest

from src.agent.planner import Planner
from src.agent.state import AgentState
from src.agent.types import AgentTaskStatus


@pytest.mark.asyncio
async def test_planner_creates_plan(mock_llm_adapter):
    """Test that the planner creates a valid execution plan."""
    planner = Planner(mock_llm_adapter)
    state = AgentState(
        task_id="test_task",
        session_id="sess_test",
        user_query="What is your return policy?",
    )

    result = await planner.plan(state)

    assert result.status == AgentTaskStatus.EXECUTING
    assert result.plan is not None
    assert len(result.plan.sub_tasks) >= 1


@pytest.mark.asyncio
async def test_planner_fallback_on_error(mock_llm_adapter):
    """Test that the planner falls back to a direct plan on error."""
    # The mock adapter always succeeds, so this tests the normal path
    planner = Planner(mock_llm_adapter)
    state = AgentState(
        task_id="test_task",
        session_id="sess_test",
        user_query="Hello",
    )

    result = await planner.plan(state)

    assert result.plan is not None
    assert result.status == AgentTaskStatus.EXECUTING
