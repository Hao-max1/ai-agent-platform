from __future__ import annotations

"""Agent state machine definition using LangGraph StateGraph.

The Agent state is the central data structure that flows through
the Plan-Execute-Reflect loop. Each node in the graph reads from
and writes to this shared state.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from src.agent.types import (
    AgentMemory,
    AgentTaskStatus,
    ExecutionPlan,
    ExecutionStep,
    SubTask,
    ToolCall,
)


@dataclass
class AgentState:
    """Central state object for the Agent reasoning graph.

    This state flows through all nodes in the LangGraph StateGraph:
    Planner -> Executor -> Reflector -> Replanner -> (loop or complete)
    """

    # Task identification
    task_id: str = ""
    session_id: str = ""
    tenant_id: str = ""
    user_id: str = ""

    # User input
    user_query: str = ""

    # Execution status
    status: str = AgentTaskStatus.PENDING
    step_count: int = 0
    max_steps: int = 15
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    error_message: str = ""

    # Planning
    plan: ExecutionPlan | None = None
    current_sub_task: SubTask | None = None
    completed_sub_tasks: list[str] = field(default_factory=list)

    # Execution history
    steps: list[ExecutionStep] = field(default_factory=list)
    pending_tool_calls: list[ToolCall] = field(default_factory=list)

    # Memory & Context
    memory: AgentMemory = field(default_factory=AgentMemory)
    available_tools: list[dict[str, Any]] = field(default_factory=list)

    # Results
    final_answer: str = ""
    total_tokens: dict[str, int] = field(default_factory=dict)
    total_latency_ms: int = 0

    # Reflection
    reflection_result: dict[str, Any] = field(default_factory=dict)
    needs_replan: bool = False
    replan_reason: str = ""

    def is_terminal(self) -> bool:
        """Check if the agent has reached a terminal state."""
        return self.status in {
            AgentTaskStatus.COMPLETED,
            AgentTaskStatus.FAILED,
            AgentTaskStatus.CANCELLED,
            AgentTaskStatus.TIMEOUT,
        }

    def increment_step(self) -> bool:
        """Increment step counter. Returns False if max reached."""
        self.step_count += 1
        if self.step_count > self.max_steps:
            self.status = AgentTaskStatus.TIMEOUT
            self.error_message = f"Exceeded max steps ({self.max_steps})"
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to a dictionary for LangGraph."""
        return {
            "task_id": self.task_id,
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "user_query": self.user_query,
            "status": self.status,
            "step_count": self.step_count,
            "plan": self.plan,
            "steps": self.steps,
            "final_answer": self.final_answer,
            "error_message": self.error_message,
            "needs_replan": self.needs_replan,
            "replan_reason": self.replan_reason,
        }
