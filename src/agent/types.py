from __future__ import annotations

"""Agent type definitions: status enums, data classes for plans/steps."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class AgentTaskStatus(str, Enum):
    """Agent task lifecycle states."""

    PENDING = "pending"
    PLANNING = "planning"
    EXECUTING = "executing"
    WAITING = "waiting"
    REFLECTING = "reflecting"
    REPLANNING = "replanning"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"


class StepType(str, Enum):
    """Types of execution steps in Agent reasoning."""

    THINK = "think"
    TOOL_CALL = "tool_call"
    OBSERVE = "observe"
    REFLECT = "reflect"


@dataclass
class SubTask:
    """A sub-task within an execution plan."""

    id: str
    description: str
    tools_needed: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"


@dataclass
class ExecutionPlan:
    """Structured execution plan from the Planner."""

    goal: str
    sub_tasks: list[SubTask] = field(default_factory=list)
    reasoning: str = ""


@dataclass
class ToolCall:
    """A single tool invocation record."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    status: str = "pending"  # pending, success, failed, timeout
    latency_ms: int | None = None
    error: str | None = None


@dataclass
class ExecutionStep:
    """A single step in the Agent reasoning loop."""

    step_id: str
    sub_task_id: str = ""
    step_type: StepType = StepType.THINK
    thought: str | None = None
    action: ToolCall | None = None
    observation: str | None = None
    reflection: str | None = None
    token_usage: dict[str, int] = field(default_factory=dict)


@dataclass
class AgentMemory:
    """Agent's memory context for the current task."""

    system_prompt: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    working_facts: dict[str, str] = field(default_factory=dict)
    retrieved_knowledge: list[dict[str, Any]] = field(default_factory=list)
    user_profile: dict[str, Any] = field(default_factory=dict)
