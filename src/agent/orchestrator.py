from __future__ import annotations

"""Agent Orchestrator - central coordinator for the Agent reasoning engine.

The Orchestrator manages the full lifecycle of an Agent task:
1. Receives the user query and session context
2. Initializes the AgentState
3. Assembles context (system prompt, memory, knowledge, tools)
4. Runs the Plan-Execute-Reflect loop via LangGraph
5. Emits events for streaming and monitoring
6. Returns the final result with execution trace
"""

import asyncio
import time
from typing import Any, AsyncIterator, Callable, Optional

from src.agent.executor import Executor
from src.agent.graph import create_agent_graph
from src.agent.planner import Planner
from src.agent.reflector import Reflector
from src.agent.replanner import Replanner
from src.agent.state import AgentState
from src.agent.types import AgentTaskStatus
from src.llm.adapters.base import BaseLLMAdapter


class Orchestrator:
    """Central coordinator that runs the full Agent reasoning loop."""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter,
        tool_executor: Any = None,
        planner_model: str = "qwen2.5-7b-instruct",
        executor_model: str = "qwen2.5-72b-instruct",
        reflector_model: str = "qwen2.5-7b-instruct",
        replanner_model: str = "qwen2.5-32b-instruct",
        max_steps: int = 15,
        timeout_seconds: int = 300,
    ) -> None:
        self.planner = Planner(llm_adapter, model_name=planner_model)
        self.executor = Executor(
            llm_adapter,
            model_name=executor_model,
            tool_executor=tool_executor,
        )
        self.reflector = Reflector(llm_adapter, model_name=reflector_model)
        self.replanner = Replanner(llm_adapter, model_name=replanner_model)

        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds

        # Build the LangGraph
        self._graph = create_agent_graph(
            planner_fn=self.planner.plan,
            executor_fn=self.executor.execute,
            reflector_fn=self.reflector.reflect,
            replanner_fn=self.replanner.replan,
        )

        self._event_handlers: list[Callable] = []

    def on_event(self, handler: Callable) -> None:
        """Register an event handler for streaming progress updates.

        Args:
            handler: Async callable that receives (event_type, data) tuples.
        """
        self._event_handlers.append(handler)

    async def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        """Emit an event to all registered handlers."""
        for handler in self._event_handlers:
            try:
                await handler(event_type, data)
            except Exception:
                pass  # Don't let handler errors break the agent

    async def run(
        self,
        user_query: str,
        session_id: str,
        tenant_id: str = "",
        user_id: str = "",
        available_tools: list[dict[str, Any]] | None = None,
        system_prompt: str = "",
        retrieved_knowledge: list[dict[str, Any]] | None = None,
        conversation_history: list[dict[str, Any]] | None = None,
        stream: bool = False,
    ) -> AgentState:
        """Run the full Agent reasoning loop on a user query.

        Args:
            user_query: The user's message.
            session_id: Current conversation session ID.
            tenant_id: Tenant identifier.
            user_id: End user identifier.
            available_tools: Tools the agent can use.
            system_prompt: Custom system prompt override.
            retrieved_knowledge: Pre-retrieved knowledge from RAG.
            conversation_history: Previous messages for context.
            stream: If True, yield progress events.

        Returns:
            The final AgentState with the answer and execution trace.
        """
        start_time = time.monotonic()

        # Initialize state
        state = AgentState(
            task_id=f"task_{session_id}_{int(start_time)}",
            session_id=session_id,
            tenant_id=tenant_id,
            user_id=user_id,
            user_query=user_query,
            max_steps=self.max_steps,
            available_tools=available_tools or [],
        )

        # Assemble memory context
        state.memory.system_prompt = system_prompt
        state.memory.messages = conversation_history or []
        state.memory.retrieved_knowledge = retrieved_knowledge or []

        await self._emit("agent.start", {"task_id": state.task_id, "query": user_query})

        try:
            # Run the graph with timeout
            final_state = await asyncio.wait_for(
                self._graph.ainvoke(state),
                timeout=self.timeout_seconds,
            )

            state = final_state  # type: ignore[assignment]
            total_latency = int((time.monotonic() - start_time) * 1000)
            state.total_latency_ms = total_latency

            await self._emit("agent.complete", {
                "task_id": state.task_id,
                "status": state.status,
                "answer": state.final_answer,
                "steps": state.step_count,
                "latency_ms": total_latency,
            })

        except asyncio.TimeoutError:
            state.status = AgentTaskStatus.TIMEOUT
            state.error_message = f"Agent timed out after {self.timeout_seconds}s"
            state.final_answer = (
                "I'm sorry, but I wasn't able to complete processing your request in time. "
                "Please try again or contact our support team for assistance."
            )
            await self._emit("agent.timeout", {
                "task_id": state.task_id,
                "timeout": self.timeout_seconds,
            })

        except Exception as e:
            state.status = AgentTaskStatus.FAILED
            state.error_message = str(e)
            state.final_answer = (
                "I encountered an unexpected issue while processing your request. "
                "Please try again or contact our support team."
            )
            await self._emit("agent.error", {
                "task_id": state.task_id,
                "error": str(e),
            })

        return state

    async def run_streaming(
        self, **kwargs: Any
    ) -> AsyncIterator[dict[str, Any]]:
        """Run agent with streaming progress updates.

        Yields event dictionaries as the agent progresses through the loop.
        """
        events: list[dict[str, Any]] = []

        async def collect_events(event_type: str, data: dict[str, Any]) -> None:
            events.append({"type": event_type, **data})

        self.on_event(collect_events)

        state = await self.run(**kwargs)
        # Yield collected events and final state
        for event in events:
            yield event
        yield {"type": "final", "state": state.to_dict()}
