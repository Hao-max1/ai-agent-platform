"""LangGraph StateGraph definition for the Agent reasoning loop.

The graph defines the Plan-Execute-Reflect-Replan cycle:

    START
      │
      ▼
  ┌─────────┐
  │ Planner │──── Failure ──► COMPLETED (with error)
  └────┬────┘
       │
       ▼
  ┌──────────┐
  │ Executor │◄──────────────────┐
  └────┬─────┘                    │
       │                          │
       ▼                          │
  ┌───────────┐     needs_replan  │
  │ Reflector │───────────────────┘
  └─────┬─────┘
        │ !needs_replan
        ▼
    COMPLETED

Each traversal of the executor->reflector->replanner loop
represents one sub-task being processed and evaluated.
"""

from typing import Literal

from langgraph.graph import END, StateGraph

from src.agent.state import AgentState


def create_agent_graph(
    planner_fn,
    executor_fn,
    reflector_fn,
    replanner_fn,
) -> StateGraph:
    """Build the Agent reasoning StateGraph.

    Args:
        planner_fn: Async function (state) -> state for planning.
        executor_fn: Async function (state) -> state for execution.
        reflector_fn: Async function (state) -> state for reflection.
        replanner_fn: Async function (state) -> state for replanning.

    Returns:
        A compiled LangGraph StateGraph ready for execution.
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("planner", planner_fn)
    workflow.add_node("executor", executor_fn)
    workflow.add_node("reflector", reflector_fn)
    workflow.add_node("replanner", replanner_fn)

    # Set entry point
    workflow.set_entry_point("planner")

    # Define edges
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "reflector")

    # Conditional edge from reflector
    workflow.add_conditional_edges(
        "reflector",
        _should_continue,
        {
            "replan": "replanner",
            "complete": END,
            "failed": END,
        },
    )

    # Replanner can loop back to executor or terminate
    workflow.add_conditional_edges(
        "replanner",
        _after_replan,
        {
            "execute": "executor",
            "complete": END,
            "failed": END,
        },
    )

    return workflow.compile()


def _should_continue(state: AgentState) -> Literal["replan", "complete", "failed"]:
    """Determine the next step after reflection.

    Returns:
        - "replan": Reflection found issues, need to adjust plan.
        - "complete": Task completed successfully.
        - "failed": Task failed unrecoverably.
    """
    if state.is_terminal():
        if state.status == "failed":
            return "failed"
        return "complete"

    if state.needs_replan:
        return "replan"

    return "complete"


def _after_replan(state: AgentState) -> Literal["execute", "complete", "failed"]:
    """Determine the next step after replanning.

    Returns:
        - "execute": New plan ready, go back to executor.
        - "complete": Replanner decided to accept/transfer.
        - "failed": Replanning failed entirely.
    """
    if state.is_terminal():
        if state.status == "failed":
            return "failed"
        return "complete"

    # If replanner set status to EXECUTING, we loop back
    if state.status == "executing":
        return "execute"

    return "complete"
