from __future__ import annotations

"""Agent Replanner - adjusts the execution plan based on reflection results.

The Replanner makes strategic decisions when the initial execution plan
didn't produce satisfactory results. Options include:
1. Adjust parameters and retry
2. Add new sub-tasks (e.g., search more knowledge bases)
3. Switch to alternative tools
4. Ask the user for clarification
5. Transfer to a human agent
6. Accept the best available answer
"""

from src.agent.state import AgentState
from src.agent.types import AgentTaskStatus, SubTask
from src.llm.adapters.base import BaseLLMAdapter, ChatMessage

MAX_REPLAN_ATTEMPTS = 3

REPLANNER_SYSTEM_PROMPT = """You are a strategic planner. Given the execution results and evaluation feedback,
decide how to adjust the approach. Choose ONE of these actions:

## Actions
1. **retry**: The approach was correct but execution failed. Adjust parameters and retry the same plan.
2. **expand**: Need more information. Add search steps or query additional knowledge bases.
3. **simplify**: The task is too complex. Break into smaller sub-tasks.
4. **ask_user**: Need clarification from the user. Generate a clarifying question.
5. **transfer_human**: This is beyond AI capability. Transfer to a human agent with context.
6. **accept**: Accept the current answer as "best effort" even if imperfect.

## Output Format
```json
{{
    "action": "retry|expand|simplify|ask_user|transfer_human|accept",
    "reasoning": "Why this action was chosen",
    "adjustments": ["list of specific changes to make"],
    "new_sub_tasks": []  // Only for expand/simplify actions
}}
```
"""


class Replanner:
    """Strategic component that adjusts execution plans based on reflection."""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter,
        model_name: str = "qwen2.5-32b-instruct",
    ) -> None:
        self.llm = llm_adapter
        self.model_name = model_name
        self._replan_count: dict[str, int] = {}

    async def replan(self, state: AgentState) -> AgentState:
        """Decide how to adjust the approach after unsatisfactory execution.

        Args:
            state: AgentState with reflection results indicating replanning is needed.

        Returns:
            AgentState with an updated plan. May also set COMPLETED or FAILED
            if the replanner decides to accept or escalate.
        """
        state.status = AgentTaskStatus.REPLANNING

        # Guard against infinite replanning
        replan_key = state.task_id
        self._replan_count[replan_key] = self._replan_count.get(replan_key, 0) + 1

        if self._replan_count[replan_key] > MAX_REPLAN_ATTEMPTS:
            state.status = AgentTaskStatus.FAILED
            state.error_message = (
                f"Exceeded max replan attempts ({MAX_REPLAN_ATTEMPTS})"
            )
            return state

        # Build replanning prompt
        user_prompt = self._build_replan_prompt(state)

        try:
            response = await self.llm.chat_completion(
                messages=[
                    ChatMessage(role="system", content=REPLANNER_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=user_prompt),
                ],
                model=self.model_name,
                temperature=0.4,
                max_tokens=512,
            )

            decision = self._parse_response(response.choices[0].message.content)
            state = self._apply_decision(state, decision)

        except Exception:
            # On replanner failure, accept the current answer
            state.status = AgentTaskStatus.COMPLETED
            state.final_answer = "I was unable to find a satisfactory answer. Let me connect you with a human agent."

        return state

    def _build_replan_prompt(self, state: AgentState) -> str:
        """Build the context for the replanner."""
        parts = [
            f"**Original Query**: {state.user_query}",
            f"**Original Plan**: {state.plan.goal if state.plan else 'N/A'}",
            f"**Evaluation**: {state.reflection_result}",
            f"**Replan Reason**: {state.replan_reason}",
            f"**Replan Attempt**: {self._replan_count.get(state.task_id, 0)}/{MAX_REPLAN_ATTEMPTS}",
            "\nWhat action should we take?",
        ]
        return "\n\n".join(parts)

    def _parse_response(self, content: str) -> dict:
        """Parse the replanner's decision."""
        import json
        import re

        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content)
        if json_match:
            return json.loads(json_match.group(1))
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"action": "accept", "reasoning": "Failed to parse decision"}

    def _apply_decision(self, state: AgentState, decision: dict) -> AgentState:
        """Apply the replanner's decision to the agent state."""
        action = decision.get("action", "accept")

        if action == "retry":
            # Reset completed sub-tasks for retry
            if state.plan:
                for st in state.plan.sub_tasks:
                    st.status = "pending"
            state.completed_sub_tasks = []
            state.status = AgentTaskStatus.EXECUTING

        elif action == "expand" or action == "simplify":
            new_sub_tasks = decision.get("new_sub_tasks", [])
            if new_sub_tasks and state.plan:
                # Add new sub-tasks to the plan
                for task_dict in new_sub_tasks:
                    new_task = SubTask(
                        id=task_dict.get("id", f"task_expand_{len(state.plan.sub_tasks)}"),
                        description=task_dict.get("description", ""),
                        tools_needed=task_dict.get("tools_needed", []),
                        depends_on=task_dict.get("depends_on", []),
                    )
                    state.plan.sub_tasks.append(new_task)
            state.status = AgentTaskStatus.EXECUTING

        elif action == "ask_user":
            state.final_answer = decision.get(
                "reasoning",
                "I need more information to help you better. Could you please clarify?",
            )
            state.status = AgentTaskStatus.COMPLETED

        elif action == "transfer_human":
            state.final_answer = (
                "I'm transferring your request to a human agent who can better assist you. "
                "Please hold on..."
            )
            state.status = AgentTaskStatus.COMPLETED
            # In production, this would trigger a transfer workflow

        else:  # accept
            # Accept the imperfect answer
            if state.steps:
                state.final_answer = (
                    state.steps[-1].thought
                    or state.steps[-1].observation
                    or "I've done my best to answer your question."
                )
            state.status = AgentTaskStatus.COMPLETED

        return state
