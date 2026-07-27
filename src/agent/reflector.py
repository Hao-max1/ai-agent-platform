from __future__ import annotations

"""Agent Reflector - evaluates execution results and decides if replanning is needed.

The Reflector assesses whether the Agent's execution achieved the desired goal.
It evaluates across multiple dimensions:
1. Goal completion - did we answer the user's question?
2. Factual accuracy - are the claims supported by retrieved knowledge?
3. Completeness - did we address all aspects of the query?
4. Quality - is the response well-structured and professional?
"""

import json
import re
from typing import Any

from src.agent.state import AgentState
from src.agent.types import AgentTaskStatus
from src.llm.adapters.base import BaseLLMAdapter, ChatMessage

REFLECTOR_SYSTEM_PROMPT = """You are a quality evaluator for an AI customer service agent.

Evaluate the agent's response against the user's original query. Score each dimension from 0.0 to 1.0.

## Evaluation Dimensions
1. **goal_completion**: Did the response address the user's core need?
2. **factual_accuracy**: Are claims supported by the retrieved knowledge?
3. **completeness**: Were all parts of a multi-part question answered?
4. **quality**: Is the response clear, professional, and well-structured?

## Output Format
You MUST respond with a valid JSON object:
```json
{{
    "goal_completion": 0.95,
    "factual_accuracy": 0.90,
    "completeness": 0.85,
    "quality": 0.90,
    "needs_replan": false,
    "replan_reason": "",
    "summary": "Brief assessment of what went well or needs improvement."
}}
```

## Rules
- Set `needs_replan: true` if goal_completion < 0.6 or any critical issue found.
- Explain exactly what needs to be improved in replan_reason when setting needs_replan: true.
- If the agent correctly said it doesn't know the answer, this is still good (honesty).
- For simple questions with adequate answers, scores should be high.
"""


class Reflector:
    """Post-execution evaluator that determines if replanning is needed."""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter,
        model_name: str = "qwen2.5-7b-instruct",
        completion_threshold: float = 0.6,
    ) -> None:
        self.llm = llm_adapter
        self.model_name = model_name
        self.completion_threshold = completion_threshold

    async def reflect(self, state: AgentState) -> AgentState:
        """Evaluate execution results and determine next action.

        Args:
            state: AgentState after execution of all sub-tasks.

        Returns:
            AgentState with reflection results. May trigger replanning
            or mark the task as COMPLETED.
        """
        state.status = AgentTaskStatus.REFLECTING

        # Extract what the agent produced
        agent_output = self._extract_output(state)

        if not agent_output.strip():
            state.reflection_result = {
                "goal_completion": 0.0,
                "needs_replan": True,
                "replan_reason": "No output generated",
            }
            state.needs_replan = True
            state.replan_reason = "No output generated"
            state.status = AgentTaskStatus.REPLANNING
            return state

        # Build evaluation prompt
        user_prompt = self._build_evaluation_prompt(state, agent_output)

        messages = [
            ChatMessage(role="system", content=REFLECTOR_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_prompt),
        ]

        try:
            response = await self.llm.chat_completion(
                messages=messages,
                model=self.model_name,
                temperature=0.2,  # Low temperature for consistent evaluation
                max_tokens=512,
            )

            evaluation = self._parse_json_response(
                response.choices[0].message.content
            )
            state.reflection_result = evaluation

            # Determine if replanning is needed
            if evaluation.get("needs_replan", False) or evaluation.get(
                "goal_completion", 1.0
            ) < self.completion_threshold:
                state.needs_replan = True
                state.replan_reason = evaluation.get(
                    "replan_reason", "Goal completion below threshold"
                )
                state.status = AgentTaskStatus.REPLANNING
            else:
                state.needs_replan = False
                state.status = AgentTaskStatus.COMPLETED
                state.final_answer = agent_output

        except Exception as e:
            # On evaluation failure, accept the result with a warning
            state.needs_replan = False
            state.status = AgentTaskStatus.COMPLETED
            state.final_answer = agent_output
            state.reflection_result = {
                "goal_completion": 0.7,
                "summary": f"Evaluation failed: {str(e)}. Accepting result.",
            }

        return state

    def _extract_output(self, state: AgentState) -> str:
        """Extract the final output from the agent's execution steps."""
        # Collect thoughts/observations from the last step
        if not state.steps:
            return ""

        last_step = state.steps[-1]
        parts: list[str] = []

        if last_step.thought:
            parts.append(last_step.thought)
        if last_step.observation:
            parts.append(last_step.observation)

        return "\n\n".join(parts) if parts else ""

    def _build_evaluation_prompt(
        self, state: AgentState, agent_output: str
    ) -> str:
        """Build the evaluation prompt for the reflector."""
        prompt_parts = [
            f"**User Query**: {state.user_query}",
            f"**Agent Plan**: {state.plan.goal if state.plan else 'N/A'}",
            f"**Retrieved Knowledge**: {len(state.memory.retrieved_knowledge)} documents",
            f"**Execution Steps**: {len(state.steps)} steps taken",
            f"**Agent Output**:\n{agent_output[:2000]}",  # Limit for eval
            "\nPlease evaluate the agent's output.",
        ]
        return "\n\n".join(prompt_parts)

    def _parse_json_response(self, content: str) -> dict[str, Any]:
        """Extract JSON from LLM response."""
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content)
        if json_match:
            return json.loads(json_match.group(1))
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {
                "goal_completion": 0.5,
                "needs_replan": False,
                "summary": content[:200],
            }
