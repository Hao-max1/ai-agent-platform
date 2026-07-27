from __future__ import annotations

"""Agent Planner - intent recognition and task decomposition.

The Planner is the first node in the Agent reasoning loop.
It analyzes the user's query and creates a structured execution plan.

Responsibilities:
1. Intent classification - what does the user want?
2. Task decomposition - break complex queries into sub-tasks
3. Tool selection - identify tools needed for each sub-task
4. Plan generation - create a dependency-ordered execution plan
"""

import json
import re
from typing import Any

from src.agent.state import AgentState
from src.agent.types import AgentTaskStatus, ExecutionPlan, SubTask
from src.llm.adapters.base import BaseLLMAdapter, ChatMessage

PLANNER_SYSTEM_PROMPT = """You are a planning specialist for an AI customer service agent.

Your job is to analyze user queries and create structured execution plans.

## Available Tools
{tools_description}

## Output Format
You MUST respond with a valid JSON object:
```json
{{
    "intent": "intent_category",
    "reasoning": "step by step reasoning about how to solve this",
    "sub_tasks": [
        {{
            "id": "task_1",
            "description": "what this sub-task does",
            "tools_needed": ["tool_name"],
            "depends_on": []
        }}
    ],
    "expected_answer_type": "text|ticket|faq|action"
}}
```

## Rules
- For simple greetings, a single sub-task is sufficient.
- For questions requiring knowledge retrieval, add a search step before answering.
- For service requests (refund, ticket), plan for data collection + action steps.
- Keep sub-tasks minimal: prefer 1-3 unless genuinely complex.
- Always validate dependencies: task B depends on task A only if B needs A's output.
"""


class Planner:
    """Intent classifier and task decomposition component."""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter,
        model_name: str = "qwen2.5-7b-instruct",
    ) -> None:
        self.llm = llm_adapter
        self.model_name = model_name

    async def plan(self, state: AgentState) -> AgentState:
        """Analyze user query and generate an execution plan.

        Args:
            state: Current AgentState with user_query populated.

        Returns:
            Updated AgentState with plan and status set to EXECUTING.
        """
        state.status = AgentTaskStatus.PLANNING

        # Build tools description for the prompt
        tools_desc = self._format_tools(state.available_tools)

        system_prompt = PLANNER_SYSTEM_PROMPT.format(tools_description=tools_desc)

        user_prompt = f"User Query: {state.user_query}\n\nGenerate an execution plan."

        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt),
        ]

        try:
            response = await self.llm.chat_completion(
                messages=messages,
                model=self.model_name,
                temperature=0.3,  # Lower temperature for planning
                max_tokens=1024,
            )

            plan_dict = self._parse_json_response(response.choices[0].message.content)
            state.plan = self._create_execution_plan(plan_dict)
            state.status = AgentTaskStatus.EXECUTING

            # Track token usage
            self._track_tokens(state, response)

        except Exception as e:
            # If planning fails, fallback to simple chat plan
            state.plan = ExecutionPlan(
                goal=state.user_query,
                sub_tasks=[SubTask(id="task_direct", description="Direct response")],
                reasoning="Planning failed, falling back to direct response",
            )
            state.status = AgentTaskStatus.EXECUTING

        return state

    def _format_tools(self, tools: list[dict[str, Any]]) -> str:
        """Format available tools for the planner prompt."""
        if not tools:
            return "No tools available. Answer directly from knowledge."

        lines = []
        for tool in tools:
            func = tool.get("function", tool)
            lines.append(f"- **{func['name']}**: {func.get('description', 'No description')}")
        return "\n".join(lines)

    def _parse_json_response(self, content: str) -> dict[str, Any]:
        """Extract and parse JSON from LLM response."""
        # Try to find JSON block in markdown
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content)
        if json_match:
            return json.loads(json_match.group(1))

        # Try direct JSON parse
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # Return minimal plan on parse failure
        return {
            "intent": "unknown",
            "reasoning": "Failed to parse structured response",
            "sub_tasks": [{"id": "task_fallback", "description": content[:500]}],
        }

    def _create_execution_plan(self, plan_dict: dict[str, Any]) -> ExecutionPlan:
        """Convert parsed plan dict to ExecutionPlan object."""
        sub_tasks = []
        for st in plan_dict.get("sub_tasks", []):
            sub_tasks.append(
                SubTask(
                    id=st.get("id", f"task_{len(sub_tasks)}"),
                    description=st.get("description", ""),
                    tools_needed=st.get("tools_needed", []),
                    depends_on=st.get("depends_on", []),
                )
            )

        return ExecutionPlan(
            goal=plan_dict.get("goal", ""),
            reasoning=plan_dict.get("reasoning", ""),
            sub_tasks=sub_tasks,
        )

    def _track_tokens(self, state: AgentState, response: Any) -> None:
        """Track token usage from LLM response."""
        if hasattr(response, "usage"):
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if hasattr(usage, "prompt_tokens") else 0
            completion_tokens = (
                usage.completion_tokens if hasattr(usage, "completion_tokens") else 0
            )
            state.total_tokens["prompt"] = (
                state.total_tokens.get("prompt", 0) + prompt_tokens
            )
            state.total_tokens["completion"] = (
                state.total_tokens.get("completion", 0) + completion_tokens
            )
