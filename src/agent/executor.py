from __future__ import annotations

"""Agent Executor - sub-task execution with tool calling (ReAct pattern).

The Executor processes one sub-task at a time using the ReAct loop:
1. Think: Analyze the current state and decide what to do
2. Act: Execute tool calls or generate a direct response
3. Observe: Process tool results

It communicates with the LLM via function calling to decide when
to use tools vs. when to respond directly.
"""

import json
import time
from typing import Any

from src.agent.state import AgentState
from src.agent.types import (
    AgentTaskStatus,
    ExecutionStep,
    StepType,
    SubTask,
    ToolCall,
)
from src.llm.adapters.base import BaseLLMAdapter, ChatMessage

EXECUTOR_SYSTEM_PROMPT = """You are a customer service AI agent. Help users professionally and accurately.

## Guidelines
- Use the available tools to look up information before answering.
- If the knowledge base doesn't contain the answer, be honest and suggest transferring to a human agent.
- Always cite sources when answering from retrieved documents.
- Be concise but thorough.
- When creating tickets or taking actions, confirm with the user first for sensitive operations.

## Current Context
{context}
"""


class Executor:
    """Sub-task executor implementing the ReAct (Reasoning + Acting) pattern."""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter,
        model_name: str = "qwen2.5-72b-instruct",
        tool_executor: Any = None,  # ToolExecutor from tools module
    ) -> None:
        self.llm = llm_adapter
        self.model_name = model_name
        self.tool_executor = tool_executor

    async def execute(self, state: AgentState) -> AgentState:
        """Execute the next pending sub-task in the execution plan.

        Args:
            state: AgentState with an active execution plan.

        Returns:
            Updated AgentState. If all sub-tasks are done, may set COMPLETED.
        """
        if state.is_terminal():
            return state

        state.status = AgentTaskStatus.EXECUTING

        # Find the next sub-task to execute
        sub_task = self._get_next_sub_task(state)
        if sub_task is None:
            # All sub-tasks done
            return state

        state.current_sub_task = sub_task

        try:
            step = await self._execute_sub_task(state, sub_task)
            state.steps.append(step)

            # Mark sub-task as completed
            sub_task.status = "completed"
            state.completed_sub_tasks.append(sub_task.id)

            # Check if all sub-tasks are done
            if all(
                st.status == "completed"
                for st in (state.plan.sub_tasks if state.plan else [])
            ):
                state.status = AgentTaskStatus.REFLECTING

        except Exception as e:
            state.status = AgentTaskStatus.FAILED
            state.error_message = f"Execution failed: {str(e)}"

        return state

    async def _execute_sub_task(
        self, state: AgentState, sub_task: SubTask
    ) -> ExecutionStep:
        """Execute a single sub-task using ReAct pattern.

        This may involve multiple LLM calls if the agent decides
        to use tools (think -> act -> observe -> think -> ...).
        """
        step_id = f"step_{state.step_count}_{sub_task.id}"

        # Build the messages for this sub-task
        messages = self._build_messages(state, sub_task)

        start_time = time.monotonic()
        response = await self.llm.chat_completion(
            messages=messages,
            model=self.model_name,
            temperature=0.7,
            max_tokens=2048,
            tools=state.available_tools,
            tool_choice="auto",
        )
        latency = int((time.monotonic() - start_time) * 1000)

        choice = response.choices[0]
        step = ExecutionStep(
            step_id=step_id,
            sub_task_id=sub_task.id,
            step_type=StepType.THINK,
        )

        # Check if the model wants to call a tool
        if choice.message.tool_calls:
            tool_call_data = choice.message.tool_calls[0]
            tool_call = ToolCall(
                id=tool_call_data.get("id", step_id),
                name=tool_call_data["function"]["name"],
                arguments=json.loads(tool_call_data["function"]["arguments"]),
                status="pending",
            )

            step.step_type = StepType.TOOL_CALL
            step.thought = choice.message.content
            step.action = tool_call

            # Execute the tool
            tool_result = await self._execute_tool(tool_call)
            tool_call.result = tool_result.get("result")
            tool_call.status = tool_result.get("status", "success")
            tool_call.latency_ms = tool_result.get("latency_ms")
            tool_call.error = tool_result.get("error")

            step.observation = str(tool_result.get("result", ""))

            # If tool succeeded, we need one more LLM call to process the result
            if tool_call.status == "success":
                followup = await self._process_tool_result(
                    state, sub_task, tool_call
                )
                if followup:
                    step.observation += f"\n\nProcessed: {followup}"
        else:
            # Direct response without tool usage
            step.thought = choice.message.content

        return step

    async def _execute_tool(self, tool_call: ToolCall) -> dict[str, Any]:
        """Execute a tool call through the tool executor."""
        if self.tool_executor is None:
            return {
                "result": "Tool executor not available",
                "status": "failed",
                "error": "No tool executor configured",
            }

        try:
            start = time.monotonic()
            result = await self.tool_executor.execute(
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
            )
            latency = int((time.monotonic() - start) * 1000)
            return {"result": result, "status": "success", "latency_ms": latency}
        except Exception as e:
            return {"result": None, "status": "failed", "error": str(e)}

    async def _process_tool_result(
        self, state: AgentState, sub_task: SubTask, tool_call: ToolCall
    ) -> str | None:
        """Process tool result and generate a response based on it."""
        messages = [
            ChatMessage(
                role="system",
                content="Based on the tool result, provide a helpful response to the user.",
            ),
            ChatMessage(
                role="user",
                content=f"Tool '{tool_call.name}' returned: {tool_call.result}\n\n"
                f"Original task: {sub_task.description}\n"
                f"Generate a natural language response for the user.",
            ),
        ]

        try:
            response = await self.llm.chat_completion(
                messages=messages,
                model=self.model_name,
                temperature=0.7,
                max_tokens=1024,
            )
            return response.choices[0].message.content
        except Exception:
            return None

    def _get_next_sub_task(self, state: AgentState) -> SubTask | None:
        """Get the next pending sub-task, respecting dependencies."""
        if state.plan is None:
            return None

        for sub_task in state.plan.sub_tasks:
            if sub_task.status == "completed":
                continue
            # Check dependencies
            if all(dep in state.completed_sub_tasks for dep in sub_task.depends_on):
                return sub_task

        return None

    def _build_messages(
        self, state: AgentState, sub_task: SubTask
    ) -> list[ChatMessage]:
        """Build the message list for the LLM call."""
        messages = [ChatMessage(role="system", content=EXECUTOR_SYSTEM_PROMPT.format(
            context=f"Task: {sub_task.description}\nGoal: {state.plan.goal if state.plan else 'Help the user'}"
        ))]

        # Add relevant knowledge
        if state.memory.retrieved_knowledge:
            knowledge_text = "\n\n".join(
                f"[Source: {k.get('source', 'unknown')}]\n{k.get('content', '')}"
                for k in state.memory.retrieved_knowledge[:5]
            )
            messages.append(
                ChatMessage(
                    role="system",
                    content=f"Relevant knowledge:\n{knowledge_text}",
                )
            )

        # Add conversation history
        messages.extend(
            ChatMessage(role=m["role"], content=m["content"])
            for m in state.memory.messages[-10:]  # Last 10 messages
        )

        # Add current task
        messages.append(
            ChatMessage(
                role="user", content=f"Execute this task: {sub_task.description}"
            )
        )

        return messages
