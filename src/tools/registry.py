from __future__ import annotations

"""Tool Registry - centralized management of Agent-callable tools."""

from typing import Any, Optional


class ToolRegistry:
    """Registry for all tools available to the Agent."""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}  # tool_name -> definition
        self._handlers: dict[str, Any] = {}  # tool_name -> callable

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Any,
        **meta: Any,
    ) -> None:
        """Register a tool with its definition and handler.

        Args:
            name: Unique tool name (e.g., 'search_knowledge').
            description: Human-readable description for the LLM.
            parameters: JSON Schema for the tool's parameters.
            handler: Async callable that executes the tool.
            **meta: Additional metadata (timeout, retry, permissions, etc.).
        """
        self._tools[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
            "meta": {
                "timeout": meta.get("timeout", 30),
                "max_retries": meta.get("max_retries", 3),
                "category": meta.get("category", "general"),
                "permissions": meta.get("permissions", []),
            },
        }
        self._handlers[name] = handler

    def deregister(self, name: str) -> None:
        """Remove a tool from the registry."""
        self._tools.pop(name, None)
        self._handlers.pop(name, None)

    def get_definition(self, name: str) -> dict[str, Any] | None:
        """Get a tool's function definition (for LLM function calling)."""
        tool = self._tools.get(name)
        return tool["function"] if tool else None

    def get_all_definitions(self) -> list[dict[str, Any]]:
        """Get all registered tool definitions."""
        return [t["function"] for t in self._tools.values()]

    def get_handler(self, name: str) -> Any | None:
        """Get a tool's handler function."""
        return self._handlers.get(name)

    def get_tools_for_tenant(
        self, tenant_id: str, permissions: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Get tools available to a specific tenant."""
        permissions = permissions or []
        available = []
        for name, tool in self._tools.items():
            required = tool["meta"].get("permissions", [])
            if not required or any(p in permissions for p in required):
                available.append(tool["function"])
        return available
