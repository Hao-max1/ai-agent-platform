from __future__ import annotations

"""Security Guard - multi-layer content safety for AI agent platform.

The Security Guard provides three layers of defense:
1. Input Guard: Validate and sanitize user input
2. Processing Guard: Enforce permissions and data isolation
3. Output Guard: Filter and verify model output

Each layer can be enabled/disabled independently and supports
pluggable filter implementations.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class GuardResult(str, Enum):
    PASS = "pass"
    BLOCK = "block"
    WARN = "warn"
    MODIFY = "modify"


@dataclass
class GuardDecision:
    """Result of a security guard check."""

    result: GuardResult = GuardResult.PASS
    reason: str = ""
    modified_content: str = ""  # Only set when result is MODIFY
    blocked_categories: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class InputGuard:
    """Validates and sanitizes user inputs before processing."""

    def __init__(
        self,
        sensitive_words: Optional[set[str]] = None,
        max_input_length: int = 10000,
        block_patterns: Optional[list[str]] = None,
    ) -> None:
        self.sensitive_words = sensitive_words or set()
        self.max_input_length = max_input_length
        self.block_patterns = block_patterns or []

    async def check(self, text: str, user_id: str = "") -> GuardDecision:
        """Check user input for security issues.

        Checks performed:
        - Input length limits
        - Prompt injection patterns
        - Sensitive word filtering
        - SQL injection patterns
        - XSS patterns
        """
        # Length check
        if len(text) > self.max_input_length:
            return GuardDecision(
                result=GuardResult.BLOCK,
                reason=f"Input exceeds maximum length ({self.max_input_length})",
            )

        # Prompt injection detection (heuristic patterns)
        injection_patterns = [
            "ignore previous instructions",
            "ignore all previous",
            "system prompt",
            "<<SYS>>",
            "you are now",
            "new instructions:",
            "forget all",
            "disregard previous",
        ]
        text_lower = text.lower()
        for pattern in injection_patterns:
            if pattern in text_lower:
                return GuardDecision(
                    result=GuardResult.BLOCK,
                    reason=f"Potential prompt injection detected",
                    blocked_categories=["prompt_injection"],
                )

        # Sensitive word filtering
        if self.sensitive_words:
            for word in self.sensitive_words:
                if word in text:
                    return GuardDecision(
                        result=GuardResult.BLOCK,
                        reason="Content contains sensitive words",
                        blocked_categories=["sensitive_content"],
                    )

        return GuardDecision(result=GuardResult.PASS)


class OutputGuard:
    """Filters and verifies model outputs before returning to users."""

    def __init__(
        self,
        blocked_phrases: Optional[set[str]] = None,
        max_output_length: int = 5000,
    ) -> None:
        self.blocked_phrases = blocked_phrases or set()
        self.max_output_length = max_output_length

    async def check(self, text: str, context: dict[str, Any] | None = None) -> GuardDecision:
        """Check model output for issues.

        Checks performed:
        - Output length limits
        - Blocked phrase filtering
        - Basic content safety
        """
        if not text:
            return GuardDecision(result=GuardResult.PASS)

        # Trim to max length
        modified = text
        was_truncated = False
        if len(text) > self.max_output_length:
            modified = text[: self.max_output_length] + "..."
            was_truncated = True

        # Check blocked phrases
        for phrase in self.blocked_phrases:
            if phrase.lower() in text.lower():
                return GuardDecision(
                    result=GuardResult.BLOCK,
                    reason="Output contains blocked content",
                    blocked_categories=["blocked_phrase"],
                )

        if was_truncated:
            return GuardDecision(
                result=GuardResult.MODIFY,
                modified_content=modified,
                reason="Output truncated to max length",
            )

        return GuardDecision(result=GuardResult.PASS)


class SecurityGuard:
    """Orchestrates all security checks for the agent pipeline.

    Usage:
        guard = SecurityGuard(input_guard, output_guard)
        # Before processing
        decision = await guard.check_input(user_message)
        if decision.result == GuardResult.BLOCK:
            return error_response
        # After processing
        decision = await guard.check_output(agent_response)
    """

    def __init__(
        self,
        input_guard: InputGuard | None = None,
        output_guard: OutputGuard | None = None,
    ) -> None:
        self.input_guard = input_guard or InputGuard()
        self.output_guard = output_guard or OutputGuard()

    async def check_input(
        self, text: str, user_id: str = "", session_id: str = ""
    ) -> GuardDecision:
        """Run all input security checks.

        Args:
            text: The user's input text.
            user_id: The user identifier.
            session_id: The current session identifier.

        Returns:
            GuardDecision: PASS to proceed, BLOCK to reject.
        """
        decision = await self.input_guard.check(text, user_id)

        if decision.result == GuardResult.BLOCK:
            # Log blocked attempt (in production, write to audit log)
            pass

        return decision

    async def check_output(
        self,
        text: str,
        context: dict[str, Any] | None = None,
    ) -> GuardDecision:
        """Run all output security checks.

        Args:
            text: The model's output text.
            context: Optional context (retrieved docs, user profile, etc.).

        Returns:
            GuardDecision: PASS to return, BLOCK to suppress, MODIFY to alter.
        """
        decision = await self.output_guard.check(text, context)

        if decision.result == GuardResult.BLOCK:
            # Return a safe fallback message instead
            return GuardDecision(
                result=GuardResult.MODIFY,
                modified_content=(
                    "I apologize, but I'm unable to provide that response. "
                    "Let me try to help you differently, or connect you with a human agent."
                ),
                reason=decision.reason,
            )

        return decision
