from __future__ import annotations

"""Standardized error codes and error response formatting.

Error code convention:
- Format: PREFIX_ERROR_TYPE
- Prefixes by module: AGENT, LLM, KNOWLEDGE, SECURITY, TENANT, COMMON
- HTTP status codes aligned with exceptions.py
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ErrorCode:
    """Structured error code definition."""

    code: str
    http_status: int
    message_template: str


# ===== Error Code Registry =====

ERROR_CODES: dict[str, ErrorCode] = {
    # Common
    "COMMON_INTERNAL_ERROR": ErrorCode(
        "COMMON_INTERNAL_ERROR", 500, "Internal server error: {detail}"
    ),
    "COMMON_VALIDATION_ERROR": ErrorCode(
        "COMMON_VALIDATION_ERROR", 422, "Validation failed: {detail}"
    ),
    "COMMON_NOT_FOUND": ErrorCode(
        "COMMON_NOT_FOUND", 404, "Resource not found: {resource_type}/{resource_id}"
    ),
    # LLM
    "LLM_ERROR": ErrorCode("LLM_ERROR", 502, "LLM request failed: {detail}"),
    "LLM_TIMEOUT": ErrorCode(
        "LLM_TIMEOUT", 504, "LLM request timed out after {timeout}s"
    ),
    "LLM_RATE_LIMITED": ErrorCode(
        "LLM_RATE_LIMITED", 429, "LLM rate limit exceeded: {detail}"
    ),
    "LLM_CIRCUIT_OPEN": ErrorCode(
        "LLM_CIRCUIT_OPEN", 503, "LLM circuit breaker open, retry later"
    ),
    "LLM_MODEL_NOT_FOUND": ErrorCode(
        "LLM_MODEL_NOT_FOUND", 404, "Model '{model}' not found or unhealthy"
    ),
    "LLM_TOKEN_LIMIT": ErrorCode(
        "LLM_TOKEN_LIMIT", 429, "Token quota exceeded. Used: {used}/{limit}"
    ),
    # Agent
    "AGENT_ERROR": ErrorCode("AGENT_ERROR", 500, "Agent execution failed: {detail}"),
    "AGENT_TIMEOUT": ErrorCode(
        "AGENT_TIMEOUT", 504, "Agent execution timed out after {timeout}s"
    ),
    "AGENT_LOOP_DETECTED": ErrorCode(
        "AGENT_LOOP_DETECTED", 500, "Agent loop detected at step {step}: {detail}"
    ),
    "AGENT_MAX_STEPS": ErrorCode(
        "AGENT_MAX_STEPS", 500, "Agent exceeded max steps ({max_steps})"
    ),
    "AGENT_TOOL_ERROR": ErrorCode(
        "AGENT_TOOL_ERROR", 500, "Tool '{tool_name}' execution failed: {detail}"
    ),
    # Knowledge
    "KNOWLEDGE_ERROR": ErrorCode(
        "KNOWLEDGE_ERROR", 500, "Knowledge operation failed: {detail}"
    ),
    "KNOWLEDGE_DOC_NOT_FOUND": ErrorCode(
        "KNOWLEDGE_DOC_NOT_FOUND", 404, "Document '{doc_id}' not found"
    ),
    "KNOWLEDGE_KB_NOT_FOUND": ErrorCode(
        "KNOWLEDGE_KB_NOT_FOUND", 404, "Knowledge base '{kb_id}' not found"
    ),
    "KNOWLEDGE_PROCESSING_ERROR": ErrorCode(
        "KNOWLEDGE_PROCESSING_ERROR", 422, "Document processing failed: {detail}"
    ),
    "KNOWLEDGE_RETRIEVAL_ERROR": ErrorCode(
        "KNOWLEDGE_RETRIEVAL_ERROR", 500, "Retrieval failed: {detail}"
    ),
    # Security
    "SECURITY_CONTENT_BLOCKED": ErrorCode(
        "SECURITY_CONTENT_BLOCKED", 422, "Content blocked by safety filter: {reason}"
    ),
    "SECURITY_AUTH_FAILED": ErrorCode(
        "SECURITY_AUTH_FAILED", 401, "Authentication failed: {detail}"
    ),
    "SECURITY_FORBIDDEN": ErrorCode(
        "SECURITY_FORBIDDEN", 403, "Insufficient permissions for {action}"
    ),
    "SECURITY_RATE_LIMITED": ErrorCode(
        "SECURITY_RATE_LIMITED", 429, "Rate limit exceeded. Max {limit}/s"
    ),
    "SECURITY_QUOTA_EXCEEDED": ErrorCode(
        "SECURITY_QUOTA_EXCEEDED", 429, "{resource} quota exceeded: {used}/{limit}"
    ),
    # Tenant
    "TENANT_NOT_FOUND": ErrorCode(
        "TENANT_NOT_FOUND", 404, "Tenant '{tenant_id}' not found"
    ),
    "TENANT_DISABLED": ErrorCode(
        "TENANT_DISABLED", 403, "Tenant '{tenant_id}' is disabled"
    ),
}


@dataclass
class ErrorResponse:
    """Standardized error response format."""

    error_code: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)
    trace_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.error_code,
                "message": self.message,
                "detail": self.detail,
                "trace_id": self.trace_id,
            }
        }


def format_error(
    error_code: str, trace_id: str = "", **kwargs: Any
) -> ErrorResponse:
    """Create a standardized error response.

    Args:
        error_code: Error code from ERROR_CODES registry.
        trace_id: Request trace ID for correlation.
        **kwargs: Values to format into the error message template.

    Returns:
        Formatted ErrorResponse.
    """
    ec = ERROR_CODES.get(error_code)
    if ec is None:
        ec = ERROR_CODES["COMMON_INTERNAL_ERROR"]
        kwargs["detail"] = f"Unknown error: {error_code}"

    try:
        message = ec.message_template.format(**kwargs)
    except KeyError:
        message = ec.message_template

    return ErrorResponse(
        error_code=ec.code,
        message=message,
        detail=kwargs,
        trace_id=trace_id,
    )
