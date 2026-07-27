from __future__ import annotations

"""Custom exception hierarchy for the AI Agent Platform.

Design principles:
- Every exception maps to a specific HTTP status code and error code
- Error codes follow pattern: MODULE_ERROR_TYPE (e.g., AGENT_TIMEOUT)
- Exceptions carry structured detail for debugging and user feedback
"""

from typing import Any, Optional


class AppException(Exception):
    """Base exception for all application errors."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"
    message: str = "An unexpected error occurred."

    def __init__(
        self,
        message: Optional[str] = None,
        detail: Optional[dict[str, Any]] = None,
        cause: Optional[Exception] = None,
    ) -> None:
        self.message = message or self.message
        self.detail = detail or {}
        self.cause = cause
        super().__init__(self.message)


# ===== LLM Exceptions =====


class LLMException(AppException):
    """Base LLM gateway exception."""

    status_code = 502
    error_code = "LLM_ERROR"


class LLMTimeoutError(LLMException):
    """LLM request timed out."""

    status_code = 504
    error_code = "LLM_TIMEOUT"


class LLMRateLimitError(LLMException):
    """LLM rate limit exceeded."""

    status_code = 429
    error_code = "LLM_RATE_LIMITED"


class LLMCircuitBreakerError(LLMException):
    """Circuit breaker is open, all requests blocked."""

    status_code = 503
    error_code = "LLM_CIRCUIT_OPEN"


class LLMModelNotFoundError(LLMException):
    """Requested model not found or not healthy."""

    status_code = 404
    error_code = "LLM_MODEL_NOT_FOUND"


class LLMTokenLimitError(LLMException):
    """Token quota exceeded for tenant/user."""

    status_code = 429
    error_code = "LLM_TOKEN_LIMIT"


# ===== Agent Exceptions =====


class AgentException(AppException):
    """Base Agent exception."""

    status_code = 500
    error_code = "AGENT_ERROR"


class AgentTimeoutError(AgentException):
    """Agent execution timed out."""

    status_code = 504
    error_code = "AGENT_TIMEOUT"


class AgentLoopDetectedError(AgentException):
    """Agent is stuck in a loop."""

    status_code = 500
    error_code = "AGENT_LOOP_DETECTED"


class AgentMaxStepsError(AgentException):
    """Agent exceeded maximum steps."""

    status_code = 500
    error_code = "AGENT_MAX_STEPS"


class AgentToolExecutionError(AgentException):
    """Tool execution failed within Agent."""

    status_code = 500
    error_code = "AGENT_TOOL_ERROR"


# ===== Knowledge / RAG Exceptions =====


class KnowledgeException(AppException):
    """Base knowledge management exception."""

    status_code = 500
    error_code = "KNOWLEDGE_ERROR"


class DocumentNotFoundError(KnowledgeException):
    """Document not found."""

    status_code = 404
    error_code = "KNOWLEDGE_DOC_NOT_FOUND"


class DocumentProcessingError(KnowledgeException):
    """Document processing failed."""

    status_code = 422
    error_code = "KNOWLEDGE_PROCESSING_ERROR"


class KnowledgeBaseNotFoundError(KnowledgeException):
    """Knowledge base not found."""

    status_code = 404
    error_code = "KNOWLEDGE_KB_NOT_FOUND"


class RetrievalError(KnowledgeException):
    """Retrieval operation failed."""

    status_code = 500
    error_code = "KNOWLEDGE_RETRIEVAL_ERROR"


# ===== Security Exceptions =====


class SecurityException(AppException):
    """Base security exception."""

    status_code = 403
    error_code = "SECURITY_ERROR"


class ContentBlockedError(SecurityException):
    """Content blocked by safety filters."""

    status_code = 422
    error_code = "SECURITY_CONTENT_BLOCKED"


class AuthenticationError(SecurityException):
    """Authentication failed."""

    status_code = 401
    error_code = "SECURITY_AUTH_FAILED"


class AuthorizationError(SecurityException):
    """Insufficient permissions."""

    status_code = 403
    error_code = "SECURITY_FORBIDDEN"


class RateLimitError(SecurityException):
    """Rate limit exceeded."""

    status_code = 429
    error_code = "SECURITY_RATE_LIMITED"


class QuotaExceededError(SecurityException):
    """Resource quota exceeded."""

    status_code = 429
    error_code = "SECURITY_QUOTA_EXCEEDED"


# ===== Tenant Exceptions =====


class TenantException(AppException):
    """Base tenant exception."""

    status_code = 400
    error_code = "TENANT_ERROR"


class TenantNotFoundError(TenantException):
    """Tenant not found."""

    status_code = 404
    error_code = "TENANT_NOT_FOUND"


class TenantDisabledError(TenantException):
    """Tenant is disabled."""

    status_code = 403
    error_code = "TENANT_DISABLED"


# ===== Validation Exceptions =====


class ValidationException(AppException):
    """Request validation failed."""

    status_code = 422
    error_code = "VALIDATION_ERROR"


class ResourceNotFoundError(AppException):
    """Generic resource not found."""

    status_code = 404
    error_code = "RESOURCE_NOT_FOUND"
