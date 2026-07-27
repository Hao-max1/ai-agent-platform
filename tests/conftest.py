"""Pytest fixtures and configuration for the AI Agent Platform test suite."""

import pytest
from typing import AsyncGenerator

from src.llm.adapters.mock import MockAdapter


@pytest.fixture
def mock_llm_adapter():
    """Provide a mock LLM adapter for testing without real models."""
    return MockAdapter()


@pytest.fixture
def sample_session_id():
    """Return a consistent test session ID."""
    return "sess_test_001"


@pytest.fixture
def sample_tenant_id():
    """Return a consistent test tenant ID."""
    return "tenant_test_001"


@pytest.fixture
def sample_user_query():
    """Return a sample customer service query."""
    return "When will my order arrive?"


@pytest.fixture
def sample_conversation_history():
    """Return a sample conversation history."""
    return [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi! How can I help you today?"},
    ]
