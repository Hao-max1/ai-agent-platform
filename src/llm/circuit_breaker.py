from __future__ import annotations

"""Circuit breaker pattern for LLM gateway resilience.

States:
- CLOSED: Normal operation, requests pass through.
- OPEN: Failures exceeded threshold, all requests are rejected immediately.
- HALF_OPEN: Cooling period ended, a limited number of probes are allowed.
"""

import time
from dataclasses import dataclass, field
from enum import Enum


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreakerConfig:
    """Configuration for a circuit breaker."""

    failure_threshold: int = 5  # Consecutive failures to trip
    success_threshold: int = 2  # Successes in half-open to close
    timeout_seconds: float = 30.0  # Time in OPEN before transitioning to HALF_OPEN
    half_open_max_requests: int = 3  # Max probe requests in HALF_OPEN
    error_rate_threshold: float = 0.5  # Error rate threshold (0-1) for adaptive tripping
    latency_threshold_ms: float = 10_000.0  # P50 latency threshold for tripping


@dataclass
class CircuitBreakerState:
    """Runtime state for a single circuit breaker."""

    name: str
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: float = 0.0
    last_state_change: float = field(default_factory=time.monotonic)
    total_failures: int = 0
    total_successes: int = 0
    half_open_requests: int = 0


class CircuitBreaker:
    """Single circuit breaker for one model/service."""

    def __init__(self, name: str, config: CircuitBreakerConfig | None = None) -> None:
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.state_data = CircuitBreakerState(name=name)

    def is_open(self) -> bool:
        """Check if the circuit is currently open (rejecting requests)."""
        if self.state_data.state == CircuitState.CLOSED:
            return False

        if self.state_data.state == CircuitState.OPEN:
            # Check if timeout has elapsed
            elapsed = time.monotonic() - self.state_data.last_state_change
            if elapsed >= self.config.timeout_seconds:
                self._transition_to(CircuitState.HALF_OPEN)
                return False
            return True

        # HALF_OPEN: allow limited probe requests
        if self.state_data.half_open_requests >= self.config.half_open_max_requests:
            return True
        self.state_data.half_open_requests += 1
        return False

    def record_success(self) -> None:
        """Record a successful request."""
        self.state_data.total_successes += 1

        if self.state_data.state == CircuitState.HALF_OPEN:
            self.state_data.success_count += 1
            if self.state_data.success_count >= self.config.success_threshold:
                self._transition_to(CircuitState.CLOSED)
                self._reset_counts()
        elif self.state_data.state == CircuitState.CLOSED:
            # Reset failure count on success in closed state
            self.state_data.failure_count = 0

    def record_failure(self, latency_ms: float = 0.0) -> None:
        """Record a failed request."""
        self.state_data.total_failures += 1
        self.state_data.failure_count += 1
        self.state_data.last_failure_time = time.monotonic()

        if self.state_data.state == CircuitState.HALF_OPEN:
            self._transition_to(CircuitState.OPEN)
            self.state_data.success_count = 0
        elif (
            self.state_data.state == CircuitState.CLOSED
            and self.state_data.failure_count >= self.config.failure_threshold
        ):
            self._transition_to(CircuitState.OPEN)
        elif (
            self.state_data.state == CircuitState.CLOSED
            and latency_ms > self.config.latency_threshold_ms
        ):
            # Adaptive: high latency can also trip the circuit
            self._transition_to(CircuitState.OPEN)

    def _transition_to(self, new_state: CircuitState) -> None:
        """Transition to a new circuit state."""
        old_state = self.state_data.state
        self.state_data.state = new_state
        self.state_data.last_state_change = time.monotonic()
        self.state_data.half_open_requests = 0

        if new_state == CircuitState.CLOSED:
            self._reset_counts()

    def _reset_counts(self) -> None:
        """Reset success/failure counters."""
        self.state_data.failure_count = 0
        self.state_data.success_count = 0
        self.state_data.half_open_requests = 0

    @property
    def metrics(self) -> dict:
        """Get current metrics for monitoring."""
        return {
            "name": self.name,
            "state": self.state_data.state,
            "failure_count": self.state_data.failure_count,
            "total_failures": self.state_data.total_failures,
            "total_successes": self.state_data.total_successes,
        }


class CircuitBreakerRegistry:
    """Registry managing circuit breakers for multiple services."""

    def __init__(self) -> None:
        self._breakers: dict[str, CircuitBreaker] = {}

    def get_or_create(self, name: str, config: CircuitBreakerConfig | None = None) -> CircuitBreaker:
        """Get an existing circuit breaker or create a new one."""
        if name not in self._breakers:
            self._breakers[name] = CircuitBreaker(name, config)
        return self._breakers[name]

    def is_open(self, name: str) -> bool:
        """Check if a circuit breaker is open for the given name."""
        breaker = self._breakers.get(name)
        if breaker is None:
            return False
        return breaker.is_open()

    def get_all_metrics(self) -> list[dict]:
        """Get metrics for all registered circuit breakers."""
        return [b.metrics for b in self._breakers.values()]
