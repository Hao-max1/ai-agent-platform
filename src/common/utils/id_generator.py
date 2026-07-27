"""Utility helpers for common operations."""

from uuid import uuid4


def generate_id(prefix: str = "") -> str:
    """Generate a unique ID with optional prefix.

    Args:
        prefix: Optional prefix for the ID (e.g., 'sess', 'msg', 'task').

    Returns:
        A unique ID string like 'sess_a1b2c3d4'.
    """
    short_uuid = uuid4().hex[:12]
    if prefix:
        return f"{prefix}_{short_uuid}"
    return short_uuid
