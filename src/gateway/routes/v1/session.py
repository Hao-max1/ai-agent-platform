from __future__ import annotations

"""Session management API endpoints."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

router = APIRouter(tags=["sessions"])


class SessionInfo(BaseModel):
    session_id: str
    status: str
    channel: str
    message_count: int
    created_at: str


class SessionListResponse(BaseModel):
    sessions: list[SessionInfo]
    total: int


@router.get("/sessions/{session_id}", response_model=SessionInfo)
async def get_session(session_id: str) -> SessionInfo:
    """Get session details."""
    return SessionInfo(
        session_id=session_id,
        status="active",
        channel="web",
        message_count=0,
        created_at="2026-01-01T00:00:00Z",
    )


@router.delete("/sessions/{session_id}")
async def close_session(session_id: str) -> dict:
    """Close a session."""
    return {"session_id": session_id, "status": "closed"}
