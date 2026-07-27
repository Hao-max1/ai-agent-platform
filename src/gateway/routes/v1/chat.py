"""Chat API endpoints."""

import uuid
from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    session_id: Optional[str] = Field(default=None)
    message: str = Field(...)
    channel: str = Field(default="web")


class ChatResponse(BaseModel):
    session_id: str
    message_id: str
    content: str
    role: str = "assistant"


# 内置客服回复（无需外部模型）
REPLIES = {
    "你好": "您好！我是AI客服助手，有什么可以帮您的？",
    "退款": "退款一般在3-7个工作日到账。请提供您的订单号，我帮您查询进度。",
    "物流": "您可以提供订单号，我帮您查看物流状态。",
    "退货": "退货流程：1) 提交退货申请 2) 等待审核 3) 寄回商品 4) 退款到账。需要我帮您创建退货工单吗？",
    "人工": "好的，正在为您转接人工客服，请稍候...",
    "帮助": "我可以帮您：\n- 查询订单状态\n- 处理退款/退货\n- 解答产品问题\n- 转接人工客服\n\n请问您需要什么帮助？",
}


def get_reply(message: str) -> str:
    """根据关键词匹配回复，没有匹配则返回通用回复。"""
    for keyword, reply in REPLIES.items():
        if keyword in message:
            return reply
    return f"收到您的问题：「{message}」\n\n您可以回复以下关键词快速获取帮助：\n- **退款** - 了解退款流程\n- **物流** - 查询物流状态\n- **退货** - 了解退货流程\n- **人工** - 转接人工客服\n- **帮助** - 查看所有功能"


@router.post("/chat/send", response_model=ChatResponse)
async def chat_send(request: ChatRequest) -> ChatResponse:
    session_id = request.session_id or f"sess_{uuid.uuid4().hex[:8]}"
    message_id = f"msg_{uuid.uuid4().hex[:8]}"
    reply = get_reply(request.message)

    return ChatResponse(
        session_id=session_id,
        message_id=message_id,
        content=reply,
    )
