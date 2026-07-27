"""Static chat web page."""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["chat-ui"])

CHAT_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI 客服助手</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Microsoft YaHei", sans-serif;
            background: #f0f2f5;
            display: flex; justify-content: center; align-items: center;
            min-height: 100vh;
        }
        .chat-container {
            width: 100%; max-width: 700px; height: 90vh;
            background: #fff; border-radius: 12px;
            box-shadow: 0 2px 20px rgba(0,0,0,0.1);
            display: flex; flex-direction: column; overflow: hidden;
        }
        .chat-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #fff; padding: 16px 20px;
            font-size: 18px; font-weight: 600;
            display: flex; align-items: center; gap: 10px;
        }
        .chat-header .dot { width: 10px; height: 10px; background: #4ade80; border-radius: 50%; animation: pulse 2s infinite; }
        @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.4; } }
        .chat-messages {
            flex: 1; overflow-y: auto; padding: 20px;
            display: flex; flex-direction: column; gap: 12px;
        }
        .message { max-width: 80%; padding: 12px 16px; border-radius: 12px; line-height: 1.6; word-break: break-word; white-space: pre-wrap; }
        .message.user { align-self: flex-end; background: #667eea; color: #fff; border-bottom-right-radius: 4px; }
        .message.assistant { align-self: flex-start; background: #f0f2f5; color: #333; border-bottom-left-radius: 4px; }
        .message.assistant .avatar { font-size: 24px; margin-right: 8px; }
        .chat-input-area {
            padding: 16px 20px; border-top: 1px solid #e5e7eb;
            display: flex; gap: 10px;
        }
        .chat-input-area input {
            flex: 1; padding: 12px 16px; border: 1px solid #d1d5db;
            border-radius: 24px; font-size: 15px; outline: none;
            transition: border-color 0.2s;
        }
        .chat-input-area input:focus { border-color: #667eea; }
        .chat-input-area button {
            padding: 12px 24px; background: #667eea; color: #fff;
            border: none; border-radius: 24px; font-size: 15px;
            cursor: pointer; transition: background 0.2s;
        }
        .chat-input-area button:hover { background: #5a6fd6; }
        .chat-input-area button:disabled { background: #a5b4fc; cursor: not-allowed; }
        .typing { padding: 12px 16px; color: #999; font-size: 14px; }
        .quick-btns { display: flex; gap: 8px; flex-wrap: wrap; padding: 8px 20px; }
        .quick-btns button {
            padding: 6px 14px; background: #fff; border: 1px solid #e5e7eb;
            border-radius: 16px; font-size: 13px; cursor: pointer;
            transition: all 0.2s; color: #555;
        }
        .quick-btns button:hover { border-color: #667eea; color: #667eea; background: #f5f3ff; }
    </style>
</head>
<body>
    <div class="chat-container">
        <div class="chat-header">
            <div class="dot"></div>
            AI 客服助手 - 在线
        </div>
        <div class="chat-messages" id="messages">
            <div class="message assistant">
                👋 您好！我是AI客服助手。请问有什么可以帮您的？<br><br>
                您可以尝试：<br>
                • 输入「<b>退款</b>」了解退款流程<br>
                • 输入「<b>物流</b>」查询物流状态<br>
                • 输入「<b>帮助</b>」查看更多功能<br>
                • 输入「<b>人工</b>」转接人工客服
            </div>
        </div>
        <div class="quick-btns" id="quickBtns">
            <button onclick="sendQuick('退款')">💰 退款流程</button>
            <button onclick="sendQuick('物流')">📦 查询物流</button>
            <button onclick="sendQuick('退货')">📋 退货流程</button>
            <button onclick="sendQuick('人工')">👩‍💼 转人工</button>
            <button onclick="sendQuick('帮助')">❓ 帮助</button>
        </div>
        <div class="chat-input-area">
            <input type="text" id="userInput" placeholder="输入您的问题..." onkeypress="if(event.key==='Enter') sendMessage()">
            <button id="sendBtn" onclick="sendMessage()">发送</button>
        </div>
    </div>

    <script>
        let sessionId = null;

        function addMessage(role, content) {
            const div = document.createElement('div');
            div.className = 'message ' + role;
            div.textContent = content;
            document.getElementById('messages').appendChild(div);
            document.getElementById('messages').scrollTop = document.getElementById('messages').scrollHeight;
        }

        function showTyping() {
            const div = document.createElement('div');
            div.className = 'typing';
            div.id = 'typing-indicator';
            div.textContent = 'AI 正在输入...';
            document.getElementById('messages').appendChild(div);
            document.getElementById('messages').scrollTop = document.getElementById('messages').scrollHeight;
        }

        function hideTyping() {
            const el = document.getElementById('typing-indicator');
            if (el) el.remove();
        }

        async function sendMessage() {
            const input = document.getElementById('userInput');
            const message = input.value.trim();
            if (!message) return;

            input.value = '';
            input.disabled = true;
            document.getElementById('sendBtn').disabled = true;

            addMessage('user', message);
            showTyping();

            try {
                const body = { message: message, channel: 'web' };
                if (sessionId) body.session_id = sessionId;

                const resp = await fetch('/api/v1/chat/send', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(body),
                });
                const data = await resp.json();
                hideTyping();
                sessionId = data.session_id;
                addMessage('assistant', data.content);
            } catch (e) {
                hideTyping();
                addMessage('assistant', '网络错误，请稍后重试 😥');
            }

            input.disabled = false;
            document.getElementById('sendBtn').disabled = false;
            input.focus();
        }

        function sendQuick(text) {
            document.getElementById('userInput').value = text;
            sendMessage();
        }
    </script>
</body>
</html>"""


@router.get("/chat", response_class=HTMLResponse)
async def chat_ui():
    return CHAT_PAGE
