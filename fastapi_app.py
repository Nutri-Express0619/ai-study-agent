
import logging
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent.graph import graph
from memory import (
    create_session,
    delete_session,
    list_sessions,
    get_messages,
    add_message,
)


logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Study Agent API",
    description="通过 FastAPI 调用 LangGraph AI 学习助手",
    version="1.0.0",
)


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1000,
        description="用户提出的问题，长度为 1 到 1000 个字符",
    )


def execute_chat(question: str, session_id: str, thread_id: str):
    """
    执行指定会话的聊天任务。

    session_id：用于隔离聊天历史。
    thread_id：用于隔离 LangGraph Checkpoint。
    """
    question = question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="question 不能为空",
        )

    # 1. 保存当前会话的用户输入
    add_message("user", question, session_id=session_id)

    # 2. 获取当前会话的聊天历史
    chat_history = get_messages(session_id=session_id)

    # 3. 构造 Agent 初始状态
    initial_state = {
        "question": question,
        "thought": None,
        "action": None,
        "observation": None,
        "answer": None,
        "step": 0,
        "source": None,
        "chat_history": chat_history,
        "long_memory": None,
        "memory_used": False,
        "new_memory": None,
        "memory_saved": False,
    }

    # 4. 调用 LangGraph
    try:
        state = graph.invoke(
            initial_state,
            config={
                "configurable": {
                    "thread_id": thread_id,
                }
            },
        )

    except Exception:
        logger.exception(
            "LangGraph 执行失败，session_id=%s",
            session_id,
        )

        raise HTTPException(
            status_code=500,
            detail="AI 助手执行失败，请检查服务端日志。",
        )

    # 5. 检查 Agent 执行结果
    if state.get("has_error", False):
        raise HTTPException(
            status_code=502,
            detail={
                "code": "OUTPUT_CONSTRAINT_VALIDATION_FAILED",
                "message": state.get("error")
                or "AI 助手未能生成符合要求的回答。",
            },
        )

    answer = state.get("answer")

    if not answer:
        raise HTTPException(
            status_code=502,
            detail={
                "code": "EMPTY_ANSWER",
                "message": "AI 助手未能生成有效回答。",
            },
        )

    # 6. 保存当前会话的 AI 回答
    add_message(
        "assistant",
        answer,
        session_id=session_id,
    )

    return {
        "question": question,
        "answer": answer,
        "source": state.get("source"),
        "session_id": session_id,
        "status": "success",
    }


@app.get("/")
def home():
    return {
        "message": "AI Study Agent API is running",
        "project": "AI Study Agent",
        "status": "running",
    }


@app.get("/weather")
def get_weather(city: str = "Beijing"):
    return {
        "city": city,
        "weather": "Sunny",
        "temperature": 25,
    }


# ============================
# 会话管理接口
# ============================

@app.post("/sessions")
def create_new_session():
    """
    创建一个新的聊天会话。
    """
    session_id = str(uuid4())

    create_session(session_id)

    return {
        "session_id": session_id,
        "status": "success",
        "message": "会话创建成功",
    }


@app.get("/sessions")
def get_session_list():
    """
    获取当前所有会话。
    """
    sessions = list_sessions()

    return {
        "sessions": [
            {"session_id": session_id}
            for session_id in sessions
        ],
        "total": len(sessions),
    }


@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str):
    """
    获取指定会话的聊天历史。
    """
    if session_id not in list_sessions():
        raise HTTPException(
            status_code=404,
            detail="会话不存在",
        )

    messages = get_messages(session_id=session_id)

    return {
        "session_id": session_id,
        "messages": messages,
    }


@app.delete("/sessions/{session_id}")
def remove_session(session_id: str):
    """
    删除指定会话。
    """
    if session_id not in list_sessions():
        raise HTTPException(
            status_code=404,
            detail="会话不存在",
        )

    delete_session(session_id)

    return {
        "session_id": session_id,
        "status": "success",
        "message": "会话删除成功",
    }


# ============================
# 多会话聊天接口
# ============================

@app.post("/sessions/{session_id}/chat")
def chat_in_session(
    session_id: str,
    request: ChatRequest,
):
    """
    在指定会话中与 AI 助手聊天。
    """
    if session_id not in list_sessions():
        raise HTTPException(
            status_code=404,
            detail="会话不存在，请先创建会话",
        )

    return execute_chat(
        question=request.question,
        session_id=session_id,
        thread_id=session_id,
    )


# ============================
# 旧版聊天接口：兼容保留
# ============================

@app.post("/chat")
def chat(request: ChatRequest):
    """
    兼容原来的单会话聊天接口。
    """
    return execute_chat(
        question=request.question,
        session_id="default",
        thread_id="user_001",
    )
