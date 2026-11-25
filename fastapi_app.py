
import json
import logging
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.graph import graph

from memory import (
    create_session,
    delete_session,
    get_messages,
    add_message,
)

from database import (
    session_exists,
    list_session_records,
    get_session_record,
    update_session_title,
    update_session_pinned,
)


logger = logging.getLogger(__name__)


app = FastAPI(
    title="AI Study Agent API",
    description="通过 FastAPI 调用 LangGraph AI 学习助手",
    version="1.0.0",
)


# ============================
# 请求模型
# ============================

class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1000,
        description="用户提出的问题，长度为 1 到 1000 个字符",
    )


class SessionUpdateRequest(BaseModel):
    title: str | None = Field(
        default=None,
        max_length=100,
        description="会话标题",
    )

    pinned: bool | None = Field(
        default=None,
        description="是否置顶",
    )


# ============================
# Agent 初始状态
# ============================

def build_initial_state(question: str, session_id: str):
    """构造全新的 LangGraph 执行状态，避免同一会话的旧任务状态残留。"""

    chat_history = get_messages(
        session_id=session_id,
    )

    return {
        # 用户输入
        "question": question,

        # Brain 决策
        "thought": None,
        "action": None,

        # 执行结果
        "observation": None,
        "answer": None,
        "source": None,

        # 错误状态
        "has_error": False,
        "error": None,
        "error_stage": None,

        # 工具调用历史
        "tool_history": [],

        # 对话历史：保留当前会话历史
        "chat_history": chat_history,

        # 长期记忆
        "memory": None,
        "long_memory": None,
        "remember": False,
        "new_memory": None,
        "memory_source": None,
        "memory_saved": False,
        "memory_used": False,

        # 全局错误重试
        "retry_count": 0,

        # 联网搜索状态
        "web_search_count": 0,
        "web_evidence": [],
        # Planner 计划
        "plan": [],
        "current_plan_step": None,
        "current_task": None,

        # 计划步骤验收
        "plan_step_completed": False,
        "plan_step_retry_count": 0,
        "plan_completed": False,
        "plan_failed": False,
        "plan_results": [],

        # 执行证据
        "evidence_results": [],

        # 验收反馈
        "plan_step_feedback": None,

        # Graph 执行步数
        "step": 0,
    }

# ============================
# SSE 事件格式
# ============================

def format_sse(data: dict) -> str:
    """将字典转换成标准 SSE 数据格式。"""

    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# ============================
# Agent 普通聊天执行
# ============================

def execute_chat(
    question: str,
    session_id: str,
    thread_id: str,
):
    """
    执行指定会话的普通聊天任务。

    session_id：用于隔离聊天历史。
    thread_id：用于隔离 LangGraph Checkpoint。
    """

    question = question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="question 不能为空",
        )

    # 1. 保存用户输入
    add_message(
        "user",
        question,
        session_id=session_id,
    )

    # 2. 构造 Agent 初始状态
    initial_state = build_initial_state(
        question,
        session_id,
    )

    # 3. 调用 LangGraph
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

    # 4. 检查 Agent 执行结果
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

    # 5. 保存 AI 回答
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


# ============================
# Agent 流式聊天执行
# ============================

def execute_chat_stream(
    question: str,
    session_id: str,
    thread_id: str,
):
    """
    执行流式聊天任务。

    通过 LangGraph Custom Stream 获取模型生成的 token，
    再通过 SSE 实时推送给前端。
    """

    question = question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="question 不能为空",
        )

    # 1. 保存用户输入
    add_message(
        "user",
        question,
        session_id=session_id,
    )

    # 2. 构造 Agent 初始状态
    initial_state = build_initial_state(
        question,
        session_id,
    )

    def event_generator():
        final_state = None

        try:
            # 3. 启动 LangGraph 流式执行
            graph_stream = graph.stream(
                initial_state,
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "stream_tokens": True,
                    }
                },
                stream_mode=["custom", "values"],
            )

            # 4. 监听不同类型的流式事件
            for mode, chunk in graph_stream:

                # Custom Stream：模型生成的 token、reset 等事件
                if mode == "custom":

                    if isinstance(chunk, dict):
                        yield format_sse(chunk)

                # Values Stream：获取 LangGraph 最新状态
                elif mode == "values":

                    final_state = chunk

            # 5. 检查最终执行状态
            if final_state is None:
                yield format_sse({
                    "type": "error",
                    "message": "未获取到 Agent 执行结果。",
                })
                return

            if final_state.get("has_error", False):
                yield format_sse({
                    "type": "error",
                    "code": "AGENT_EXECUTION_FAILED",
                    "message": final_state.get("error")
                    or "AI 助手执行失败。",
                })
                return

            # 6. 获取最终回答
            answer = final_state.get("answer")

            if not answer:
                yield format_sse({
                    "type": "error",
                    "code": "EMPTY_ANSWER",
                    "message": "AI 助手未能生成有效回答。",
                })
                return

            # 7. 保存完整 AI 回答
            add_message(
                "assistant",
                answer,
                session_id=session_id,
            )

            # 8. 通知前端生成完成
            yield format_sse({
                "type": "done",
                "answer": answer,
                "source": final_state.get("source"),
                "session_id": session_id,
                "status": "success",
            })

        except GeneratorExit:
            # 客户端断开连接时，停止流式生成
            logger.info(
                "客户端断开流式连接，session_id=%s",
                session_id,
            )
            raise

        except Exception:
            logger.exception(
                "流式聊天执行失败，session_id=%s",
                session_id,
            )

            yield format_sse({
                "type": "error",
                "message": "AI 助手执行失败，请检查服务端日志。",
            })

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ============================
# 基础接口
# ============================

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
    """创建一个新的聊天会话。"""

    session_id = str(uuid4())

    create_session(session_id)

    session = get_session_record(session_id)

    return {
        "session_id": session_id,
        "title": session["title"],
        "pinned": bool(session["pinned"]),
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
        "status": "success",
        "message": "会话创建成功",
    }


@app.get("/sessions")
def get_session_list():
    """获取所有会话及其完整元数据。"""

    sessions = list_session_records()

    for session in sessions:
        session["pinned"] = bool(session["pinned"])

    return {
        "sessions": sessions,
        "total": len(sessions),
    }


@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str):
    """获取指定会话的聊天历史。"""

    if not session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail="会话不存在",
        )

    messages = get_messages(
        session_id=session_id,
    )

    return {
        "session_id": session_id,
        "messages": messages,
    }


@app.patch("/sessions/{session_id}")
def update_session(
    session_id: str,
    request: SessionUpdateRequest,
):
    """更新会话信息。"""

    if not session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail="会话不存在",
        )

    updates = request.model_dump(exclude_unset=True)

    if not updates:
        raise HTTPException(
            status_code=422,
            detail="至少需要提供一个要修改的字段",
        )

    # 修改标题
    if "title" in updates:
        title = updates["title"]

        if title is None or not title.strip():
            raise HTTPException(
                status_code=422,
                detail="会话标题不能为空",
            )

        update_session_title(
            session_id,
            title.strip(),
        )

    # 修改置顶状态
    if "pinned" in updates:
        pinned = updates["pinned"]

        if pinned is None:
            raise HTTPException(
                status_code=422,
                detail="pinned 不能为空",
            )

        update_session_pinned(
            session_id,
            pinned,
        )

    session = get_session_record(session_id)
    session["pinned"] = bool(session["pinned"])

    return {
        "session_id": session_id,
        "session": session,
        "status": "success",
        "message": "会话更新成功",
    }


@app.delete("/sessions/{session_id}")
def remove_session(session_id: str):
    """删除指定会话及其聊天记录。"""

    if not session_exists(session_id):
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
    """在指定会话中与 AI 助手进行普通聊天。"""

    if not session_exists(session_id):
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
# 多会话流式聊天接口
# ============================

@app.post("/sessions/{session_id}/chat/stream")
def chat_stream_in_session(
    session_id: str,
    request: ChatRequest,
):
    """在指定会话中与 AI 助手进行 SSE 流式聊天。"""

    if not session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail="会话不存在，请先创建会话",
        )

    return execute_chat_stream(
        question=request.question,
        session_id=session_id,
        thread_id=session_id,
    )


# ============================
# 旧版聊天接口：兼容保留
# ============================

@app.post("/chat")
def chat(request: ChatRequest):
    """兼容原来的单会话聊天接口。"""

    return execute_chat(
        question=request.question,
        session_id="default",
        thread_id="user_001",
    )
