from unittest.mock import patch

from langgraph.graph import StateGraph, START, END

from agent.state import AgentState
from agent.nodes import brain_node, executor_node
from agent.error_handler import error_handler_node
from agent.router import can_retry


# =========================
# 测试路由
# =========================

def brain_router(state):
    if state.get("has_error", False):
        return "error"

    action = state.get("action") or {}

    if action.get("action") == "mcp":
        return "executor"

    return "end"


def executor_router(state):
    if state.get("has_error", False):
        return "error"

    return "brain"


def error_recovery_router(state):
    if not can_retry(state):
        return "end"

    error_stage = state.get("error_stage")

    if error_stage == "brain":
        return "brain"

    if error_stage == "executor":
        return "brain"

    return "end"


# =========================
# 构建独立测试 Graph
# =========================

def build_test_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("brain", brain_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("error_handler", error_handler_node)

    workflow.add_edge(START, "brain")

    workflow.add_conditional_edges(
        "brain",
        brain_router,
        {
            "error": "error_handler",
            "executor": "executor",
            "end": END,
        },
    )

    workflow.add_conditional_edges(
        "executor",
        executor_router,
        {
            "error": "error_handler",
            "brain": "brain",
        },
    )

    workflow.add_conditional_edges(
        "error_handler",
        error_recovery_router,
        {
            "brain": "brain",
            "end": END,
        },
    )

    return workflow.compile()


# =========================
# 模拟外部依赖
# =========================

def fake_think(state):
    return {
        "action": "mcp",
        "tool": "simulated_failure",
        "args": {},
        "reason": "测试全局错误恢复",
    }


def fake_execute(state):
    return {
        "has_error": True,
        "error": "模拟工具执行失败",
        "observation": None,
        "answer": None,
        "source": None,
        "tool_history": state.get("tool_history", []),
    }


# =========================
# pytest 测试
# =========================

def test_global_error_recovery():
    test_graph = build_test_graph()

    initial_state = {
        "question": "测试全局错误恢复",
        "thought": None,
        "action": None,
        "observation": None,
        "answer": None,
        "step": 0,
        "source": None,
        "chat_history": [],
        "long_memory": {},
        "memory_used": False,
        "new_memory": None,
        "memory_saved": False,
        "retry_count": 0,
        "has_error": False,
        "error": None,
        "error_stage": None,
        "tool_history": [],
    }

    config = {
        "configurable": {
            "thread_id": "test_error_recovery_isolated",
        }
    }

    with (
        patch(
            "agent.nodes.get_user_memory",
            return_value=[],
        ),
        patch(
            "agent.nodes.think",
            side_effect=fake_think,
        ) as mock_think,
        patch(
            "agent.nodes.execute",
            side_effect=fake_execute,
        ) as mock_execute,
    ):
        result = test_graph.invoke(
            initial_state,
            config=config,
        )

    assert mock_think.call_count == 2, (
        "Brain 调用次数不符合预期"
    )

    assert mock_execute.call_count == 2, (
        "Executor 没有执行两次"
    )

    assert result.get("retry_count") == 2, (
        "全局重试次数不是 2"
    )

    assert result.get("has_error") is False, (
        "最终错误状态没有被清理"
    )
