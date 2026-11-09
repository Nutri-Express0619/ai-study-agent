
from unittest.mock import patch

from langgraph.graph import StateGraph, START, END

from agent.state import AgentState
from agent.nodes import memory_save_node
from agent.error_handler import error_handler_node
from agent.router import can_retry


# =====================
# 测试路由
# =====================

def memory_save_router(state):
    if state.get("has_error", False):
        return "error"

    return "end"


def error_recovery_router(state):
    if not can_retry(state):
        return "end"

    if state.get("error_stage") == "memory_save":
        return "memory_save"

    return "end"


# =====================
# 创建独立测试 Graph
# =====================

def build_test_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("memory_save", memory_save_node)
    workflow.add_node("error_handler", error_handler_node)

    workflow.add_edge(START, "memory_save")

    workflow.add_conditional_edges(
        "memory_save",
        memory_save_router,
        {
            "error": "error_handler",
            "end": END,
        },
    )

    workflow.add_conditional_edges(
        "error_handler",
        error_recovery_router,
        {
            "memory_save": "memory_save",
            "end": END,
        },
    )

    return workflow.compile()


# =====================
# 模拟记忆存储失败
# =====================

def fake_add_memory(user_id, key, value):
    print("模拟 add_memory：记忆存储失败")
    raise RuntimeError("模拟记忆文件写入失败")


# =====================
# 主测试
# =====================

def test_memory_save_recovery():
    graph = build_test_graph()

    initial_state = {
        "question": "请记住我喜欢 Python",
        "remember": True,
        "new_memory": {
            "action": "add",
            "key": "兴趣",
            "value": "Python",
        },
        "retry_count": 0,
        "has_error": False,
        "error": None,
        "error_stage": None,
    }

    with patch(
        "agent.nodes.add_memory",
        side_effect=fake_add_memory
    ) as mock_add_memory:

        result = graph.invoke(initial_state)

    print("\n========== Memory Save 异常恢复测试 ==========")
    print("记忆存储调用次数：", mock_add_memory.call_count)
    print("最终 retry_count：", result.get("retry_count"))
    print("最终 has_error：", result.get("has_error"))
    print("最终 error_stage：", result.get("error_stage"))

    assert mock_add_memory.call_count == 2, (
        "记忆存储应该执行两次：首次执行和一次重试"
    )

    assert result.get("retry_count") == 2, (
        "全局 retry_count 应该最终为 2"
    )

    assert result.get("error_stage") == "memory_save", (
        "错误阶段应该保留为 memory_save"
    )

    assert result.get("has_error") is False, (
        "Error Handler 应该清理 has_error"
    )

    print("\n✅ Memory Save 异常恢复测试通过")
    print("记忆存储连续失败两次后，Graph 正确停止。")


if __name__ == "__main__":
    test_memory_save_recovery()
