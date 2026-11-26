from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agent.state import AgentState
from agent.nodes import (
    memory_extractor_node,
    planner_node,
    memory_save_node,
    brain_node,
    executor_node,
    plan_progress_node,
    plan_step_judge_node,
    final_summary_node,
)
from agent.error_handler import error_handler_node
from agent.router import should_continue, memory_router, can_retry


# =====================
# 创建 Graph
# =====================
workflow = StateGraph(AgentState)


# =====================
# 添加节点
# =====================
workflow.add_node("memory_extractor", memory_extractor_node)
workflow.add_node("memory_save", memory_save_node)
workflow.add_node("planner", planner_node)
workflow.add_node("brain", brain_node)
workflow.add_node("executor", executor_node)
workflow.add_node("error_handler", error_handler_node)
workflow.add_node("plan_progress", plan_progress_node)
workflow.add_node("plan_step_judge", plan_step_judge_node)
workflow.add_node("final_summary", final_summary_node)

workflow.add_edge(START, "memory_extractor")


# =====================
# Memory Extractor 路由
# =====================
def memory_extractor_router(state):
    if state.get("has_error", False):
        return "error"
    return memory_router(state)


workflow.add_conditional_edges(
    "memory_extractor",
    memory_extractor_router,
    {
        "error": "error_handler",
        "save": "memory_save",
        "brain": "planner",
    },
)


def memory_save_router(state):
    if state.get("has_error", False):
        return "error"
    return "planner"


workflow.add_conditional_edges(
    "memory_save",
    memory_save_router,
    {
        "error": "error_handler",
        "planner": "planner",
    },
)


# =====================
# Planner 路由
# =====================
def planner_router(state):
    if state.get("has_error", False):
        return "error"
    if state.get("plan_failed", False):
        return "failed"
    if not state.get("plan") or not state.get("current_task"):
        return "failed"
    return "brain"


workflow.add_conditional_edges(
    "planner",
    planner_router,
    {
        "error": "error_handler",
        "brain": "brain",
        "failed": END,
    },
)


# =====================
# Brain 路由
# =====================
def brain_router(state):
    if state.get("has_error", False):
        return "error"
    return should_continue(state)


workflow.add_conditional_edges(
    "brain",
    brain_router,
    {
        "error": "error_handler",
        "continue": "executor",
        "summary": "final_summary",
        "end": END,
    },
)


# =====================
# Executor 路由
# =====================
def executor_router(state):
    if state.get("has_error", False):
        return "error"

    action = state.get("action") or {}

    # 联网搜索成功后直接进入正常流程
    if (
        isinstance(action, dict)
        and action.get("action") == "mcp"
        and action.get("tool") == "search_web"
    ):
        # Planner 中的搜索仍然进入步骤验收
        if state.get("plan") and state.get("current_task"):
            return "judge"

        return "summary"

    # 普通工具保持原有 Planner 路由
    if state.get("plan") and state.get("current_task"):
        return "judge"

    return "brain"



workflow.add_conditional_edges(
    "executor",
    executor_router,
    {
        "error": "error_handler",
        "judge": "plan_step_judge",
        "summary": "final_summary",
        "brain": "brain",
    },
)




# =====================
# 计划步骤验收路由
# =====================
def plan_step_judge_router(state):
    if state.get("has_error", False):
        return "error"
    if state.get("plan_failed", False):
        return "failed"
    if state.get("plan_step_completed", False):
        return "progress"
    return "brain"


workflow.add_conditional_edges(
    "plan_step_judge",
    plan_step_judge_router,
    {
        "error": "error_handler",
        "progress": "plan_progress",
        "brain": "brain",
        "failed": END,
    },
)


# =====================
# 计划推进路由
# =====================
def plan_progress_router(state):
    if state.get("has_error", False):
        return "error"
    if state.get("plan_completed", False):
        return "summary"
    return "brain"


workflow.add_conditional_edges(
    "plan_progress",
    plan_progress_router,
    {
        "error": "error_handler",
        "summary": "final_summary",
        "brain": "brain",
    },
)


# =====================
# 最终答案路由
# =====================
def final_summary_router(state):
    if state.get("has_error", False) and state.get("error_stage") in {
        "final_summary",
        "final_summary_validation",
    }:
        return "error"
    return "end"


workflow.add_conditional_edges(
    "final_summary",
    final_summary_router,
    {
        "error": "error_handler",
        "end": END,
    },
)


# =====================
# 错误恢复路由
# =====================
def error_recovery_router(state):
    error_stage = state.get("error_stage")

    action = state.get("action") or {}
    web_search_count = state.get("web_search_count", 0) or 0

    # 第二次联网搜索失败：直接进入最终安全回答
    is_second_web_search_failure = (
        error_stage == "executor"
        and isinstance(action, dict)
        and action.get("action") == "mcp"
        and action.get("tool") == "search_web"
        and web_search_count >= 2
    )

    if is_second_web_search_failure:
        return "final_summary"

    # 保留原有全局重试机制
    if not can_retry(state):
        # Brain / Executor 重试耗尽后仍尝试生成兜底回答，
        # 避免直接结束导致前端只收到泛化的空答案错误。
        if error_stage in {"brain", "executor"}:
            return "final_summary"

        return "end"

    recovery_routes = {
        "memory_extractor": "memory_extractor",
        "memory_save": "memory_save",
        "planner": "planner",
        "brain": "brain",
        "executor": "brain",
        "plan_step_judge": "plan_step_judge",
        "final_summary": "final_summary",
        "final_summary_validation": "final_summary",
    }

    return recovery_routes.get(error_stage, "end")


workflow.add_conditional_edges(
    "error_handler",
    error_recovery_router,
    {
        "memory_extractor": "memory_extractor",
        "memory_save": "memory_save",
        "planner": "planner",
        "brain": "brain",
        "plan_step_judge": "plan_step_judge",
        "final_summary": "final_summary",
        "end": END,
    },
)

# =====================
# 编译 Graph，启用 Checkpoint
# =====================
memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)
