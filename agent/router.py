MAX_STEP = 15
MAX_RETRY = 1


def can_retry(state):
    retry_count = state.get("retry_count", 0) or 0
    return retry_count <= MAX_RETRY


def should_continue(state):
    """
    根据 Brain 决策选择工具执行、最终答案处理或结束。

    Planner 保护规则：
    1. 计划失败：直接结束。
    2. 计划完成：允许进入最终汇总。
    3. 计划正在执行：不允许提前进入最终汇总。
    4. 普通对话和 ReAct 保持原有行为。
    """

    # Planner 已明确失败，禁止进入最终汇总
    if state.get("plan_failed", False):
        return "end"

    # Planner 所有步骤已经完成，允许正常汇总
    if state.get("plan_completed", False):
        return "summary"

    # 判断当前是否正在执行 Planner 步骤
    is_active_plan = bool(
        state.get("plan")
        and state.get("current_task")
    )

    # 处理全局步数上限
    step = state.get("step", 0)

    if step > MAX_STEP:
        if is_active_plan:
            # Planner 未完成时不能因为步数耗尽而伪装成功
            return "end"

        # 普通任务保持原有行为
        return "summary"

    # 处理执行错误
    if state.get("has_error", False):
        if not can_retry(state):
            return "end"

        return "continue"

    action = state.get("action") or {}
    action_type = action.get("action")

    # Planner 正在执行时，不允许 Brain 提前结束
    if is_active_plan:
        if action_type == "final":
            return "end"

        if action_type in [
            "mcp",
            "rag",
            "tool",
            "memory",
            "chat",
        ]:
            return "continue"

        # Planner 中出现无法识别的动作，不允许直接汇总
        return "end"

    # 以下保持普通对话和 ReAct 原有逻辑

    if action_type == "final":
        return "summary"

    if action_type in [
        "mcp",
        "rag",
        "tool",
        "memory",
        "chat",
    ]:
        return "continue"

    # 普通任务的兜底逻辑保持不变
    return "summary"


def memory_router(state):
    if state.get("new_memory"):
        return "save"

    return "brain"