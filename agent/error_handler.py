from agent.logger import log
from agent.router import MAX_RETRY


def error_handler_node(state):
    error = state.get("error")
    error_stage = state.get("error_stage")
    error_type = state.get("error_type")
    retry_count = state.get("retry_count", 0) or 0

    action = state.get("action") or {}
    web_search_count = state.get("web_search_count", 0) or 0

    # 只有真正的联网搜索执行失败才算搜索失败
    is_web_search_execution_failure = (
        error_stage == "executor"
        and error_type is None
        and isinstance(action, dict)
        and action.get("action") == "mcp"
        and action.get("tool") == "search_web"
    )

    # 第二次联网搜索执行失败后，结束联网搜索流程
    is_second_web_search_failure = (
        is_web_search_execution_failure
        and web_search_count >= 2
    )

    log(
        "ERROR HANDLER",
        {
            "error": error,
            "error_type": error_type,
            "error_stage": error_stage,
            "retry_count": retry_count,
            "web_search_count": web_search_count,
            "is_web_search_execution_failure": (
                is_web_search_execution_failure
            ),
            "is_second_web_search_failure": (
                is_second_web_search_failure
            ),
        },
    )

    return {
        "has_error": False,
        "error": None,
        "error_type": None,
        "error_stage": error_stage,
        "observation": None,
        "answer": None,
        "thought": f"""
上一个执行阶段发生异常。
异常阶段：{error_stage}
错误类型：{error_type}
错误原因：{error}
当前重试次数：{retry_count}
最多允许重试 {MAX_RETRY} 次。

如果联网搜索已经失败两次，不得再次调用 search_web。
请按照工作流的错误恢复规则结束任务。
""",
        "retry_count": retry_count,
    }
