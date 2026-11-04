
from agent.logger import log


def error_handler_node(state):
    error = state.get("error")
    error_stage = state.get("error_stage")
    retry_count = state.get("retry_count", 0) or 0

    log(
        "ERROR HANDLER",
        {
            "error": error,
            "error_stage": error_stage,
            "retry_count": retry_count
        }
    )

    return {
        # 清除本轮错误标志
        "has_error": False,
        "error": None,

        # 保留错误阶段，供 Graph 后续恢复路由使用
        "error_stage": error_stage,

        # 清空失败结果，避免旧结果干扰下一轮
        "observation": None,
        "answer": None,

        # 保留错误上下文，供恢复节点参考
        "thought": f"""
上一个执行阶段发生异常。

异常阶段：{error_stage}
错误原因：{error}
当前重试次数：{retry_count}
最多允许重试1次。

请结合错误阶段和错误原因进行恢复。
如果重试次数已经耗尽，必须结束任务。
""",

        # 不在这里增加或重置重试次数
        "retry_count": retry_count
    }
