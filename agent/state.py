
from typing import TypedDict, Optional, List


class AgentState(TypedDict):
    # 用户输入
    question: str

    # Brain 决策
    thought: Optional[str]
    action: Optional[dict]

    # 执行结果
    observation: Optional[dict]
    answer: Optional[str]
    source: Optional[str]

    # 错误状态
    has_error: Optional[bool]
    error: Optional[str]
    error_stage: Optional[str]

    # 工具调用历史
    tool_history: Optional[List[dict]]

    # 对话历史
    chat_history: Optional[List[dict]]

    # 长期记忆
    long_memory: Optional[dict]
    remember: Optional[bool]
    new_memory: Optional[dict]
    memory_source: Optional[str]
    memory_saved: Optional[bool]
    memory_used: Optional[bool]

    # 全局错误重试次数
    retry_count: Optional[int]

    # Planner 计划
    plan: Optional[List[dict]]
    current_plan_step: Optional[int]
    current_task: Optional[str]

    # 计划步骤验收
    plan_step_completed: Optional[bool]
    plan_step_retry_count: Optional[int]
    plan_completed: Optional[bool]
    plan_failed: Optional[bool]
    plan_results: Optional[List[dict]]

    # Graph 执行步数
    step: int
