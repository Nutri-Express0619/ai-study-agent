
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
    error_type: Optional[str]
    retry_count: Optional[int]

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

    # 联网搜索次数（独立于全局错误重试次数）
    web_search_count: Optional[int]

    # 联网搜索原始证据
    web_evidence: Optional[List[dict]]

    # 本轮新增的联网搜索证据
    new_web_evidence: Optional[List[dict]]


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

    # 执行过程中成功获取的证据（不代表步骤已通过验收）
    evidence_results: Optional[List[dict]]

    # Planner 步骤验收反馈
    plan_step_feedback: Optional[str]

    # Graph 执行步数
    step: int
