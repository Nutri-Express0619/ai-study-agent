import json
import re
from urllib.parse import urlsplit
from agent.brain import think, judge_plan_step
from agent.executor import execute
from agent.memory_extractor import extract_memory
from agent.planner import plan_task
from agent.logger import log
from llm import call_llm, LLMRequestError

from long_memory import (
    add_memory,
    update_memory,
    delete_memory,
    get_user_memory
)

from langgraph.config import get_stream_writer
from llm import call_llm, stream_llm, LLMRequestError


# =====================
# 来源 URL 后处理
# =====================

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"'）)】\]，。；！？]+"
)

MARKDOWN_URL_PATTERN = re.compile(
    r"\[([^\]]+)\]\((https?://[^)\s]+)\)"
)

EVIDENCE_URL_KEYS = {
    "url",
    "link",
    "href",
    "uri",
    "source",
    "source_url",
}


def _normalize_evidence_url(url):
    """统一 URL 形式，便于比较。"""

    return url.strip().rstrip(
        ".,;:!?)]}，。；：！？、"
    ).lower()


def _collect_evidence_urls(value, urls):
    """递归收集证据中明确给出的 URL。"""

    if isinstance(value, dict):
        for key, item in value.items():
            if (
                isinstance(item, str)
                and item.strip().lower().startswith(
                    ("http://", "https://")
                )
                and str(key).lower() in EVIDENCE_URL_KEYS
            ):
                urls.add(_normalize_evidence_url(item))
            elif isinstance(item, (dict, list)):
                _collect_evidence_urls(item, urls)

    elif isinstance(value, list):
        for item in value:
            _collect_evidence_urls(item, urls)


def _sanitize_url_segment(segment, allowed_urls):
    """清理一段普通文本中的非证据 URL，保留可读文字。"""

    def replace_markdown(match):
        label, url = match.group(1), match.group(2)

        if _normalize_evidence_url(url) in allowed_urls:
            return match.group(0)

        return label

    segment = MARKDOWN_URL_PATTERN.sub(
        replace_markdown,
        segment,
    )

    def replace_url(match):
        url = match.group(0)

        if _normalize_evidence_url(url) in allowed_urls:
            return url

        return ""

    segment = URL_PATTERN.sub(replace_url, segment)

    # 清理 URL 被移除后留下的空括号或空来源标记
    segment = re.sub(r"[（(]\s*[)）]", "", segment)
    segment = re.sub(
        r"[（(]\s*来源\s*[:：]\s*[)）]",
        "",
        segment,
    )
    segment = re.sub(r"\[(来源\s*[:：][^\]]*)\]", r"\1", segment)
    segment = re.sub(r"[ \t]+\n", "\n", segment)
    segment = re.sub(r"\n{3,}", "\n\n", segment)

    return segment


def sanitize_answer_urls(answer, state):
    """
    只允许最终回答引用证据中真实存在的 URL。

    - 证据里有的 URL 原样保留
    - 证据里没有的 URL 删除，但保留链接文字和事实内容
    - 代码块内容不做处理，避免误删示例代码
    """

    if not isinstance(answer, str) or not answer:
        return answer

    allowed_urls = set()
    _collect_evidence_urls(state, allowed_urls)

    # 按代码块分段，代码块内部保持原样
    parts = re.split(r"(```[\s\S]*?```)", answer)

    sanitized_parts = []

    for index, part in enumerate(parts):
        if index % 2 == 1:
            sanitized_parts.append(part)
        else:
            sanitized_parts.append(
                _sanitize_url_segment(part, allowed_urls)
            )

    return "".join(sanitized_parts).strip()


# =====================
# 流式阶段提示
# =====================

def emit_stage(config, stage, message):
    """
    在流式模式下推送当前执行阶段。

    非流式调用或运行环境不支持 Custom Stream 时静默跳过，
    不影响正常执行。
    """

    configurable = (config or {}).get("configurable") or {}

    if not configurable.get("stream_tokens"):
        return

    try:
        get_stream_writer()({
            "type": "stage",
            "stage": stage,
            "message": message,
        })

    except Exception:
        pass


# =====================
# LLM 请求异常统一状态
# =====================

def llm_error_result(state, stage, exc):
    """
    将 LLM 请求异常转换为 Graph 可识别的错误状态。
    全局 retry_count 在这里统一增加一次。
    同时保留联网搜索和证据评估状态。
    """
    retry_count = (state.get("retry_count", 0) or 0) + 1

    error = str(exc)

    log(
        "LLM REQUEST ERROR",
        {
            "stage": stage,
            "error": error,
            "retry_count": retry_count,
            "web_search_count": state.get("web_search_count", 0),
        }
    )

    return {
        "has_error": True,
        "error": error,
        "error_stage": stage,
        "retry_count": retry_count,

        # 保留联网搜索状态
        "web_search_count": state.get("web_search_count", 0),
        "web_evidence": state.get("web_evidence", []),


    }

def node_error_result(state, stage, exc):
    """
    将普通节点异常转换为 Graph 可识别的错误状态。
    全局 retry_count 统一增加一次。
    """
    retry_count = (state.get("retry_count", 0) or 0) + 1
    error = str(exc)

    log(
        "NODE ERROR",
        {
            "stage": stage,
            "error": error,
            "retry_count": retry_count
        }
    )

    return {
        "has_error": True,
        "error": error,
        "error_type": "llm_request",
        "error_stage": stage,
        "retry_count": retry_count
    }

# =====================
# 判断用户是否明确提出记忆操作
# =====================

def is_explicit_memory_request(question):
    """
    识别用户明确提出的长期记忆新增、修改和删除意图。
    这里只负责判断是否进入 Memory Extractor，
    不负责判断具体的记忆操作内容。
    """
    text = question.strip()

    if not text:
        return False

    add_patterns = (
        "记住",
        "帮我记住",
        "记一下",
        "记下来",
        "把这个记下来",
        "保存到记忆",
        "存入记忆",
        "记到长期记忆",
    )

    update_patterns = (
        "把我的",
        "把我学习的",
        "将我学习的",
        "修改我的记忆",
        "更新我的记忆",
        "更改我的记忆",
        "更新为",
        "修改为",
        "改为",
        "改成",
        "替换为",
        "以前喜欢",
        "现在改成",
        "把之前的",
    )

    delete_patterns = (
        "忘记我的",
        "删除我的记忆",
        "删掉我的记忆",
        "删除关于我的",
        "忘掉关于我的",
        "删除我学习的",
        "删掉我学习的",
        "忘记我学习的",
        "删除我的学习目标",
        "删除学习目标",
    )

    patterns = (
        add_patterns
        + update_patterns
        + delete_patterns
    )

    return any(pattern in text for pattern in patterns)


# =====================
# Memory Extractor 节点
# =====================

def memory_extractor_node(state):
    question = state.get("question", "")

    if not is_explicit_memory_request(question):
        log(
            "MEMORY SKIPPED",
            {
                "reason": "用户没有明确提出记忆操作",
                "question": question
            }
        )

        return {
            "new_memory": None,
            "memory_source": None,
            "remember": False,
            "answer": None,
            "source": None,
            "memory_saved": False,
        }

    try:
        result = extract_memory(state)

    except LLMRequestError as exc:
        return llm_error_result(
            state,
            "memory_extractor",
            exc
        )

    remember = result.get("remember", False)
    new_memory = result.get("new_memory")

    if (
        not remember
        or not isinstance(new_memory, (dict, list))
        or not new_memory
    ):
        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False,
            "answer": None,
            "source": None,
            "memory_saved": False,
        }

    operations = (
        new_memory
        if isinstance(new_memory, list)
        else [new_memory]
    )

    if any(
        not isinstance(item, dict)
        or item.get("action") not in {"add", "update", "delete"}
        for item in operations
    ):
        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False,
            "answer": None,
            "source": None,
            "memory_saved": False,
        }

    return {
        "new_memory": new_memory,
        "memory_source": question,
        "remember": True,
        "answer": None,
        "source": None,
        "memory_saved": False,
        "has_error": False,
        "error": None,
        "error_stage": None
    }


# =====================
# Planner 节点
# =====================

def planner_node(state, config=None):
    question = state.get("question", "")

    emit_stage(config, "planning", "正在规划任务...")

    log("PLANNER INPUT", question)

    try:
        result = plan_task(question)

    except LLMRequestError as exc:
        return llm_error_result(
            state,
            "planner",
            exc
        )

    plan = result.get("plan", [])

    if not plan:
        error_message = result.get(
            "error",
            "未生成有效计划"
        )

        log("PLANNER FAILED", error_message)

        return {
            "plan": [],
            "plan_results": [],
            "evidence_results": [],
            "current_plan_step": 0,
            "current_task": None,
            "plan_step_completed": False,
            "plan_step_retry_count": 0,
            "plan_completed": False,
            "plan_failed": True,
            "answer": f"计划生成失败：{error_message}"
        }

    first_task = next(
        (
            item.get("task")
            for item in plan
            if (
                isinstance(item, dict)
                and item.get("step") == 1
            )
        ),
        None
    )

    if not first_task:
        log("PLANNER FAILED", "计划中没有有效的第一步任务")

        return {
            "plan": [],
            "plan_results": [],
            "evidence_results": [],
            "current_plan_step": 0,
            "current_task": None,
            "plan_step_completed": False,
            "plan_step_retry_count": 0,
            "plan_completed": False,
            "plan_failed": True,
            "answer": "计划生成失败：没有有效的第一步任务。"
        }

    log("PLANNER GOAL", result.get("goal"))
    log("PLANNER PLAN", plan)
    log("PLANNER CURRENT TASK", first_task)

    return {
        "plan": plan,
        "plan_results": [],
        "evidence_results": [],
        "current_plan_step": 1,
        "current_task": first_task,
        "plan_step_completed": False,
        "plan_step_retry_count": 0,
        "plan_completed": False,
        "plan_failed": False,
        "observation": None,
        "action": {},
        "has_error": False,
        "error": None,
        "error_stage": None,
        "retry_count": state.get("retry_count", 0)
    }


# =====================
# Brain 节点
# =====================

def brain_node(state, config=None):
    user_id = "user_001"

    emit_stage(config, "thinking", "正在分析问题...")

    try:
        long_memory = get_user_memory(user_id)
        state["memory"] = long_memory

        action = think(state)

    except LLMRequestError as exc:
        return llm_error_result(
            state,
            "brain",
            exc
        )

    decision_failed = bool(
        action.pop("_decision_failed", False)
    )

    log(
        "Brain决策",
        {
            "current_plan_step": state.get("current_plan_step"),
            "current_task": state.get("current_task"),
            "action": action.get("action"),
            "reason": action.get("reason")
        }
    )

    return {
        "action": action,
        "thought": action.get("reason"),
        "long_memory": long_memory,
        "step": state.get("step", 0) + 1,

        "has_error": decision_failed,
        "error": (
            "Brain 连续两次未能生成合法的 Agent 决策 JSON"
            if decision_failed
            else None
        ),
        "error_stage": (
            "brain"
            if decision_failed
            else None
        ),

        "retry_count": (
            (state.get("retry_count", 0) or 0) + 1
            if decision_failed
            else state.get("retry_count", 0)
        )
    }

# =====================
# Executor 节点
# =====================



def executor_node(state, config=None):
    emit_stage(config, "executing", "正在执行任务...")

    try:
        result = execute(state)

    except LLMRequestError as exc:
        return llm_error_result(
            state,
            "executor",
            exc
        )

    current_retry = state.get("retry_count", 0)
    has_error = result.get("has_error", False)

    if has_error:
        new_retry = current_retry + 1
    else:
        new_retry = current_retry

    observation = result.get("observation")
    answer = result.get("answer")
    source = result.get("source")

    # 保留此前成功获取的证据
    evidence_results = list(
        state.get("evidence_results") or []
    )

    # 只有执行成功且确实获得结果时才保存
    if not has_error and observation:
        evidence_results.append({
            "step": state.get("current_plan_step"),
            "task": (
                state.get("current_task")
                or state.get("question")
            ),
            "source": source,
            "observation": observation,
            "answer": answer,
            "accepted": False
        })

        log(
            "EVIDENCE SAVED",
            {
                "step": state.get("current_plan_step"),
                "source": source,
                "evidence_count": len(evidence_results)
            }
        )

    # 联网搜索次数独立于全局错误重试次数
    web_search_count = result.get(
        "web_search_count",
        state.get("web_search_count", 0)
    )

    # 累计保存联网搜索原始证据
    web_evidence = result.get(
        "web_evidence",
        state.get("web_evidence", [])
    )

    return {
        "observation": observation,
        "answer": answer,
        "source": source,
        "evidence_results": evidence_results,

        "tool_history": result.get(
            "tool_history",
            state.get("tool_history", [])
        ),

        "web_search_count": web_search_count,
        "web_evidence": web_evidence,
        "new_web_evidence": result.get(
            "new_web_evidence",
            []
        ),


        "has_error": has_error,
        "error": result.get("error"),
        "error_type": (
            result.get("error_type")
            if has_error
            else None
        ),
        "error_stage": (
            "executor"
            if has_error
            else None
        ),
        "retry_count": new_retry
    }


# =====================
# Memory 保存节点
# =====================

def memory_save_node(state):
    remember = state.get("remember", False)
    new_memory = state.get("new_memory")

    log(
        "MEMORY SAVE",
        {
            "remember": remember,
            "new_memory": new_memory
        }
    )

    if not remember or not new_memory:
        return {
            "memory_saved": False,
            "answer": None,
            "retry_count": state.get("retry_count", 0)
        }

    try:
        user_id = "user_001"

        operations = (
            new_memory
            if isinstance(new_memory, list)
            else [new_memory]
        )

        answers = []
        all_success = True

        for operation in operations:
            if not isinstance(operation, dict):
                all_success = False
                answers.append("记忆操作未成功：格式无效。")
                continue

            action = operation.get("action", "add")
            key = operation.get("key")
            value = operation.get("value")
            old_value = operation.get("old_value")
            new_value = operation.get("new_value")

            if action == "add":
                operation_result = add_memory(user_id, key, value)

            elif action == "update":
                operation_result = update_memory(
                    user_id, key, old_value, new_value
                )

            elif action == "delete":
                operation_result = delete_memory(user_id, key, value)

            else:
                operation_result = {
                    "success": False,
                    "message": "未知记忆操作",
                    "changed": False
                }

            success = operation_result["success"]
            message = operation_result["message"]
            changed = operation_result["changed"]

            all_success = all_success and success

            if success:
                if action == "add":
                    if changed:
                        answer = f"好的，我已经记住你的{key}：{value}。"
                    else:
                        answer = f"你的{key}：{value}已经在记忆中了，无需重复保存。"

                elif action == "update":
                    if changed:
                        answer = (
                            f"好的，我已经把你的"
                            f"{old_value}"
                            f"修改为"
                            f"{new_value}。"
                        )
                    else:
                        answer = message

                else:
                    answer = f"好的，我已经删除你的{value}记录。"

            else:
                answer = f"记忆操作未成功：{message}。"

            answers.append(answer)

            log(
                "MEMORY SAVE RESULT",
                {
                    "action": action,
                    "key": key,
                    "success": success,
                    "changed": changed,
                    "message": message
                }
            )

        long_memory = get_user_memory(user_id)

        return {
            "memory_saved": all_success,
            "remember": False,
            "new_memory": None,
            "long_memory": long_memory,
            "answer": "\n".join(answers),
            "retry_count": state.get("retry_count", 0)
        }

    except Exception as exc:
        return node_error_result(state, "memory_save", exc)
# =====================
# Planner 计划推进节点
# =====================

def plan_progress_node(state):
    """
    根据当前步骤完成状态推进 Planner 计划。
    只有当前步骤验收通过，才允许推进到下一步。
    """
    plan = state.get("plan") or []
    current_step = state.get("current_plan_step", 1)
    completed = state.get("plan_step_completed", False)

    if not plan:
        log("计划推进", "没有计划，保持原状态")
        return {}

    if not completed:
        log(
            "计划推进",
            f"步骤 {current_step} 尚未完成，暂不推进"
        )
        return {}

    current_index = None

    for index, item in enumerate(plan):
        if (
            isinstance(item, dict)
            and item.get("step") == current_step
        ):
            current_index = index
            break

    if current_index is None:
        log("计划推进", f"找不到步骤 {current_step}")
        return {}

    if current_index + 1 < len(plan):
        next_item = plan[current_index + 1]
        next_step = next_item.get("step", current_step + 1)
        next_task = next_item.get("task")

        log(
            "计划推进",
            {
                "完成步骤": current_step,
                "下一步骤": next_step,
                "下一任务": next_task
            }
        )

        return {
            "current_plan_step": next_step,
            "current_task": next_task,
            "plan_step_completed": False,
            "plan_step_retry_count": 0,
            "plan_completed": False,
            "plan_failed": False,
            "observation": None,
            "action": {},
            "has_error": False,
            "error": None,
            "error_stage": None,
            "retry_count": state.get("retry_count", 0),
            "answer": None
        }

    log("计划推进", "所有计划步骤均已完成")

    return {
        "current_plan_step": current_step,
        "current_task": None,
        "plan_step_completed": True,
        "plan_completed": True,
        "plan_failed": False,
        "action": {
            "action": "final",
            "reason": "所有计划步骤均已完成"
        }
    }


# =====================
# Planner 步骤验收节点
# =====================



def _is_verified_web_search_step(state):
    """
    根据实际联网搜索结果，判断 Planner 搜索步骤是否完成。
    """
    task = state.get("current_task") or ""

    if not isinstance(task, str):
        return False

    task = task.strip()

    search_markers = ("搜索", "查找", "检索")
    source_markers = ("来源", "网页", "网站", "权威资料")

    if not any(marker in task for marker in search_markers):
        return False

    if not any(marker in task for marker in source_markers):
        return False

    # 提取任务要求的最少来源数量
    count_match = re.search(r"至少\s*(\d+)\s*个?", task)
    required_count = int(count_match.group(1)) if count_match else 1

    evidence = state.get("web_evidence") or []
    unique_urls = set()

    for item in evidence:
        if not isinstance(item, dict):
            continue

        url = item.get("url")
        page_content = item.get("content")

        if not isinstance(url, str) or not isinstance(page_content, str):
            continue

        if not page_content.strip():
            continue

        try:
            parsed = urlsplit(url.strip())

            if parsed.scheme.lower() not in ("http", "https"):
                continue

            if not parsed.netloc:
                continue

            normalized_url = (
                parsed.scheme.lower()
                + "://"
                + parsed.netloc.lower()
                + parsed.path.rstrip("/")
            )

            if parsed.query:
                normalized_url += "?" + parsed.query

            unique_urls.add(normalized_url)

        except ValueError:
            continue

    completed = len(unique_urls) >= required_count

    log(
        "联网搜索步骤确定性验收",
        {
            "required_sources": required_count,
            "valid_unique_sources": len(unique_urls),
            "completed": completed
        }
    )

    return completed


def plan_step_judge_node(state):
    """
    判断 Planner 当前步骤是否完成。

    验收失败：
    1. 保存验收反馈
    2. 清除当前步骤失败的执行结果
    3. 增加步骤级重试次数
    4. 超过重试上限则终止计划
    """
    plan = state.get("plan") or []
    current_task = state.get("current_task")

    if not plan or not current_task:
        log("计划步骤判断", "没有当前计划任务")
        return {
            "plan_step_completed": False
        }

    if state.get("has_error", False):
        log("计划步骤判断", "执行发生错误，交由错误恢复流程处理")
        return {
            "plan_step_completed": False
        }

    current_retry = state.get("plan_step_retry_count", 0) or 0
    max_retries = 2

    if _is_verified_web_search_step(state):
        completed = True

        log(
            "计划步骤判断",
            "联网搜索结果通过确定性验收，"
            "有效网页来源数量达标，跳过 LLM 验收"
        )

    else:
        try:
            completed = judge_plan_step(state)

        except LLMRequestError as exc:
            return llm_error_result(
                state,
                "plan_step_judge",
                exc
            )

    if completed:
        log(
            "计划步骤判断",
            {
                "步骤": state.get("current_plan_step"),
                "结果": "验收通过",
                "重试次数": current_retry
            }
        )

        plan_results = list(state.get("plan_results") or [])
        current_step = state.get("current_plan_step", 1)

        step_result = {
            "step": current_step,
            "task": current_task,
            "observation": state.get("observation"),
            "answer": state.get("answer"),
            "source": state.get("source"),
        }

        existing_index = next(
            (
                index
                for index, item in enumerate(plan_results)
                if isinstance(item, dict)
                and item.get("step") == current_step
            ),
            None
        )

        if existing_index is None:
            plan_results.append(step_result)
        else:
            plan_results[existing_index] = step_result

        log(
            "计划步骤结果已保存",
            {
                "步骤": current_step,
                "任务": current_task,
                "来源": state.get("source"),
                "结果数量": len(plan_results)
            }
        )

        # 同步更新本次通过验收的 evidence 状态
        evidence_results = list(
            state.get("evidence_results") or []
        )

        matched_evidence = False

        for evidence in reversed(evidence_results):
            if not isinstance(evidence, dict):
                continue

            if (
                evidence.get("step") == current_step
                and evidence.get("task") == current_task
                and evidence.get("source") == state.get("source")
                and evidence.get("observation") == state.get("observation")
                and evidence.get("answer") == state.get("answer")
            ):
                evidence["accepted"] = True
                matched_evidence = True
                break

        if matched_evidence:
            log(
                "EVIDENCE ACCEPTED",
                {
                    "step": current_step,
                    "task": current_task,
                    "source": state.get("source")
                }
            )
        else:
            log(
                "EVIDENCE ACCEPTANCE WARNING",
                {
                    "step": current_step,
                    "task": current_task,
                    "reason": "未找到与本次验收结果匹配的 evidence"
                }
            )

        return {
            "plan_step_completed": True,
            "plan_results": plan_results,
            "evidence_results": evidence_results,
            "plan_step_feedback": None,
            "has_error": False,
            "error": None,
            "error_stage": None
        }

    new_retry = current_retry + 1

    # 记录本次未通过验收的反馈
    feedback = (
        f"当前步骤第 {new_retry} 次验收未通过。"
        f"当前任务：{current_task}。"
        f"上一次执行结果未能充分完成当前任务。"
        "请重新分析任务，调整执行方式，获取新的有效结果。"
    )

    log(
        "计划步骤判断",
        {
            "步骤": state.get("current_plan_step"),
            "任务": current_task,
            "结果": "验收未通过",
            "当前重试次数": new_retry,
            "最大重试次数": max_retries
        }
    )

    if new_retry > max_retries:
        log(
            "计划步骤判断",
            f"步骤 {state.get('current_plan_step')} 重试次数耗尽，计划终止"
        )

        return {
            "plan_step_completed": False,
            "plan_step_retry_count": new_retry,
            "plan_step_feedback": feedback,
            "plan_completed": False,
            "plan_failed": True,
            "current_task": None,
            "answer": (
                f"计划未能完成：第 "
                f"{state.get('current_plan_step')} 步"
                f"「{current_task}」连续未通过验收，"
                f"已达到最大重试次数（{max_retries} 次）。"
            ),
            "action": {
                "action": "final",
                "reason": "计划步骤验收失败，重试次数耗尽"
            }
        }

    # 验收失败：清除当前步骤的旧执行结果
    return {
        "plan_step_completed": False,
        "plan_step_retry_count": new_retry,
        "plan_step_feedback": feedback,
        "observation": None,
        "answer": None,
        "source": None,
        "action": None,
        "has_error": False,
        "error": None,
        "error_stage": None
    }
# =====================
# 最终答案汇总节点
# =====================



def final_summary_node(state, config=None):
    """
    统一处理最终答案。

    1. 优先使用经过步骤验收的 plan_results。
    2. 最终总结只使用精简后的核验信息。
    3. 不重复注入完整网页正文。
    4. 检查 LLM 是否真正完成生成。
    5. 输出约束校验失败时进入统一错误恢复流程。
    """

    question = state.get("question", "") or ""

    emit_stage(config, "generating", "正在生成回答...")

    plan_results = state.get("plan_results") or []
    evidence_results = state.get("evidence_results") or []

    # 只使用通过计划步骤验收的结果。
    summary_results = plan_results

    existing_answer = (state.get("answer") or "").strip()

    configurable = (config or {}).get("configurable", {})
    streaming_enabled = configurable.get("stream_tokens", False)

    writer = get_stream_writer() if streaming_enabled else None



    log(
        "FINAL SUMMARY INPUT",
        {
            "question": question,
            "plan_result_count": len(plan_results),
            "unaccepted_evidence_result_count": sum(
                1 for item in evidence_results
                if not item.get("accepted", False)
            ),
            "has_existing_answer": bool(existing_answer),
            "streaming_enabled": streaming_enabled,
        },
    )

    # =================================
    # 已有答案保留
    # =================================

    web_evidence = state.get("web_evidence") or []

    # search_web 已经生成完整答案，不再调用第二次 LLM 总结
    if existing_answer and web_evidence:
        log(
            "WEB SEARCH ANSWER PRESERVED",
            {
                "source": state.get("source"),
                "web_evidence_count": len(web_evidence),
                "answer_length": len(existing_answer),
            },
        )

        safe_existing_answer = sanitize_answer_urls(
            existing_answer,
            state,
        )

        return {
            "answer": safe_existing_answer,
            "source": "mcp",
            "has_error": False,
            "error": None,
            "error_stage": None,
        }

    # 其他没有计划结果的任务，保持原有逻辑
    if not summary_results and existing_answer:
        log(
            "FINAL ANSWER PRESERVED",
            {
                "source": state.get("source"),
                "answer_length": len(existing_answer),
            },
        )

        safe_existing_answer = sanitize_answer_urls(
            existing_answer,
            state,
        )

        return {
            "answer": safe_existing_answer,
            "source": state.get("source") or "existing_answer",
            "has_error": False,
            "error": None,
            "error_stage": None,
        }

    # =================================
    # 构建精简的最终总结上下文
    # =================================

    def compact_text(value, limit):
        if value is None:
            return ""

        if not isinstance(value, str):
            value = str(value)

        return value.strip()[:limit]

    def append_with_budget(target, item, budget):
        candidate = target + [item]

        candidate_text = json.dumps(
            candidate,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

        if len(candidate_text) <= budget:
            target.append(item)
            return True

        return False

    compact_plan_results = []

    for index, item in enumerate(summary_results[:5]):
        if not isinstance(item, dict):
            continue

        compact_item = {
            "step": item.get("step"),
            "task": compact_text(item.get("task"), 200),
            "source": compact_text(item.get("source"), 80),
        }

        # 最后一个步骤通常包含最终整理结果。
        # 优先保留它的答案。
        if index == len(summary_results[:5]) - 1:
            compact_item["answer"] = compact_text(
                item.get("answer") or item.get("observation"),
                3000,
            )

        append_with_budget(
            compact_plan_results,
            compact_item,
            3000,
        )

    # 最终总结只使用通过 Planner 步骤验收的结果。
    summary_context = {
        "plan_results": compact_plan_results,
    }

    results_text = json.dumps(
        summary_context,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )

    log(
        "FINAL SUMMARY CONTEXT COMPRESSION",
        {
            "original_plan_result_count": len(summary_results),
            "compact_plan_result_count": len(compact_plan_results),
            "raw_web_evidence_count": len(
                state.get("web_evidence") or []
            ),
            "raw_evidence_injected": False,
            "final_context_chars": len(results_text),
            "context_budget": 5800,
        },
    )

    # =================================
    # 解析用户输出约束
    # =================================

    chinese_numbers = {
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
        "十": 10,
    }

    def parse_number(value):
        if value.isdigit():
            return int(value)

        return chinese_numbers.get(value)

    constraints = {
        "sentence_count": None,
        "bullet_count": None,
        "json_required": bool(
            re.search(r"\bjson\b", question, re.IGNORECASE)
        ),
    }

    sentence_match = re.search(
        r"([一二两三四五六七八九十\d]+)\s*(?:句话|个句子)",
        question,
    )

    if sentence_match:
        constraints["sentence_count"] = parse_number(
            sentence_match.group(1)
        )

    if re.search(r"列出|要点|条目|项目|分点|几点", question):
        bullet_match = re.search(
            r"([一二两三四五六七八九十\d]+)\s*"
            r"(?:个要点|条要点|个条目|条目|个项目|项|点|条)",
            question,
        )

        if bullet_match:
            constraints["bullet_count"] = parse_number(
                bullet_match.group(1)
            )

    log("OUTPUT CONSTRAINTS", constraints)

    # =================================
    # 构造最终回答提示词
    # =================================

    if summary_results:
        system_content = (
            "你是一个严谨的 AI 学习助手。"
            "请直接回答用户的原始问题，并严格遵守用户明确提出的"
            "句子数量、要点数量、格式、语言和详细程度要求。"
            "回答必须严格以执行过程中通过验收的计划步骤结果为依据。"
            "不得补充证据中没有出现的具体事实、功能、来源或操作能力。"
            "不得将证据中的概括性表述擅自扩展为具体事实。"
            "如果提供了来源标题和 URL，应在相关事实后标注来源。"
            "不得编造来源、URL 或原文摘录。"
            "不要逐步复述计划执行过程。"
            "只输出最终回答正文，不输出分析过程。"
        )

        user_content = (
            f"用户原始问题：\n{question}\n\n"
            f"精简后的计划执行结果：\n{results_text}\n\n"
            "请仅根据以上信息回答用户的问题。"
            "可以调整语言使表达更加通俗易懂，"
            "但不得增加没有证据支持的事实。"
            "优先满足用户明确指定的输出约束。"
        )

    else:
        system_content = (
            "你是一个友好、严谨的 AI 学习助手。"
            "请直接回答用户的原始问题。"
            "当前没有经过验收的工具执行结果或计划步骤结果，"
            "因此不要声称自己执行过工具、查询过知识库或完成过外部操作。"
            "对于问候、闲聊和一般知识问题，正常自然地回答。"
            "严格遵守用户明确提出的句子数量、要点数量、格式、语言和详细程度要求。"
            "只输出最终回答正文，不输出分析过程。"
        )

        user_content = (
            f"用户原始问题：\n{question}\n\n"
            "请直接回答用户的问题。"
        )

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]

    # =================================
    # 输出约束校验
    # =================================

    def validate_answer(answer):
        errors = []

        checked_answer = answer.strip()

        if len(re.sub(r"\s+", "", checked_answer)) < 2:
            errors.append(
                "答案内容过短，不能视为有效回答。"
            )

        expected_sentences = constraints["sentence_count"]

        if expected_sentences is not None:
            endings = re.findall(
                r"[。！？!?]+|(?<!\d)\.(?=\s|$)",
                checked_answer,
            )

            actual_sentences = len(endings)

            if actual_sentences != expected_sentences:
                errors.append(
                    f"用户要求 {expected_sentences} 句话，"
                    f"当前检测到 {actual_sentences} 句。"
                )

        expected_bullets = constraints["bullet_count"]

        if expected_bullets is not None:
            bullet_lines = re.findall(
                r"(?m)^\s*(?:[-*•]\s+|\d+[.、)]\s+)",
                checked_answer,
            )

            if len(bullet_lines) != expected_bullets:
                errors.append(
                    f"用户要求 {expected_bullets} 个要点，"
                    f"当前检测到 {len(bullet_lines)} 个列表项。"
                )

        if constraints["json_required"]:
            json_text = checked_answer

            if json_text.startswith("```"):
                json_text = re.sub(
                    r"^```(?:json)?\s*|\s*```$",
                    "",
                    json_text,
                    flags=re.IGNORECASE,
                ).strip()

            try:
                json.loads(json_text)

            except (json.JSONDecodeError, TypeError):
                errors.append(
                    "用户要求 JSON，但当前输出不是有效 JSON。"
                )

        return errors

    # =================================
    # 最终答案生成与重试
    # =================================

    answer = ""
    last_errors = []
    max_attempts = 3

    for attempt in range(max_attempts):

        try:
            generation_metadata = {}

            if streaming_enabled:
                chunks = []

                for chunk in stream_llm(
                    messages,
                    metadata_callback=generation_metadata.update,
                ):
                    chunks.append(chunk)

                    writer({
                        "type": "token",
                        "content": chunk,
                    })

                answer = "".join(chunks).strip()

                if not generation_metadata.get("done_received"):
                    last_errors = [
                        "流式生成未收到 Ollama 的结束事件，"
                        "本次输出不能视为完整答案。"
                    ]

                    log(
                        "FINAL SUMMARY GENERATION INCOMPLETE",
                        {
                            "attempt": attempt + 1,
                            "metadata": generation_metadata,
                        },
                    )

                    writer({"type": "reset"})
                    break

            else:
                response = call_llm(messages)

                answer = (
                    (response.get("message") or {})
                    .get("content", "")
                    .strip()
                )

                generation_metadata = {
                    "done_received": response.get("done"),
                    "done_reason": response.get("done_reason"),
                    "eval_count": response.get("eval_count"),
                    "prompt_eval_count": response.get(
                        "prompt_eval_count"
                    ),
                }

                if response.get("done") is False:
                    last_errors = [
                        "Ollama 未确认本次生成正常结束。"
                    ]

                    log(
                        "FINAL SUMMARY GENERATION INCOMPLETE",
                        {
                            "attempt": attempt + 1,
                            "metadata": generation_metadata,
                        },
                    )

                    break

            # Ollama 明确表示因为长度限制而终止。
            if generation_metadata.get("done_reason") == "length":
                last_errors = [
                    "LLM 因生成长度或上下文限制提前终止，"
                    "当前答案可能不完整，不能作为成功结果。"
                ]

                log(
                    "FINAL SUMMARY TRUNCATED",
                    {
                        "attempt": attempt + 1,
                        "answer_length": len(answer),
                        "metadata": generation_metadata,
                    },
                )

                if streaming_enabled:
                    writer({"type": "reset"})

                break

        except LLMRequestError as exc:
            if streaming_enabled:
                writer({"type": "reset"})

            return llm_error_result(
                state,
                "final_summary",
                exc,
            )

        except Exception as exc:
            log("FINAL SUMMARY FAILED", str(exc))

            if streaming_enabled:
                writer({"type": "reset"})

            last_errors = [
                f"最终答案生成失败：{exc}"
            ]

            break

        if not answer:
            last_errors = ["LLM 返回内容为空。"]

            if streaming_enabled:
                writer({"type": "reset"})

            break

        answer = sanitize_answer_urls(answer, state)

        errors = validate_answer(answer)
        last_errors = errors

        log(
            "OUTPUT VALIDATION",
            {
                "attempt": attempt + 1,
                "passed": not errors,
                "errors": errors,
                "answer_length": len(answer),
                "generation_metadata": generation_metadata,
            },
        )

        if not errors:
            log(
                "FINAL SUMMARY COMPLETED",
                {
                    "answer_length": len(answer),
                    "done_reason": generation_metadata.get(
                        "done_reason"
                    ),
                },
            )

            return {
                "answer": answer,
                "source": (
                    "planner_summary"
                    if plan_results
                    else "direct_answer"
                ),
                "has_error": False,
                "error": None,
                "error_stage": None,
            }

        if streaming_enabled:
            writer({"type": "reset"})

        if attempt == max_attempts - 1:
            break

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个回答格式修正器。"
                    "请根据校验错误修正原答案，同时保留有依据的事实。"
                    "必须严格遵守用户的原始要求。"
                    "只输出修正后的完整答案，不要解释修改过程。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"用户原始问题：\n{question}\n\n"
                    f"原答案：\n{answer}\n\n"
                    f"校验错误：\n"
                    f"{json.dumps(errors, ensure_ascii=False)}\n\n"
                    "请修正所有列出的错误，并只返回最终答案。"
                ),
            },
        ]

    log(
        "OUTPUT VALIDATION FAILED",
        {
            "errors": last_errors,
            "answer_length": len(answer),
        },
    )

    retry_count = (state.get("retry_count", 0) or 0) + 1

    return {
        "answer": answer or None,
        "source": (
            "planner_summary"
            if plan_results
            else "direct_answer"
        ),
        "has_error": True,
        "error": "；".join(last_errors) or "最终答案生成失败。",
        "error_stage": "final_summary",
        "retry_count": retry_count,
    }