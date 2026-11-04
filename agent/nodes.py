
import json
import re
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


# =====================
# LLM 请求异常统一状态
# =====================

def llm_error_result(state, stage, exc):
    """
    将 LLM 请求异常转换为 Graph 可识别的错误状态。
    全局 retry_count 在这里统一增加一次。
    """
    retry_count = (state.get("retry_count", 0) or 0) + 1

    error = str(exc)

    log(
        "LLM REQUEST ERROR",
        {
            "stage": stage,
            "error": error,
            "retry_count": retry_count
        }
    )

    return {
        "has_error": True,
        "error": error,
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
            "remember": False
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

    if not remember or not isinstance(new_memory, dict):
        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False
        }

    if new_memory.get("action") not in {
        "add",
        "update",
        "delete"
    }:
        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False
        }

    return {
        "new_memory": new_memory,
        "memory_source": question,
        "remember": True,
        "has_error": False,
        "error": None,
        "error_stage": None
    }


# =====================
# Planner 节点
# =====================

def planner_node(state):
    question = state.get("question", "")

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
        "retry_count": 0
    }


# =====================
# Brain 节点
# =====================

def brain_node(state):
    user_id = "user_001"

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
        "has_error": False,
        "error": None,
        "error_stage": None,
        "retry_count": state.get("retry_count", 0)
    }


# =====================
# Executor 节点
# =====================

def executor_node(state):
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

    return {
        "observation": result.get("observation"),
        "answer": result.get("answer"),
        "source": result.get("source"),

        "tool_history": result.get(
            "tool_history",
            state.get("tool_history", [])
        ),

        "has_error": has_error,
        "error": result.get("error"),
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

    user_id = "user_001"

    action = new_memory.get("action", "add")
    key = new_memory.get("key")
    value = new_memory.get("value")
    old_value = new_memory.get("old_value")
    new_value = new_memory.get("new_value")

    if action == "add":
        operation_result = add_memory(
            user_id,
            key,
            value
        )

    elif action == "update":
        operation_result = update_memory(
            user_id,
            key,
            old_value,
            new_value
        )

    elif action == "delete":
        operation_result = delete_memory(
            user_id,
            key,
            value
        )

    else:
        operation_result = {
            "success": False,
            "message": "未知记忆操作",
            "changed": False
        }

    success = operation_result["success"]
    message = operation_result["message"]
    changed = operation_result["changed"]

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

        elif action == "delete":
            answer = f"好的，我已经删除你的{value}记录。"

    else:
        answer = f"记忆操作未成功：{message}。"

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

    return {
        "memory_saved": success,
        "remember": False,
        "new_memory": None,
        "long_memory": get_user_memory(user_id),
        "answer": answer,
        "retry_count": state.get("retry_count", 0)
    }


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
            "retry_count": 0,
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

def plan_step_judge_node(state):
    """
    判断当前计划步骤是否完成。
    验收失败时，独立记录步骤重试次数。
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

    try:
        completed = judge_plan_step(state)

    except LLMRequestError as exc:
        return llm_error_result(
            state,
            "plan_step_judge",
            exc
        )

    current_retry = state.get(
        "plan_step_retry_count",
        0
    ) or 0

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
                if isinstance(item, dict) and item.get("step") == current_step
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
                "结果数量": len(plan_results),
            }
        )

        return {
            "plan_step_completed": True,
            "plan_results": plan_results,
            "has_error": False,
            "error": None,
            "error_stage": None
        }

    new_retry = current_retry + 1
    max_retries = 2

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

    return {
        "plan_step_completed": False,
        "plan_step_retry_count": new_retry
    }


# =====================
# 最终答案汇总节点
# =====================

def final_summary_node(state):
    """
    汇总计划执行结果，并校验用户明确提出的输出约束。
    当前支持：
    1. 指定句子数量
    2. 指定要点数量
    3. JSON 格式
    4. 校验失败后最多修正两次
    """
    question = state.get("question", "")
    plan_results = state.get("plan_results") or []

    log(
        "FINAL SUMMARY INPUT",
        {"question": question, "result_count": len(plan_results)},
    )

    if not plan_results:
        return {
            "answer": (
                "计划执行已结束，但没有可用于汇总的步骤结果。"
                "请检查 Planner、步骤验收以及 plan_results 的保存逻辑。"
            ),
            "source": "planner_summary",
            "has_error": True,
            "error": "没有可用于汇总的步骤结果。",
        }

    results_text = json.dumps(
        plan_results,
        ensure_ascii=False,
        indent=2,
        default=str,
    )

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

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个严谨的 AI 学习助手。"
                "请直接回答用户的原始问题，并严格遵守用户明确提出的"
                "句子数量、要点数量、格式、语言和详细程度要求。"
                "只使用已完成计划步骤中有依据的信息，不得编造事实。"
                "不要逐步复述计划执行过程。"
                "只输出最终回答正文，不输出分析过程。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"用户原始问题：\n{question}\n\n"
                f"计划执行结果：\n{results_text}\n\n"
                "请综合以上信息直接回答用户的问题，"
                "优先满足用户明确指定的输出约束。"
            ),
        },
    ]

    def validate_answer(answer):
        """返回未通过的约束；空列表表示通过当前可检查的规则。"""
        errors = []
        checked_answer = answer.strip()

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

    answer = ""
    last_errors = []

    max_attempts = 3

    for attempt in range(max_attempts):
        try:
            response = call_llm(messages)

        except LLMRequestError as exc:
            # 将最终汇总阶段的 LLM 请求异常转换为 Graph 错误状态。
            return llm_error_result(
                state,
                "final_summary",
                exc
            )

        except Exception as exc:
            log("FINAL SUMMARY FAILED", str(exc))
            last_errors = ["最终答案生成失败。"]
            break

        answer = (
            (response.get("message") or {})
            .get("content", "")
            .strip()
        )

        if not answer:
            last_errors = ["LLM 返回内容为空。"]
            break

        errors = validate_answer(answer)
        last_errors = errors

        log(
            "OUTPUT VALIDATION",
            {
                "attempt": attempt + 1,
                "passed": not errors,
                "errors": errors,
            },
        )

        if not errors:
            log(
                "FINAL SUMMARY COMPLETED",
                {"answer_length": len(answer)},
            )

            return {
                "answer": answer,
                "source": "planner_summary",
                "has_error": False,
                "error": None,
                "error_stage": None
            }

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
        {"errors": last_errors},
    )

    if answer:
        return {
            "answer": answer,
            "source": "planner_summary",
            "has_error": True,
            "error": (
                "最终答案未通过输出约束校验，"
                "或生成过程中发生错误。"
            ),
        }

    return {
        "answer": None,
        "source": "planner_summary",
        "has_error": True,
        "error": "最终答案生成失败。",
    }
