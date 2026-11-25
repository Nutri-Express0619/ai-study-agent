import json
import re

from llm import call_llm
from agent.logger import log


# 复杂任务标记：出现这些明确的任务意图时，交给 LLM 规划。
COMPLEX_MARKERS = [
    "制定计划",
    "制定方案",
    "设计方案",
    "学习计划",
    "实施方案",
    "比较",
    "对比",
    "分别",
    "逐项",
    "逐一",
    "分阶段",
    "多个独立任务",
    "多个目标",
    "帮我规划",
    "规划并执行",
    "设计并实现",
    "开发并部署",
    "实现并部署",
]

# 多目标组合标记。
MULTI_GOAL_MARKERS = [
    "并制定",
    "并设计",
    "并生成",
    "并实现",
    "并完成",
    "再制定",
    "再设计",
    "再生成",
    "再比较",
    "后制定",
    "后总结",
]

# 高复杂度任务标记。
HIGH_COMPLEXITY_MARKERS = [
    "分阶段",
    "端到端",
    "从零开始",
    "完整项目",
    "整体架构",
    "系统设计",
    "完整实施方案",
    "多个独立任务",
]


# Planner 最大步骤数量。
MAX_PLAN_STEPS = 5


def is_simple_task(question: str) -> bool:
    """
    使用确定性规则识别简单任务。

    简单任务直接生成单步计划。

    注意：
    普通知识点之间的连接词，例如：
    "以及"、"并且"、"包括"，
    不代表用户要求执行多个独立任务。
    """

    text = " ".join(question.strip().split())

    if not text:
        return True

    if any(marker in text for marker in COMPLEX_MARKERS):
        return False

    if any(marker in text for marker in MULTI_GOAL_MARKERS):
        return False

    return True


def _get_complexity_guidance(question: str) -> str:
    """
    根据任务特征，为 Planner 提供不同的规划粒度。
    """

    if any(marker in question for marker in HIGH_COMPLEXITY_MARKERS):
        return """
当前任务属于高复杂度任务。

规划要求：
- 优先生成 3 到 5 个步骤。
- 保留必要的任务依赖关系。
- 不要遗漏用户要求的独立目标。
"""

    return """
当前任务属于中等复杂度任务。

规划要求：
- 优先生成 2 到 3 个步骤。
- 将相关知识点合并处理。
- 不要把一个完整问题机械地拆成多个小问题。
"""


def _extract_json(content: str) -> dict:
    """
    从模型输出中提取 JSON。
    支持模型使用 Markdown 代码块包裹 JSON。
    """

    content = content.strip()

    content = re.sub(
        r"^```(?:json)?\s*",
        "",
        content,
        flags=re.IGNORECASE
    )

    content = re.sub(r"\s*```$", "", content)

    return json.loads(content.strip())


def _validate_plan(plan: list) -> list:
    """
    校验并规范化计划。

    1. 过滤无效步骤。
    2. 重新生成连续的步骤编号。
    3. 超过最大步骤数量时，合并多余步骤。
    """

    validated_plan = []

    for item in plan:
        if not isinstance(item, dict):
            continue

        task = item.get("task")

        if not isinstance(task, str) or not task.strip():
            continue

        validated_plan.append({
            "step": len(validated_plan) + 1,
            "task": task.strip()
        })

    if len(validated_plan) > MAX_PLAN_STEPS:
        log(
            "Planner 步骤数量超过限制，开始合并",
            {
                "original_count": len(validated_plan),
                "max_steps": MAX_PLAN_STEPS
            }
        )

        # 保留前四步，将第五步及之后的任务合并。
        first_steps = validated_plan[:MAX_PLAN_STEPS - 1]
        remaining_tasks = [
            item["task"]
            for item in validated_plan[MAX_PLAN_STEPS - 1:]
        ]

        merged_task = "；".join(remaining_tasks)

        validated_plan = first_steps + [
            {
                "step": MAX_PLAN_STEPS,
                "task": merged_task
            }
        ]

    # 重新编号。
    for index, item in enumerate(validated_plan, start=1):
        item["step"] = index

    return validated_plan


def plan_task(question: str) -> dict:
    """
    根据用户任务生成结构化计划。

    简单任务：
        直接生成单步计划，不调用 Planner LLM。

    中等复杂度任务：
        优先生成 2 到 3 步。

    高复杂度任务：
        优先生成 3 到 5 步。

    所有复杂任务最多保留 5 步。
    """

    question = question.strip()

    # 第一阶段：识别简单任务。
    if is_simple_task(question):
        result = {
            "goal": question,
            "plan": [
                {
                    "step": 1,
                    "task": question
                }
            ]
        }

        log("Planner 识别为简单任务，使用单步计划", result)

        return result

    # 第二阶段：生成复杂任务规划。
    complexity_guidance = _get_complexity_guidance(question)

    prompt = f"""
你是一个严谨的 AI Agent 任务规划器 Planner。

你的职责是将用户的复杂任务拆解成清晰、有顺序、
可以逐步执行的子任务。

核心原则：

1. 准确保留用户的真实目标。
2. 每个步骤只描述一个主要任务。
3. 步骤按照合理的执行顺序排列。
4. 不要擅自增加用户没有要求的目标。
5. 不要编造工具调用结果。
6. 每个步骤都必须服务于用户的原始目标。
7. 相关知识点应当合并处理，不要过度拆解。
8. 不要把一个完整的知识问题机械地拆成多个步骤。
9. 只有确实需要独立执行的任务才应该拆分。
10. 总步骤数量必须在 2 到 5 步之间。
11. 不要生成重复或含义相近的步骤。

{complexity_guidance}

输出要求：

只输出合法 JSON，不要输出 Markdown 代码块，
不要输出额外解释。

输出格式：

{{
    "goal": "用户的最终目标",
    "plan": [
        {{
            "step": 1,
            "task": "第一个子任务"
        }},
        {{
            "step": 2,
            "task": "第二个子任务"
        }}
    ]
}}

用户任务：

{question}
"""

    messages = [
        {
            "role": "system",
            "content": prompt
        }
    ]

    try:
        result = call_llm(messages)

        content = result["message"]["content"].strip()

        log("Planner 原始输出", content)

        plan_data = _extract_json(content)

    except (json.JSONDecodeError, TypeError, KeyError, AttributeError) as e:
        log("Planner 输出解析失败", str(e))

        return {
            "goal": question,
            "plan": [],
            "error": "Planner 返回的内容无法解析"
        }

    except Exception as e:
        log("Planner 调用失败", str(e))

        return {
            "goal": question,
            "plan": [],
            "error": "Planner 调用失败"
        }

    # 第三阶段：验证 Planner 输出。
    if not isinstance(plan_data, dict):
        return {
            "goal": question,
            "plan": [],
            "error": "Planner 返回的数据格式错误"
        }

    goal = plan_data.get("goal")
    plan = plan_data.get("plan")

    if not isinstance(goal, str) or not isinstance(plan, list):
        return {
            "goal": question,
            "plan": [],
            "error": "Planner 缺少 goal 或 plan 字段"
        }

    if not goal.strip():
        goal = question

    validated_plan = _validate_plan(plan)

    if not validated_plan:
        return {
            "goal": goal,
            "plan": [],
            "error": "Planner 没有生成有效的任务步骤"
        }

    final_result = {
        "goal": goal,
        "plan": validated_plan
    }

    log("Planner 生成计划", final_result)

    return final_result