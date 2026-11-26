import json
import re

from llm import call_llm, LLMRequestError
from agent.logger import log
from long_memory import get_user_memory


USER_ID = "user_001"


def _clean_json_content(content):
    """清理 LLM 返回的 Markdown JSON 包装。"""

    content = content.strip()

    content = re.sub(
        r"^```(?:json)?\s*",
        "",
        content
    )

    content = re.sub(
        r"\s*```$",
        "",
        content
    )

    return content.strip()


def _normalize_key(key):
    """
    统一记忆字段名称。
    学习目标、学习内容统一使用 learning_goal。
    """

    key_mapping = {
        "learning_topic": "learning_goal",
        "learning_topics": "learning_goal",
        "learning_goal": "learning_goal",
        "学习目标": "learning_goal",
        "学习内容": "learning_goal",
        "hobbies": "hobbies",
        "兴趣": "hobbies",
        "兴趣爱好": "hobbies",
        "major": "major",
        "专业": "major",
        "name": "name",
        "姓名": "name",
        "nickname": "nickname",
        "昵称": "nickname",
        "goal": "goal",
        "目标": "goal",
    }

    return key_mapping.get(key, key)


KNOWN_MEMORY_FIELDS = {
    "name",
    "nickname",
    "major",
    "learning_goal",
    "hobbies",
    "goal",
}


def _extract_direct_memories(memory, question):
    """
    兼容模型直接返回字段名的记忆格式。

    例如模型返回：
    {"remember": true, "major": "后端工程师", "learning_goal": "掌握 RAG"}

    这类结果不包含 memory_key / memory_value，
    需要转换成多个标准的记忆新增操作。
    """

    operations = []

    for raw_key, raw_value in memory.items():
        key = _normalize_key(raw_key)

        if key not in KNOWN_MEMORY_FIELDS:
            continue

        values = raw_value if isinstance(raw_value, list) else [raw_value]

        for value in values:
            if isinstance(value, str) and value.strip():
                operations.append(
                    {
                        "action": "add",
                        "key": key,
                        "value": value.strip(),
                        "old_value": None,
                        "new_value": None,
                    }
                )

    # 模型有时会漏掉姓名，补充常见的“我叫xxx”表达
    if not any(item["key"] == "name" for item in operations):
        match = re.search(
            r"(?:我叫|我的名字是|名字叫)\s*([^\s，,。；;！!？?]+)",
            question,
        )

        if match:
            operations.insert(
                0,
                {
                    "action": "add",
                    "key": "name",
                    "value": match.group(1),
                    "old_value": None,
                    "new_value": None,
                },
            )

    return operations


def _extract_question_memories(question):
    """
    从用户原话中确定性提取常见的个人信息。

    模型有时只返回一个字段，甚至会漏掉姓名和学习目标。
    这里作为补充，确保一次明确表达的多条信息都能保存。
    """

    operations = []

    def add(key, value):
        value = value.strip(" ：:，,。；;！!？?、\t\n")

        if not value:
            return

        if any(
            item["key"] == key and item["value"] == value
            for item in operations
        ):
            return

        operations.append(
            {
                "action": "add",
                "key": key,
                "value": value,
                "old_value": None,
                "new_value": None,
            }
        )

    match = re.search(
        r"(?:我叫|我的名字是|名字叫)\s*([^\s，,。；;！!？?]+)",
        question,
    )
    if match:
        add("name", match.group(1))

    match = re.search(
        r"(?:我|，|,)\s*是\s*(?:一名|一个|个)?\s*([^，,。；;！!？?]+)",
        question,
    )
    if match:
        add("major", match.group(1))

    match = re.search(
        r"(?:学习目标|目标是)\s*(?:是|为)?\s*([^，,。；;！!？?]+)",
        question,
    )
    if match:
        add("learning_goal", match.group(1))

    return operations


def _merge_add_operations(primary, extras):
    """合并新增记忆，并按 key + value 去重。"""

    operations = list(primary)

    for operation in extras:
        if not any(
            item["key"] == operation["key"]
            and item["value"] == operation["value"]
            for item in operations
        ):
            operations.append(operation)

    return operations


def _find_exact_memory_value(current, candidate):
    """
    根据真实记忆寻找目标值。

    允许 LLM 提取部分关键词，但最终必须找到唯一的
    原始记忆字符串，返回数据库中的完整原文。
    """

    if not isinstance(candidate, str) or not candidate.strip():
        return None

    if not isinstance(current, list):
        current = [current]

    candidate = candidate.strip()

    # 优先精确匹配
    if candidate in current:
        return candidate

    # 其次进行唯一子串匹配
    matches = [
        item
        for item in current
        if (
            isinstance(item, str)
            and (
                candidate in item
                or item in candidate
            )
        )
    ]

    if len(matches) == 1:
        return matches[0]

    return None


def _normalize_new_value(old_value, new_value):
    """
    保留原记忆的表达格式。

    例如：
    学习 Python -> 学习 LangGraph
    """

    if not isinstance(new_value, str):
        return None

    new_value = new_value.strip()

    if not new_value:
        return None

    prefix = "学习 "

    if old_value.startswith(prefix):
        if not new_value.startswith(prefix):
            new_value = prefix + new_value

    return new_value


def extract_memory(state):
    question = state.get("question", "").strip()

    if not question:
        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False
        }

    # 获取当前真实长期记忆
    user_memory = get_user_memory(USER_ID)

    prompt = f"""
你是一个长期记忆操作提取器。

你的任务是识别用户明确提出的新增、修改、删除记忆请求。

当前用户的真实长期记忆如下：

{json.dumps(user_memory, ensure_ascii=False, indent=2)}

重要规则：

一、字段规则

学习目标、正在学习的内容统一使用：
learning_goal

兴趣爱好使用：
hobbies

专业使用：
major

必须优先使用当前记忆中已经存在的字段。
禁止随意创造新字段。

二、新增记忆

用户明确要求记住新的长期信息时，返回：

{{
    "remember": true,
    "memory_action": "add",
    "memory_key": "learning_goal",
    "memory_value": "学习 Python"
}}

三、修改记忆

用户明确要求修改已有记忆时：

1. old_value 必须从当前真实长期记忆中提取。
2. 必须保留旧记忆的完整原文。
3. new_value 必须表达用户要求修改后的完整内容。
4. 不得擅自缩短、删除前缀或改变原有表达格式。
5. 找不到明确的旧记忆时，不要猜测。

例如当前记忆：

"learning_goal": ["学习 Python"]

用户输入：

请把我学习的 Python 更新为 LangGraph

必须返回：

{{
    "remember": true,
    "memory_action": "update",
    "memory_key": "learning_goal",
    "old_value": "学习 Python",
    "new_value": "学习 LangGraph"
}}

四、删除记忆

用户明确要求删除已有记忆时：

1. memory_key 必须对应真实字段。
2. memory_value 必须对应当前记忆中的完整原文。
3. 找不到目标记忆时，不要猜测。

例如当前记忆：

"learning_goal": ["学习 LangGraph"]

用户输入：

请删除我学习的 LangGraph 这条记忆

必须返回：

{{
    "remember": true,
    "memory_action": "delete",
    "memory_key": "learning_goal",
    "memory_value": "学习 LangGraph"
}}

五、不需要记忆的情况

普通聊天、知识查询、工具调用、天气查询和临时任务，
都必须返回：

{{
    "remember": false
}}

六、输出要求

只能输出 JSON。
memory_action 只能是 add、update、delete。
不要输出 Markdown。
不要输出解释。

用户输入：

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

        content = result["message"]["content"]
        content = _clean_json_content(content)

        log("Memory Extract原始结果", content)

        memory = json.loads(content)

    except LLMRequestError as e:
        log("Memory Extract：LLM 请求异常", str(e))
        raise

    except Exception as e:
        log("Memory Extract失败", str(e))

        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False
        }

    if not isinstance(memory, dict):
        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False
        }

    explicit_operations = _extract_question_memories(question)

    if memory.get("remember") is not True:
        if explicit_operations:
            log("Memory Extract按用户原话保存", explicit_operations)

            return {
                "new_memory": explicit_operations,
                "memory_source": question,
                "remember": True
            }

        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False
        }

    action = memory.get("memory_action")

    if action not in {"add", "update", "delete"}:
        operations = _merge_add_operations(
            _extract_direct_memories(memory, question),
            explicit_operations,
        )

        if operations:
            log("Memory Extract结构缺失但可保存", operations)

            return {
                "new_memory": operations,
                "memory_source": question,
                "remember": True
            }

        log("Memory Extract结构错误", memory)

        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False
        }

    # 新增记忆：合并模型字段、直接字段和用户原话中的确定性信息
    if action == "add":
        operations = []

        model_key = _normalize_key(memory.get("memory_key"))
        model_value = memory.get("memory_value")

        if (
            model_key
            and isinstance(model_value, str)
            and model_value.strip()
        ):
            operations.append(
                {
                    "action": "add",
                    "key": model_key,
                    "value": model_value.strip(),
                    "old_value": None,
                    "new_value": None,
                }
            )
        else:
            operations.extend(
                _extract_direct_memories(memory, question)
            )

        operations = _merge_add_operations(
            operations,
            explicit_operations,
        )

        if operations:
            log("Memory Extract新增记忆", operations)

            return {
                "new_memory": operations,
                "memory_source": question,
                "remember": True
            }

        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False
        }

    key = _normalize_key(
        memory.get("memory_key")
    )

    if not key:
        return {
            "new_memory": None,
            "memory_source": question,
            "remember": False
        }

    current = user_memory.get(key)

    # =========================
    # 新增记忆校验
    # =========================

    if action == "add":
        value = memory.get("memory_value")

        if not isinstance(value, str) or not value.strip():
            return {
                "new_memory": None,
                "memory_source": question,
                "remember": False
            }

        new_memory = {
            "action": "add",
            "key": key,
            "value": value.strip(),
            "old_value": None,
            "new_value": None
        }

    # =========================
    # 修改记忆校验
    # =========================

    elif action == "update":
        old_value = _find_exact_memory_value(
            current,
            memory.get("old_value")
        )

        if old_value is None:
            log(
                "Memory Extract修改目标不存在或不明确",
                {
                    "key": key,
                    "old_value": memory.get("old_value")
                }
            )

            return {
                "new_memory": None,
                "memory_source": question,
                "remember": False
            }

        new_value = _normalize_new_value(
            old_value,
            memory.get("new_value")
        )

        if not new_value:
            return {
                "new_memory": None,
                "memory_source": question,
                "remember": False
            }

        new_memory = {
            "action": "update",
            "key": key,
            "value": new_value,
            "old_value": old_value,
            "new_value": new_value
        }

    # =========================
    # 删除记忆校验
    # =========================

    else:
        value = _find_exact_memory_value(
            current,
            memory.get("memory_value")
        )

        if value is None:
            log(
                "Memory Extract删除目标不存在或不明确",
                {
                    "key": key,
                    "value": memory.get("memory_value")
                }
            )

            return {
                "new_memory": None,
                "memory_source": question,
                "remember": False
            }

        new_memory = {
            "action": "delete",
            "key": key,
            "value": value,
            "old_value": None,
            "new_value": None
        }

    log("Memory Extract校验通过", new_memory)

    return {
        "new_memory": new_memory,
        "memory_source": question,
        "remember": True
    }