
import requests

from config import (
    BASE_URL,
    MODEL,
    LLM_CONNECT_TIMEOUT,
    LLM_READ_TIMEOUT,
)


class LLMRequestError(Exception):
    """LLM 请求或响应异常。"""


def call_llm(messages, tools=None):
    """
    调用 Ollama Chat API。

    保持原有返回格式：
    {
        "message": {
            "role": "assistant",
            "content": "..."
        },
        ...
    }
    """

    url = f"{BASE_URL}/api/chat"

    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "stream": False,
    }

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=(LLM_CONNECT_TIMEOUT, LLM_READ_TIMEOUT),
        )

        response.raise_for_status()

    except requests.exceptions.Timeout as exc:
        raise LLMRequestError(
            f"LLM 请求超时：{exc}"
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise LLMRequestError(
            f"LLM HTTP 请求失败：{exc}"
        ) from exc

    try:
        data = response.json()

    except ValueError as exc:
        raise LLMRequestError(
            "LLM 返回的内容不是合法 JSON"
        ) from exc

    if not isinstance(data, dict):
        raise LLMRequestError(
            "LLM 响应格式错误：响应必须是 JSON 对象"
        )

    message = data.get("message")

    if not isinstance(message, dict):
        raise LLMRequestError(
            "LLM 响应格式错误：缺少有效的 message 对象"
        )

    content = message.get("content")

    if not isinstance(content, str) or not content.strip():
        raise LLMRequestError(
            "LLM 响应格式错误：message.content 为空或不是字符串"
        )

    return data
