
import json
import time
import threading
from uuid import uuid4

import requests

from config import (
    BASE_URL,
    MODEL,
    LLM_CONNECT_TIMEOUT,
    LLM_READ_TIMEOUT,
)

from agent.logger import log


class LLMRequestError(Exception):
    """LLM 请求或响应异常。"""


# ============================
# LLM 请求并发监控
# ============================

_request_monitor_lock = threading.Lock()
_active_llm_requests = 0


def _start_request(request_type):
    """登记一次 LLM 请求，并返回请求 ID 和当前活动请求数。"""

    global _active_llm_requests

    request_id = uuid4().hex[:8]

    with _request_monitor_lock:
        _active_llm_requests += 1
        active_requests = _active_llm_requests

    log(
        "OLLAMA REQUEST MONITOR START",
        {
            "request_id": request_id,
            "request_type": request_type,
            "active_requests": active_requests,
            "model": MODEL,
        },
    )

    return request_id, active_requests


def _finish_request(request_id, request_type, request_start, status):
    """结束一次 LLM 请求，并记录剩余活动请求数。"""

    global _active_llm_requests

    elapsed = time.perf_counter() - request_start

    with _request_monitor_lock:
        _active_llm_requests = max(0, _active_llm_requests - 1)
        active_requests = _active_llm_requests

    log(
        "OLLAMA REQUEST MONITOR END",
        {
            "request_id": request_id,
            "request_type": request_type,
            "status": status,
            "elapsed_seconds": round(elapsed, 3),
            "active_requests": active_requests,
            "model": MODEL,
        },
    )


# ============================
# 普通非流式 LLM 请求
# ============================

def call_llm(messages, tools=None, format=None, num_predict=2048):
    """
    普通非流式 LLM 请求。

    format:
        None: 使用默认输出格式。
        "json": 启用 Ollama JSON Mode。
        dict: 使用 JSON Schema 约束输出。

    num_predict:
        最大生成 token 数量，默认 2048。
    """

    url = f"{BASE_URL}/api/chat"

    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "think": False,
        "options": {
            "num_ctx": 8192,
            "num_predict": num_predict,
        },
    }

    if format is not None:
        payload["format"] = format

    message_stats = {
        "message_count": len(messages),
        "total_chars": 0,
        "role_chars": {},
    }

    for item in messages:
        if not isinstance(item, dict):
            continue

        role = str(item.get("role", "unknown"))
        content = item.get("content", "")

        if not isinstance(content, str):
            content = str(content)

        message_stats["total_chars"] += len(content)
        message_stats["role_chars"][role] = (
            message_stats["role_chars"].get(role, 0)
            + len(content)
        )

    request_start = time.perf_counter()
    request_id, active_requests = _start_request("non_stream")

    status = "success"
    completed = False

    log(
        "OLLAMA NON-STREAM REQUEST START",
        {
            "request_id": request_id,
            "active_requests": active_requests,
            "model": MODEL,
            "input_stats": message_stats,
            "format": format,
            "num_ctx": 8192,
            "num_predict": num_predict,
        },
    )

    try:
        try:
            response = requests.post(
                url,
                json=payload,
                timeout=(LLM_CONNECT_TIMEOUT, LLM_READ_TIMEOUT),
            )
            response.raise_for_status()

        except requests.exceptions.Timeout as exc:
            status = "timeout"
            elapsed = time.perf_counter() - request_start

            log(
                "OLLAMA NON-STREAM TIMEOUT",
                {
                    "request_id": request_id,
                    "model": MODEL,
                    "elapsed_seconds": round(elapsed, 2),
                    "input_stats": message_stats,
                    "num_predict": num_predict,
                    "error": str(exc),
                },
            )

            raise LLMRequestError(
                f"LLM 请求超时：{exc}"
            ) from exc

        except requests.exceptions.RequestException as exc:
            status = "http_error"
            elapsed = time.perf_counter() - request_start

            log(
                "OLLAMA NON-STREAM HTTP ERROR",
                {
                    "request_id": request_id,
                    "model": MODEL,
                    "elapsed_seconds": round(elapsed, 2),
                    "input_stats": message_stats,
                    "num_predict": num_predict,
                    "error": str(exc),
                },
            )

            raise LLMRequestError(
                f"LLM HTTP 请求失败：{exc}"
            ) from exc

        elapsed = time.perf_counter() - request_start

        try:
            data = response.json()

        except ValueError as exc:
            status = "response_error"
            raise LLMRequestError(
                "LLM 返回的内容不是合法 JSON"
            ) from exc

        if not isinstance(data, dict):
            status = "response_error"
            raise LLMRequestError(
                "LLM 响应格式错误：响应必须是 JSON 对象"
            )

        message = data.get("message")

        if not isinstance(message, dict):
            status = "response_error"
            raise LLMRequestError(
                "LLM 响应格式错误：缺少有效的 message 对象"
            )

        content = message.get("content")

        if not isinstance(content, str) or not content.strip():
            status = "response_error"
            raise LLMRequestError(
                "LLM 响应格式错误：message.content 为空或不是字符串"
            )

        log(
            "OLLAMA NON-STREAM DIAGNOSTICS",
            {
                "request_id": request_id,
                "model": MODEL,
                "elapsed_seconds": round(elapsed, 2),
                "input_stats": message_stats,
                "content_chars": len(content),
                "done_reason": data.get("done_reason"),
                "eval_count": data.get("eval_count"),
                "prompt_eval_count": data.get("prompt_eval_count"),
                "total_duration": data.get("total_duration"),
                "eval_duration": data.get("eval_duration"),
                "num_predict": num_predict,
                "format": format,
            },
        )

        completed = True
        return data

    finally:
        if not completed and status == "success":
            status = "error"

        _finish_request(
            request_id,
            "non_stream",
            request_start,
            status,
        )


# ============================
# Ollama 流式 LLM 请求
# ============================

def stream_llm(messages, num_predict=2048, metadata_callback=None):
    """
    Ollama 流式 LLM 请求。

    记录：
    1. 首次收到响应数据的耗时。
    2. 首次收到有效文本的耗时。
    3. 内容块数量和总字符数。
    4. 内容块之间最大的时间间隔。
    5. Ollama 最终返回的 Token 和耗时统计。
    """

    url = f"{BASE_URL}/api/chat"

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "think": False,
        "options": {
            "num_ctx": 8192,
            "num_predict": num_predict,
        },
    }

    response = None

    request_start = time.perf_counter()
    request_id, active_requests = _start_request("stream")

    first_event_seconds = None
    first_content_seconds = None

    last_content_time = None
    max_inter_chunk_gap = 0.0

    total_chars = 0
    chunk_count = 0
    done_received = False

    final_metadata = {}

    error_type = None
    error_message = None

    log(
        "OLLAMA STREAM REQUEST START",
        {
            "request_id": request_id,
            "active_requests": active_requests,
            "model": MODEL,
            "message_count": len(messages),
            "total_chars": sum(
                len(str(item.get("content", "")))
                for item in messages
                if isinstance(item, dict)
            ),
            "num_ctx": 8192,
            "num_predict": num_predict,
            "read_timeout": LLM_READ_TIMEOUT,
        },
    )

    try:
        response = requests.post(
            url,
            json=payload,
            stream=True,
            timeout=(LLM_CONNECT_TIMEOUT, LLM_READ_TIMEOUT),
        )

        response.raise_for_status()

        for raw_line in response.iter_lines():
            if not raw_line:
                continue

            now = time.perf_counter()

            if first_event_seconds is None:
                first_event_seconds = round(
                    now - request_start, 3
                )

            try:
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8")
                else:
                    line = raw_line

                data = json.loads(line)

            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise LLMRequestError(
                    f"LLM 流式响应解析失败：{exc}"
                ) from exc

            if not isinstance(data, dict):
                raise LLMRequestError(
                    "LLM 流式响应格式错误：响应必须是 JSON 对象"
                )

            if data.get("error"):
                raise LLMRequestError(
                    f"Ollama 返回错误：{data['error']}"
                )

            message = data.get("message", {})

            if not isinstance(message, dict):
                raise LLMRequestError(
                    "LLM 流式响应格式错误：message 不是有效对象"
                )

            content = message.get("content", "")

            if content:
                if not isinstance(content, str):
                    raise LLMRequestError(
                        "LLM 流式响应格式错误：content 不是字符串"
                    )

                now = time.perf_counter()

                if first_content_seconds is None:
                    first_content_seconds = round(
                        now - request_start, 3
                    )

                if last_content_time is not None:
                    gap = now - last_content_time
                    max_inter_chunk_gap = max(
                        max_inter_chunk_gap,
                        gap,
                    )

                last_content_time = now

                chunk_count += 1
                total_chars += len(content)

                yield content

            if data.get("done", False):
                done_received = True

                final_metadata = {
                    "done_reason": data.get("done_reason"),
                    "eval_count": data.get("eval_count"),
                    "prompt_eval_count": data.get("prompt_eval_count"),
                    "total_duration": data.get("total_duration"),
                    "eval_duration": data.get("eval_duration"),
                }

                break

    except requests.exceptions.Timeout as exc:
        error_type = "timeout"
        error_message = str(exc)

        raise LLMRequestError(
            f"LLM 流式请求超时：{exc}"
        ) from exc

    except requests.exceptions.RequestException as exc:
        error_type = "http_error"
        error_message = str(exc)

        raise LLMRequestError(
            f"LLM 流式 HTTP 请求失败：{exc}"
        ) from exc

    except LLMRequestError as exc:
        error_type = "response_error"
        error_message = str(exc)
        raise

    finally:
        elapsed = time.perf_counter() - request_start

        if response is not None:
            response.close()

        if error_type is None and not done_received:
            status = "incomplete"
        elif error_type == "timeout":
            status = "timeout"
        elif error_type == "http_error":
            status = "http_error"
        elif error_type == "response_error":
            status = "response_error"
        else:
            status = "success"

        diagnostics = {
            "request_id": request_id,
            "model": MODEL,
            "elapsed_seconds": round(elapsed, 3),
            "first_event_seconds": first_event_seconds,
            "first_content_seconds": first_content_seconds,
            "max_inter_chunk_gap_seconds": round(
                max_inter_chunk_gap, 3
            ),
            "chunk_count": chunk_count,
            "total_chars": total_chars,
            "done_received": done_received,
            "error_type": error_type,
            "error": error_message,
            **final_metadata,
        }

        log("OLLAMA STREAM DIAGNOSTICS", diagnostics)

        _finish_request(
            request_id,
            "stream",
            request_start,
            status,
        )

        if metadata_callback is not None:
            try:
                metadata_callback({
                    **final_metadata,
                    "done_received": done_received,
                    "error_type": error_type,
                    "error": error_message,
                })
            except Exception as exc:
                log(
                    "OLLAMA STREAM METADATA CALLBACK ERROR",
                    str(exc),
                )
