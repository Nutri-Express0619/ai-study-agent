import pytest
import requests

from unittest.mock import Mock, patch

from llm import call_llm, LLMRequestError


MESSAGES = [
    {"role": "user", "content": "你好"}
]


def create_response(data):
    """创建模拟的 Ollama HTTP 响应。"""
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = data
    return response


def test_request_timeout():
    """测试请求超时。"""
    with patch(
        "llm.requests.post",
        side_effect=requests.exceptions.Timeout("模拟超时"),
    ):
        with pytest.raises(LLMRequestError, match="请求超时"):
            call_llm(MESSAGES)


def test_http_error():
    """测试 HTTP 请求失败。"""
    response = Mock()
    response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError("模拟 HTTP 500")
    )

    with patch("llm.requests.post", return_value=response):
        with pytest.raises(LLMRequestError, match="HTTP 请求失败"):
            call_llm(MESSAGES)


def test_invalid_json():
    """测试非法 JSON。"""
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.side_effect = ValueError("模拟 JSON 错误")

    with patch("llm.requests.post", return_value=response):
        with pytest.raises(LLMRequestError, match="合法 JSON"):
            call_llm(MESSAGES)


def test_missing_message():
    """测试响应缺少 message。"""
    response = create_response({})

    with patch("llm.requests.post", return_value=response):
        with pytest.raises(LLMRequestError, match="message"):
            call_llm(MESSAGES)


def test_empty_content():
    """测试 content 为空。"""
    response = create_response({
        "message": {
            "role": "assistant",
            "content": "",
        }
    })

    with patch("llm.requests.post", return_value=response):
        with pytest.raises(LLMRequestError, match="content"):
            call_llm(MESSAGES)


def test_normal_response():
    """测试正常响应。"""
    expected_data = {
        "message": {
            "role": "assistant",
            "content": "你好，我是 AI Study Agent",
        },
        "done": True,
    }

    response = create_response(expected_data)

    with patch("llm.requests.post", return_value=response):
        result = call_llm(MESSAGES)

    assert result == expected_data
    assert result["message"]["content"] == "你好，我是 AI Study Agent"


def test_empty_content_with_tool_calls():
    """测试 content 为空但存在 tool_calls。"""
    response = create_response({
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "北京"},
                    }
                }
            ],
        },
        "done": False,
    })

    with patch("llm.requests.post", return_value=response):
        with pytest.raises(LLMRequestError, match="content"):
            call_llm(MESSAGES)