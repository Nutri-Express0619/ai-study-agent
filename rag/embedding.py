
import requests

from config import (
    BASE_URL,
    LLM_CONNECT_TIMEOUT,
    LLM_READ_TIMEOUT,
)


embedding_model = "nomic-embed-text"


def get_embedding(text):
    """
    调用 Ollama Embedding API 生成文本向量。

    Raises:
        ValueError: 输入文本无效或响应数据不符合预期。
        RuntimeError: HTTP 请求或网络异常。
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Embedding 输入文本不能为空")

    try:
        response = requests.post(
            f"{BASE_URL}/api/embeddings",
            json={
                "model": embedding_model,
                "prompt": text
            },
            timeout=(
                LLM_CONNECT_TIMEOUT,
                LLM_READ_TIMEOUT
            )
        )

        response.raise_for_status()

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Ollama Embedding 请求失败: {exc}"
        ) from exc

    try:
        data = response.json()

    except ValueError as exc:
        raise ValueError(
            "Ollama Embedding 返回了无效 JSON"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            "Ollama Embedding 响应必须是 JSON 对象"
        )

    embedding = data.get("embedding")

    if (
        not isinstance(embedding, list)
        or not embedding
    ):
        raise ValueError(
            "Ollama Embedding 响应缺少有效的 embedding 列表"
        )

    return embedding
