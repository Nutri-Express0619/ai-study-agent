
import os

from FlagEmbedding import FlagReranker


# Reranker 模型路径，支持通过环境变量配置
RERANKER_MODEL_PATH = os.getenv(
    "RERANKER_MODEL_PATH",
    ""
).strip()

# 运行设备：
# 本机默认使用 GPU，Docker 可以通过环境变量指定 CPU
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cuda").strip().lower()

# 全局模型实例，避免每次检索都重新加载模型
_reranker = None


def get_reranker():
    """
    获取 Reranker 模型实例。

    首次调用时加载模型，后续调用复用实例。
    根据运行设备自动选择精度。
    """
    global _reranker

    if _reranker is None:
        # 检查模型路径是否配置
        if not RERANKER_MODEL_PATH:
            raise RuntimeError(
                "未配置 RERANKER_MODEL_PATH，请在 .env 中设置 Reranker 模型目录"
            )

        # 检查运行设备
        if RERANKER_DEVICE != "cpu" and not RERANKER_DEVICE.startswith("cuda"):
            raise ValueError(
                f"不支持的 Reranker 设备：{RERANKER_DEVICE}"
            )

        use_fp16 = RERANKER_DEVICE.startswith("cuda")

        # 加载模型
        _reranker = FlagReranker(
            RERANKER_MODEL_PATH,
            use_fp16=use_fp16,
            devices=RERANKER_DEVICE
        )

    return _reranker


def rerank(query, documents):
    """
    根据问题与文档的相关性重新排序。

    参数：
        query: 用户问题
        documents: 文档列表，每个元素为字符串

    返回：
        按相关性从高到低排列的结果：
        [
            {
                "index": 原始文档索引,
                "score": 相关性分数
            }
        ]
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Reranker 查询问题不能为空")

    if not isinstance(documents, list):
        raise TypeError("documents 必须是列表")

    if not documents:
        return []

    if not all(isinstance(doc, str) for doc in documents):
        raise TypeError("documents 中的每个元素都必须是字符串")

    model = get_reranker()

    pairs = [
        [query, document]
        for document in documents
    ]

    scores = model.compute_score(pairs)

    if not isinstance(scores, list):
        scores = [scores]

    results = [
        {
            "index": index,
            "score": float(score)
        }
        for index, score in enumerate(scores)
    ]

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results
