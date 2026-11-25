"""
RAG 统一检索服务层。

负责向上层业务模块提供统一的知识库检索入口。
底层检索逻辑由 rag.retriever 负责。
"""

from rag.retriever import search


def retrieve_knowledge(query, top_k=5):
    """
    统一的知识库检索入口。

    Args:
        query: 用户的检索问题
        top_k: 返回的检索结果数量

    Returns:
        dict: 结构化检索结果

    检索结果结构由 rag.retriever.search() 统一维护。
    """

    return search(
        query=query,
        top_k=top_k
    )
