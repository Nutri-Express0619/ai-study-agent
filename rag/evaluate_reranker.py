
from rag.embedding import get_embedding
from rag.vectorstore import collection
from rag.reranker import rerank


# 向量检索候选数量
CANDIDATE_K = 20

# 测试问题
TEST_QUESTIONS = [
    "什么是 RAG？",
    "RAG 的离线建库阶段有哪些步骤？",
    "Embedding 在 RAG 中有什么作用？",
    "什么是 LangGraph Checkpoint？",
    "MCP Resource 和 Tool 有什么区别？",
]


def evaluate_question(query):
    """
    对比向量检索和 Reranker 重排序结果。
    """

    print("\n" + "=" * 80)
    print(f"测试问题：{query}")
    print("=" * 80)

    # 1. 向量检索
    query_embedding = get_embedding(query)

    raw_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=CANDIDATE_K,
        include=["documents", "metadatas", "distances"]
    )

    documents = (raw_results.get("documents") or [[]])[0] or []
    metadatas = (raw_results.get("metadatas") or [[]])[0] or []
    distances = (raw_results.get("distances") or [[]])[0] or []

    if not documents:
        print("向量检索没有找到任何文档。")
        return

    # 2. 展示向量检索原始排序
    print("\n【向量检索原始排序】")

    for index, document in enumerate(documents[:5]):
        metadata = metadatas[index] if index < len(metadatas) else {}
        distance = distances[index] if index < len(distances) else None

        print(f"\n排名：{index + 1}")
        print(f"来源：{metadata.get('source')}")
        print(f"页码：{metadata.get('page')}")
        print(f"距离：{distance}")
        print(f"内容：{document[:250]}")

    # 3. Reranker 重排序
    rerank_results = rerank(
        query=query,
        documents=documents
    )

    print("\n【Reranker 重排序结果】")

    for rank, item in enumerate(rerank_results[:5], start=1):
        index = item["index"]
        metadata = metadatas[index] if index < len(metadatas) else {}

        print(f"\n排名：{rank}")
        print(f"原始向量排名：{index + 1}")
        print(f"来源：{metadata.get('source')}")
        print(f"页码：{metadata.get('page')}")
        print(f"Reranker 分数：{item['score']:.4f}")
        print(f"内容：{documents[index][:250]}")


def main():
    print("开始 RAG + Reranker 效果评估")

    for query in TEST_QUESTIONS:
        evaluate_question(query)

    print("\n评估完成。")


if __name__ == "__main__":
    main()
