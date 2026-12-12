from rag.embedding import get_embedding
from rag.vectorstore import collection
from rag.reranker import rerank
from agent.logger import log


# 向量初步召回数量
RETRIEVAL_CANDIDATE_K = 20


def search(query, top_k=5):
    """
    先通过向量检索召回候选文档，
    再通过 Reranker 重新排序，
    最后返回排序靠前的 Top-K 文档。
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("检索问题不能为空")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k 必须是正整数")

    # 1. 问题向量化
    query_embedding = get_embedding(query)

    # 2. 向量初步召回
    candidate_k = max(RETRIEVAL_CANDIDATE_K, top_k)

    raw_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"]
    )

    documents = (raw_results.get("documents") or [[]])[0] or []
    metadatas = (raw_results.get("metadatas") or [[]])[0] or []
    distances = (raw_results.get("distances") or [[]])[0] or []

    if not documents:
        response = {
            "query": query,
            "results": [],
            "total": 0
        }

        log("RAG检索问题", query)
        log("RAG结构化检索结果", response)

        return response

    # 3. Reranker 重排序
    rerank_results = rerank(
        query=query,
        documents=documents
    )

    # 4. 按 Reranker 分数从高到低排序
    ranked_results = sorted(
        rerank_results,
        key=lambda item: item["score"],
        reverse=True
    )

    log(
        "Reranker排序结果",
        {
            "原始候选数量": len(rerank_results),
            "最终返回数量": min(len(ranked_results), top_k),
            "最高分": (
                ranked_results[0]["score"]
                if ranked_results
                else None
            ),
            "最低分": (
                ranked_results[-1]["score"]
                if ranked_results
                else None
            )
        }
    )

    # 5. 整理最终结果
    structured_results = []

    for item in ranked_results[:top_k]:

        index = item["index"]

        if not isinstance(index, int) or not 0 <= index < len(documents):
            continue

        metadata = (
            metadatas[index]
            if index < len(metadatas) and metadatas[index]
            else {}
        )

        distance = (
            distances[index]
            if index < len(distances)
            else None
        )

        structured_results.append({
            "rank": len(structured_results) + 1,
            "content": documents[index],
            "source": metadata.get("source"),
            "page": metadata.get("page"),
            "distance": (
                float(distance)
                if distance is not None
                else None
            ),
            "rerank_score": float(item["score"])
        })

    # 6. 统一返回结构
    response = {
        "query": query,
        "results": structured_results,
        "total": len(structured_results)
    }

    log("RAG检索问题", query)
    log("RAG结构化检索结果", response)

    return response


if __name__ == "__main__":
    question = input("请输入问题：")

    result = search(question)

    log("测试检索结果", result)