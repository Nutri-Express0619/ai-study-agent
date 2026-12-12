import unittest
from unittest.mock import patch

from rag.retriever import search


class RagRetrieverTest(unittest.TestCase):

    @patch("rag.retriever.collection")
    @patch("rag.retriever.get_embedding")
    @patch("rag.retriever.rerank")
    def test_search_returns_results_with_positive_scores(
        self,
        mock_rerank,
        mock_embedding,
        mock_collection,
    ):
        mock_embedding.return_value = [0.1, 0.2]

        mock_collection.query.return_value = {
            "documents": [["Python 是一种编程语言。", "RAG 是检索增强生成。"]],
            "metadatas": [[
                {"source": "python.pdf", "page": 1},
                {"source": "rag.pdf", "page": 2},
            ]],
            "distances": [[0.1, 0.2]],
        }

        mock_rerank.return_value = [
            {"index": 0, "score": 2.5},
            {"index": 1, "score": 1.5},
        ]

        result = search("Python 是什么？", top_k=5)

        self.assertEqual(result["total"], 2)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(
            result["results"][0]["content"],
            "Python 是一种编程语言。",
        )

    @patch("rag.retriever.collection")
    @patch("rag.retriever.get_embedding")
    @patch("rag.retriever.rerank")
    def test_search_handles_negative_reranker_scores(
        self,
        mock_rerank,
        mock_embedding,
        mock_collection,
    ):
        mock_embedding.return_value = [0.1, 0.2]

        mock_collection.query.return_value = {
            "documents": [["Python 是一种编程语言。", "RAG 是检索增强生成。"]],
            "metadatas": [[{}, {}]],
            "distances": [[0.1, 0.2]],
        }

        mock_rerank.return_value = [
            {"index": 0, "score": -3.0},
            {"index": 1, "score": -5.0},
        ]

        result = search("Python 是什么？", top_k=5)

        self.assertGreater(
            result["total"],
            0,
            "负数 Reranker 分数不应在未经验证时全部被过滤。",
        )

    @patch("rag.retriever.collection")
    @patch("rag.retriever.get_embedding")
    def test_search_returns_empty_when_vector_search_finds_nothing(
        self,
        mock_embedding,
        mock_collection,
    ):
        mock_embedding.return_value = [0.1, 0.2]

        mock_collection.query.return_value = {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

        result = search("不存在的内容", top_k=5)

        self.assertEqual(result["total"], 0)
        self.assertEqual(result["results"], [])


if __name__ == "__main__":
    unittest.main()
