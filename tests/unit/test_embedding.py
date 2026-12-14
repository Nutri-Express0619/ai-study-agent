
import unittest
from unittest.mock import Mock, patch

import requests

from rag.embedding import get_embedding


class EmbeddingTest(unittest.TestCase):

    @patch("rag.embedding.requests.post")
    def test_get_embedding_success(self, mock_post):
        mock_response = Mock()
        mock_response.json.return_value = {
            "embedding": [0.1, 0.2, 0.3]
        }
        mock_post.return_value = mock_response

        result = get_embedding("测试文本")

        self.assertEqual(result, [0.1, 0.2, 0.3])
        mock_post.assert_called_once()

        kwargs = mock_post.call_args.kwargs
        self.assertIn("timeout", kwargs)
        self.assertEqual(kwargs["json"]["prompt"], "测试文本")

    @patch("rag.embedding.requests.post")
    def test_get_embedding_request_timeout(self, mock_post):
        mock_post.side_effect = requests.Timeout("请求超时")

        with self.assertRaises(RuntimeError):
            get_embedding("测试文本")

    @patch("rag.embedding.requests.post")
    def test_get_embedding_http_error(self, mock_post):
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = (
            requests.HTTPError("HTTP 500")
        )
        mock_post.return_value = mock_response

        with self.assertRaises(RuntimeError):
            get_embedding("测试文本")

    @patch("rag.embedding.requests.post")
    def test_get_embedding_invalid_json(self, mock_post):
        mock_response = Mock()
        mock_response.json.side_effect = ValueError("无效 JSON")
        mock_post.return_value = mock_response

        with self.assertRaises(ValueError):
            get_embedding("测试文本")

    @patch("rag.embedding.requests.post")
    def test_get_embedding_missing_embedding(self, mock_post):
        mock_response = Mock()
        mock_response.json.return_value = {
            "model": "nomic-embed-text"
        }
        mock_post.return_value = mock_response

        with self.assertRaises(ValueError):
            get_embedding("测试文本")

    def test_get_embedding_empty_input(self):
        with self.assertRaises(ValueError):
            get_embedding("   ")


if __name__ == "__main__":
    unittest.main()
