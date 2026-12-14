
import unittest
from unittest.mock import patch

from agent.executor import execute


class ExecutorWebSearchTest(unittest.TestCase):

    @patch(
        "agent.executor.call_mcp_tool",
        return_value="这不是合法的 JSON",
    )
    def test_invalid_web_search_json_returns_error(
        self,
        mock_call_mcp_tool,
    ):
        state = {
            "action": {
                "action": "mcp",
                "tool": "search_web",
                "args": {
                    "query": "测试查询"
                },
            },
            "question": "测试联网搜索异常",
            "tool_history": [],
            "web_search_count": 0,
            "web_evidence": [],
        }

        result = execute(state)

        mock_call_mcp_tool.assert_called_once_with(
            "search_web",
            {"query": "测试查询"},
        )

        self.assertTrue(result["has_error"])
        self.assertIn(
            "联网搜索结果解析失败",
            result["error"],
        )
        self.assertEqual(result["answer"], "")
        self.assertEqual(result["new_web_evidence"], [])
        self.assertEqual(result["web_evidence"], [])
        self.assertEqual(result["web_search_count"], 1)

        self.assertEqual(
            result["tool_history"][-1]["status"],
            "success",
        )
        self.assertIn(
            "processing_error",
            result["tool_history"][-1],
        )


if __name__ == "__main__":
    unittest.main()
