import unittest

from agent.brain import build_explicit_local_tool_action
from agent.graph import graph
from agent.memory_extractor import (
    _extract_direct_memories,
    _extract_question_memories,
)
from agent.nodes import sanitize_answer_urls
class Stage3FixesTest(unittest.TestCase):
    def test_extract_question_memories(self):
        operations = _extract_question_memories(
            "请记住：我叫小林，是一名后端工程师，我的学习目标是掌握 RAG。"
        )

        values = {item["key"]: item["value"] for item in operations}

        self.assertEqual(values["name"], "小林")
        self.assertEqual(values["major"], "后端工程师")
        self.assertEqual(values["learning_goal"], "掌握 RAG")

    def test_extract_direct_memories(self):
        operations = _extract_direct_memories(
            {
                "remember": True,
                "memory_action": "add",
                "major": "后端工程师",
                "learning_goal": "掌握 RAG",
            },
            "请记住：我叫小林，是一名后端工程师，我的学习目标是掌握 RAG。",
        )

        keys = {item["key"] for item in operations}

        self.assertIn("name", keys)
        self.assertIn("major", keys)
        self.assertIn("learning_goal", keys)

    def test_calculator_tool_action(self):
        action = build_explicit_local_tool_action(
            "必须调用 calculator 工具，参数 a=12，b=30，然后告诉我计算结果。"
        )

        self.assertIsNotNone(action)
        self.assertEqual(action["action"], "tool")
        self.assertEqual(action["tool"], "calculator")
        self.assertEqual(action["args"], {"a": 12, "b": 30})

    def test_error_handler_has_outgoing_edges(self):
        outgoing = [
            edge
            for edge in graph.get_graph().edges
            if edge.source == "error_handler"
        ]

        self.assertTrue(outgoing)

    def test_sanitize_keeps_evidence_url(self):
        state = {
            "web_evidence": [
                {"url": "https://example.com/rag"}
            ]
        }

        answer = "参考[资料](https://example.com/rag)。"

        self.assertEqual(
            sanitize_answer_urls(answer, state),
            answer,
        )

    def test_sanitize_removes_fake_url_and_keeps_label(self):
        state = {
            "web_evidence": [
                {"url": "https://example.com/rag"}
            ]
        }

        answer = (
            "参考[资料](https://example.com/rag)，"
            "另见[假来源](https://qianwen.ai)。"
        )

        sanitized = sanitize_answer_urls(answer, state)

        self.assertIn("https://example.com/rag", sanitized)
        self.assertNotIn("qianwen.ai", sanitized)
        self.assertIn("假来源", sanitized)

    def test_sanitize_removes_bare_fake_url(self):
        answer = "结果正确。来源：https://fake.example.com"

        sanitized = sanitize_answer_urls(answer, {})

        self.assertNotIn("https://fake.example.com", sanitized)
        self.assertIn("结果正确", sanitized)

    def test_sanitize_keeps_code_block(self):
        answer = "```text\nhttps://fake.example.com\n```"

        self.assertEqual(
            sanitize_answer_urls(answer, {}),
            answer,
        )


if __name__ == "__main__":
    unittest.main()
