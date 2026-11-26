import unittest

from agent.brain import build_explicit_local_tool_action
from agent.graph import graph
from agent.memory_extractor import (
    _extract_direct_memories,
    _extract_question_memories,
)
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


if __name__ == "__main__":
    unittest.main()
