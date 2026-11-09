
from unittest.mock import patch
import unittest

from agent.graph import graph


def make_initial_state():
    """构造 Graph 集成测试的初始状态。"""
    return {
        "question": "查询知识库并总结 RAG 的工作原理",
        "thought": "",
        "action": {},
        "observation": None,
        "answer": None,
        "source": None,
        "has_error": False,
        "error": None,
        "error_stage": None,
        "retry_count": 0,
        "tool_history": [],
        "chat_history": [],
        "long_memory": {},
        "remember": False,
        "new_memory": None,
        "memory_source": None,
        "memory_saved": False,
        "memory_used": False,
        "plan": [],
        "current_plan_step": 1,
        "current_task": None,
        "plan_step_completed": False,
        "plan_step_retry_count": 0,
        "plan_step_feedback": None,
        "plan_completed": False,
        "plan_failed": False,
        "plan_results": [],
        "step": 0,
    }


class TestPlannerGraphIntegration(unittest.TestCase):

    def setUp(self):
        self.config = {
            "configurable": {
                "thread_id": "test_planner_graph"
            }
        }

    @patch("agent.nodes.get_user_memory", return_value={})
    @patch("agent.nodes.extract_memory", return_value=None)
    @patch("agent.nodes.judge_plan_step")
    @patch("agent.nodes.execute")
    @patch("agent.nodes.think")
    @patch("agent.nodes.plan_task", return_value={
        "goal": "查询并总结 RAG",
        "plan": [
            {
                "step": 1,
                "task": "查询知识库中的 RAG 资料"
            },
            {
                "step": 2,
                "task": "总结 RAG 的工作原理"
            }
        ]
    })
    def test_failed_judgment_retries_current_step(
        self,
        mock_plan_task,
        mock_think,
        mock_execute,
        mock_judge,
        mock_extract,
        mock_memory
    ):
        """第一次验收失败，重新执行当前步骤，验收通过后推进。"""

        mock_think.side_effect = [
            {
                "action": "rag",
                "reason": "重新执行当前步骤"
            },
            {
                "action": "rag",
                "reason": "继续当前步骤"
            },
            {
                "action": "final",
                "reason": "测试结束，不执行第二步"
            }
        ]

        mock_execute.side_effect = [
            {
                "observation": {
                    "answer": "第一次检索结果不足"
                },
                "answer": "第一次执行",
                "source": "rag",
                "has_error": False
            },
            {
                "observation": {
                    "answer": "重新检索后获得有效资料"
                },
                "answer": "第二次执行成功",
                "source": "rag",
                "has_error": False
            }
        ]

        mock_judge.side_effect = [False, True]

        result = graph.invoke(
            make_initial_state(),
            self.config
        )

        self.assertEqual(mock_execute.call_count, 2)
        self.assertEqual(mock_judge.call_count, 2)

        self.assertEqual(result["current_plan_step"], 2)
        self.assertEqual(
            result["current_task"],
            "总结 RAG 的工作原理"
        )

        self.assertEqual(len(result["plan_results"]), 1)
        self.assertEqual(
            result["plan_results"][0]["observation"]["answer"],
            "重新检索后获得有效资料"
        )

        self.assertFalse(result.get("plan_failed", False))

    @patch("agent.nodes.get_user_memory", return_value={})
    @patch("agent.nodes.extract_memory", return_value=None)
    @patch("agent.nodes.judge_plan_step", return_value=False)
    @patch("agent.nodes.execute")
    @patch("agent.nodes.think")
    @patch("agent.nodes.plan_task", return_value={
        "goal": "查询并总结 RAG",
        "plan": [
            {
                "step": 1,
                "task": "查询知识库中的 RAG 资料"
            },
            {
                "step": 2,
                "task": "总结 RAG 的工作原理"
            }
        ]
    })
    def test_judgment_retry_exhaustion_stops_graph(
        self,
        mock_plan_task,
        mock_think,
        mock_execute,
        mock_judge,
        mock_extract,
        mock_memory
    ):
        """连续三轮验收失败后，计划应终止。"""

        mock_think.return_value = {
            "action": "rag",
            "reason": "尝试执行当前步骤"
        }

        mock_execute.return_value = {
            "observation": {
                "answer": "执行结果仍然不满足要求"
            },
            "answer": "执行完成",
            "source": "rag",
            "has_error": False
        }

        result = graph.invoke(
            make_initial_state(),
            self.config
        )

        self.assertEqual(mock_execute.call_count, 3)
        self.assertEqual(mock_judge.call_count, 3)

        self.assertTrue(result.get("plan_failed", False))
        self.assertIsNone(result.get("current_task"))

        self.assertEqual(result["current_plan_step"], 1)

    @patch("agent.nodes.get_user_memory", return_value={})
    @patch("agent.nodes.extract_memory", return_value=None)
    @patch("agent.nodes.judge_plan_step", return_value=True)
    @patch("agent.nodes.execute")
    @patch("agent.nodes.think")
    @patch("agent.nodes.plan_task", return_value={
        "goal": "查询并总结 RAG",
        "plan": [
            {
                "step": 1,
                "task": "查询知识库中的 RAG 资料"
            },
            {
                "step": 2,
                "task": "总结 RAG 的工作原理"
            }
        ]
    })
    def test_successful_judgment_advances_plan(
        self,
        mock_plan_task,
        mock_think,
        mock_execute,
        mock_judge,
        mock_extract,
        mock_memory
    ):
        """第一步验收通过后，Graph 应进入下一步骤。"""

        mock_think.side_effect = [
            {
                "action": "rag",
                "reason": "执行知识库检索"
            },
            {
                "action": "final",
                "reason": "测试结束，不执行第二步"
            }
        ]

        mock_execute.return_value = {
            "observation": {
                "answer": "成功检索到 RAG 相关资料"
            },
            "answer": "检索成功",
            "source": "rag",
            "has_error": False
        }

        result = graph.invoke(
            make_initial_state(),
            self.config
        )

        self.assertEqual(mock_execute.call_count, 1)
        self.assertEqual(mock_judge.call_count, 1)

        self.assertEqual(result["current_plan_step"], 2)
        self.assertEqual(
            result["current_task"],
            "总结 RAG 的工作原理"
        )

        self.assertEqual(len(result["plan_results"]), 1)
        self.assertFalse(result.get("plan_failed", False))

    @patch("agent.nodes.get_user_memory", return_value={})
    @patch("agent.nodes.extract_memory", return_value=None)
    @patch("agent.nodes.judge_plan_step")
    @patch("agent.nodes.execute")
    @patch("agent.nodes.think")
    @patch("agent.nodes.plan_task", return_value={
        "goal": "查询、总结并复核 RAG",
        "plan": [
            {
                "step": 1,
                "task": "查询知识库中的 RAG 资料"
            },
            {
                "step": 2,
                "task": "总结 RAG 的工作原理"
            },
            {
                "step": 3,
                "task": "复核 RAG 总结"
            }
        ]
    })
    def test_previous_plan_results_are_preserved(
        self,
        mock_plan_task,
        mock_think,
        mock_execute,
        mock_judge,
        mock_extract,
        mock_memory
    ):
        """
        第一步通过后，第二步失败并重试。
        验证第二步重试不会覆盖第一步的结果。
        """

        mock_think.side_effect = [
            {
                "action": "rag",
                "reason": "执行第一步"
            },
            {
                "action": "rag",
                "reason": "执行第二步"
            },
            {
                "action": "rag",
                "reason": "重新执行第二步"
            },
            {
                "action": "final",
                "reason": "测试结束，不执行第三步"
            }
        ]

        mock_execute.side_effect = [
            {
                "observation": {
                    "answer": "第一步检索到了有效的 RAG 资料"
                },
                "answer": "第一步成功",
                "source": "rag",
                "has_error": False
            },
            {
                "observation": {
                    "answer": "第二步第一次执行结果不足"
                },
                "answer": "第二步第一次失败",
                "source": "rag",
                "has_error": False
            },
            {
                "observation": {
                    "answer": "第二步重新执行后获得有效总结"
                },
                "answer": "第二步重试成功",
                "source": "rag",
                "has_error": False
            }
        ]

        mock_judge.side_effect = [True, False, True]

        result = graph.invoke(
            make_initial_state(),
            self.config
        )

        self.assertEqual(mock_plan_task.call_count, 1)
        self.assertEqual(mock_execute.call_count, 3)
        self.assertEqual(mock_judge.call_count, 3)

        self.assertEqual(len(result["plan_results"]), 2)

        # 第一步结果必须保留
        self.assertEqual(
            result["plan_results"][0]["step"],
            1
        )

        self.assertEqual(
            result["plan_results"][0]["observation"]["answer"],
            "第一步检索到了有效的 RAG 资料"
        )

        # 第二步最终保存的是重试成功的结果
        self.assertEqual(
            result["plan_results"][1]["step"],
            2
        )

        self.assertEqual(
            result["plan_results"][1]["observation"]["answer"],
            "第二步重新执行后获得有效总结"
        )

        # 第二步通过后，推进到第三步
        self.assertEqual(result["current_plan_step"], 3)

        self.assertEqual(
            result["current_task"],
            "复核 RAG 总结"
        )

        self.assertFalse(result.get("plan_failed", False))


if __name__ == "__main__":
    unittest.main()
