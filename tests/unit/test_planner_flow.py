import unittest
from unittest.mock import patch

from agent.nodes import (
    plan_progress_node,
    plan_step_judge_node,
)


def make_state(
    current_step=1,
    current_task="学习 Tool Calling",
    plan_step_completed=False,
    plan_completed=False,
    has_error=False,
):
    """构造 Planner 节点测试所需的状态。"""
    return {
        "question": "学习 AI Agent",

        "plan": [
            {"step": 1, "task": "学习 Tool Calling"},
            {"step": 2, "task": "学习 RAG"},
            {"step": 3, "task": "学习 LangGraph"},
        ],

        "current_plan_step": current_step,
        "current_task": current_task,

        "plan_step_completed": plan_step_completed,
        "plan_step_retry_count": 0,
        "plan_step_feedback": None,

        "plan_completed": plan_completed,
        "plan_failed": False,

        "has_error": has_error,
        "error": "模拟执行失败" if has_error else None,
        "error_stage": None,

        "retry_count": 0,

        "observation": {
            "observation": "测试执行结果",
            "answer": "测试回答"
        },
        "answer": "测试回答",
        "source": "test",

        "action": {"action": "tool"},

        "plan_results": [
            {
                "step": 0,
                "task": "之前已经完成的任务",
                "observation": "之前的有效结果"
            }
        ],
    }


class TestPlannerFlow(unittest.TestCase):

    # =====================
    # 计划推进测试
    # =====================

    def test_first_step_advances_to_second(self):
        """第一步完成后，应推进到第二步。"""
        state = make_state(
            current_step=1,
            plan_step_completed=True,
        )

        result = plan_progress_node(state)

        self.assertEqual(result["current_plan_step"], 2)
        self.assertEqual(result["current_task"], "学习 RAG")
        self.assertFalse(result["plan_step_completed"])
        self.assertFalse(result["plan_completed"])
        self.assertIsNone(result["observation"])
        self.assertEqual(result["action"], {})
        self.assertFalse(result["has_error"])
        self.assertIsNone(result["error"])
        self.assertEqual(result["retry_count"], 0)

        # 下一步骤开始时，步骤重试次数应重置
        self.assertEqual(result["plan_step_retry_count"], 0)

    def test_middle_step_advances_to_next(self):
        """中间步骤完成后，应推进到第三步。"""
        state = make_state(
            current_step=2,
            current_task="学习 RAG",
            plan_step_completed=True,
        )

        result = plan_progress_node(state)

        self.assertEqual(result["current_plan_step"], 3)
        self.assertEqual(result["current_task"], "学习 LangGraph")
        self.assertFalse(result["plan_completed"])

    def test_last_step_completes_plan(self):
        """最后一步完成后，应结束整个计划。"""
        state = make_state(
            current_step=3,
            current_task="学习 LangGraph",
            plan_step_completed=True,
        )

        result = plan_progress_node(state)

        self.assertEqual(result["current_plan_step"], 3)
        self.assertIsNone(result["current_task"])
        self.assertTrue(result["plan_step_completed"])
        self.assertTrue(result["plan_completed"])
        self.assertEqual(result["action"]["action"], "final")

    def test_incomplete_step_does_not_advance(self):
        """当前步骤未完成时，不应推进。"""
        state = make_state(
            current_step=1,
            plan_step_completed=False,
        )

        result = plan_progress_node(state)

        self.assertEqual(result, {})

    def test_empty_plan_does_not_advance(self):
        """没有计划时，不应推进。"""
        state = make_state()
        state["plan"] = []

        result = plan_progress_node(state)

        self.assertEqual(result, {})

    def test_missing_current_step_does_not_advance(self):
        """当前步骤编号不在计划中时，不应推进。"""
        state = make_state(
            current_step=99,
            plan_step_completed=True,
        )

        result = plan_progress_node(state)

        self.assertEqual(result, {})

    # =====================
    # 步骤验收测试
    # =====================

    @patch("agent.nodes.judge_plan_step")
    def test_step_judge_success(self, mock_judge):
        """验收通过后，应保存结果并清除旧反馈。"""
        mock_judge.return_value = True

        state = make_state()
        state["plan_step_feedback"] = "上次验收失败"

        result = plan_step_judge_node(state)

        self.assertTrue(result["plan_step_completed"])
        self.assertIsNone(result["plan_step_feedback"])

        self.assertEqual(len(result["plan_results"]), 2)
        self.assertEqual(result["plan_results"][-1]["step"], 1)
        self.assertEqual(
            result["plan_results"][-1]["task"],
            "学习 Tool Calling"
        )

        self.assertFalse(result["has_error"])
        self.assertIsNone(result["error"])

        mock_judge.assert_called_once_with(state)

    @patch("agent.nodes.judge_plan_step")
    def test_failed_execution_cannot_complete_step(self, mock_judge):
        """执行发生错误时，不应调用验收判断器。"""
        state = make_state(has_error=True)

        result = plan_step_judge_node(state)

        self.assertFalse(result["plan_step_completed"])
        mock_judge.assert_not_called()

    @patch("agent.nodes.judge_plan_step")
    def test_missing_task_cannot_complete_step(self, mock_judge):
        """没有当前任务时，不应判定完成。"""
        state = make_state(current_task=None)

        result = plan_step_judge_node(state)

        self.assertFalse(result["plan_step_completed"])
        mock_judge.assert_not_called()

    # =====================
    # 步骤重试测试
    # =====================

    @patch("agent.nodes.judge_plan_step")
    def test_failed_judgment_increments_retry_count(self, mock_judge):
        """第一次验收失败，应增加重试次数并保存反馈。"""
        mock_judge.return_value = False

        state = make_state()

        result = plan_step_judge_node(state)

        self.assertFalse(result["plan_step_completed"])
        self.assertEqual(result["plan_step_retry_count"], 1)

        self.assertFalse(result.get("plan_failed", False))

        # 必须保存验收失败反馈
        self.assertTrue(result["plan_step_feedback"])
        self.assertIn(
            "验收未通过",
            result["plan_step_feedback"]
        )

        # 必须清除本次失败结果
        self.assertIsNone(result["observation"])
        self.assertIsNone(result["answer"])
        self.assertIsNone(result["source"])
        self.assertIsNone(result["action"])

        # 不应覆盖之前已经完成的步骤结果
        self.assertNotIn("plan_results", result)

    @patch("agent.nodes.judge_plan_step")
    def test_second_failed_judgment_allows_last_retry(self, mock_judge):
        """第二次验收失败后，仍应允许最后一次重试。"""
        mock_judge.return_value = False

        state = make_state()
        state["plan_step_retry_count"] = 1

        result = plan_step_judge_node(state)

        self.assertFalse(result["plan_step_completed"])
        self.assertEqual(result["plan_step_retry_count"], 2)
        self.assertFalse(result.get("plan_failed", False))

        self.assertIsNone(result["observation"])
        self.assertIsNone(result["answer"])
        self.assertTrue(result["plan_step_feedback"])

    @patch("agent.nodes.judge_plan_step")
    def test_retry_exhaustion_marks_plan_failed(self, mock_judge):
        """第三次验收失败后，应终止计划。"""
        mock_judge.return_value = False

        state = make_state()
        state["plan_step_retry_count"] = 2

        result = plan_step_judge_node(state)

        self.assertFalse(result["plan_step_completed"])
        self.assertEqual(result["plan_step_retry_count"], 3)

        self.assertFalse(result["plan_completed"])
        self.assertTrue(result["plan_failed"])

        self.assertIsNone(result["current_task"])
        self.assertEqual(result["action"]["action"], "final")

        self.assertIn("计划未能完成", result["answer"])

    # =====================
    # 历史结果保护测试
    # =====================

    @patch("agent.nodes.judge_plan_step")
    def test_failed_judgment_does_not_overwrite_previous_results(
        self,
        mock_judge
    ):
        """当前步骤验收失败时，不应覆盖已完成步骤的结果。"""
        mock_judge.return_value = False

        state = make_state()

        previous_results = list(state["plan_results"])

        result = plan_step_judge_node(state)

        # 节点不返回 plan_results 更新，
        # LangGraph 合并 State 时会保留原来的 plan_results。
        self.assertNotIn("plan_results", result)

        self.assertEqual(
            state["plan_results"],
            previous_results
        )


class TestJudgePlanStepValidation(unittest.TestCase):

    def make_state(self, observation):
        return {
            "plan": [
                {"step": 1, "task": "学习 RAG"}
            ],
            "current_plan_step": 1,
            "current_task": "学习 RAG",
            "observation": observation,
            "has_error": False,
        }

    @patch("agent.brain.call_llm")
    def test_none_observation_rejected(self, mock_llm):
        """None 不能作为有效执行结果。"""
        from agent.brain import judge_plan_step

        result = judge_plan_step(self.make_state(None))

        self.assertFalse(result)
        mock_llm.assert_not_called()

    @patch("agent.brain.call_llm")
    def test_empty_string_rejected(self, mock_llm):
        """空字符串不能作为有效执行结果。"""
        from agent.brain import judge_plan_step

        result = judge_plan_step(self.make_state("   "))

        self.assertFalse(result)
        mock_llm.assert_not_called()

    @patch("agent.brain.call_llm")
    def test_empty_dict_rejected(self, mock_llm):
        """空字典不能作为有效执行结果。"""
        from agent.brain import judge_plan_step

        result = judge_plan_step(self.make_state({}))

        self.assertFalse(result)
        mock_llm.assert_not_called()

    @patch("agent.brain.call_llm")
    def test_empty_observation_and_answer_rejected(self, mock_llm):
        """内部内容全部为空的字典应被拒绝。"""
        from agent.brain import judge_plan_step

        result = judge_plan_step(
            self.make_state({
                "observation": "",
                "answer": None,
            })
        )

        self.assertFalse(result)
        mock_llm.assert_not_called()

    @patch("agent.brain.call_llm")
    def test_error_result_rejected(self, mock_llm):
        """明显的执行错误不应进入 LLM 验收。"""
        from agent.brain import judge_plan_step

        result = judge_plan_step(
            self.make_state(
                "Traceback (most recent call last): ModuleNotFoundError:"
            )
        )

        self.assertFalse(result)
        mock_llm.assert_not_called()

    @patch("agent.brain.call_llm")
    def test_valid_observation_calls_llm(self, mock_llm):
        """有效结果应交给 LLM 判断。"""
        from agent.brain import judge_plan_step

        mock_llm.return_value = {
            "message": {
                "content": '{"completed": true}'
            }
        }

        result = judge_plan_step(
            self.make_state({
                "observation": "检索到了 RAG 的定义和工作流程",
                "answer": "RAG 结合检索与生成"
            })
        )

        self.assertTrue(result)
        mock_llm.assert_called_once()

    @patch("agent.brain.call_llm")
    def test_invalid_json_rejected(self, mock_llm):
        """LLM 返回非法 JSON 时应拒绝通过。"""
        from agent.brain import judge_plan_step

        mock_llm.return_value = {
            "message": {
                "content": "这不是合法 JSON"
            }
        }

        result = judge_plan_step(
            self.make_state("有效的执行结果")
        )

        self.assertFalse(result)

    @patch("agent.brain.call_llm")
    def test_non_boolean_completed_rejected(self, mock_llm):
        """completed 不是布尔值时应拒绝通过。"""
        from agent.brain import judge_plan_step

        mock_llm.return_value = {
            "message": {
                "content": '{"completed": "true"}'
            }
        }

        result = judge_plan_step(
            self.make_state("有效的执行结果")
        )

        self.assertFalse(result)

if __name__ == "__main__":
    unittest.main(verbosity=2)