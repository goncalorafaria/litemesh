from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from litemesh import Agent


class AgentTests(TestCase):
    def test_first_outcome_survives_late_model_completion(self):
        agent = Agent("worker", starting_messages=[])
        self.assertTrue(agent.is_running())
        agent.attach_trace(
            SimpleNamespace(num_output_tokens=17, stop_condition="context_length")
        )
        agent.finish("team_submitted")
        agent.update_from_trace(terminated=True)
        agent.submit("too late")
        self.assertFalse(agent.is_running())
        self.assertTrue(agent.team_submitted())
        self.assertFalse(agent.report()["submitted"])
        self.assertIsNone(agent.summary)
        self.assertEqual(agent.output_tokens, 17)

    def test_submission_preserves_summary(self):
        agent = Agent("worker", starting_messages=[])
        agent.submit("done")
        agent.finish("cancelled")
        self.assertTrue(agent.report()["submitted"])
        self.assertEqual(agent.summary, "done")

    def test_timing_and_call_counts_are_independent(self):
        agent = Agent("worker", starting_messages=[])
        with patch(
            "litemesh.agent.time.monotonic", side_effect=[1, 3, 4, 4.5, 5, 6]
        ):
            with agent.time_model_call():
                agent.start_turn()
            with agent.time_tool_call():
                agent.count_tool_call()
            with agent.time_model_call():
                agent.start_turn()
        self.assertEqual(agent.turns, 2)
        self.assertEqual(agent.tool_calls, 1)
        self.assertEqual(
            agent.latency,
            {
                "model_calls": 2,
                "model_segment_seconds": 3,
                "tool_execution_seconds": 0.5,
            },
        )

    def test_interrupted_call_does_not_count_as_completed(self):
        agent = Agent("worker", starting_messages=[])
        with self.assertRaises(TimeoutError), agent.time_model_call():
            agent.start_turn()
            raise TimeoutError()
        self.assertEqual(agent.turns, 1)
        self.assertEqual(agent.latency["model_calls"], 0)
