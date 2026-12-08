import json
import os
from pathlib import Path
from unittest import mock

import guards
import run_decision
import task

from synalinks.src import testing

KEY = {"OPENROUTER_API_KEY": "test-key"}
COST_PER_CALL = 0.01
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
ANSWER = json.dumps({"thinking": "Large and irregular nuclei.", "choice": "malignant"})


class Response(dict):
    """A scripted response that carries the cost litellm computes for a real one."""

    _hidden_params = {"response_cost": COST_PER_CALL}


class RunDecisionTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        # Nothing spent outside the temporary results folder.
        for name, value in (("EARLIER", ()), ("OUTSIDE_USD", 0.0)):
            patch = mock.patch.object(guards, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    async def _refused(self, pattern, environ, results):
        """Check that `main` stops with `pattern` and asks nothing."""
        with (
            mock.patch.dict(os.environ, environ, clear=True),
            mock.patch.object(run_decision.task, "predict") as predict,
            self.assertRaisesRegex(SystemExit, pattern),
        ):
            await run_decision.main("openrouter/test", 1.0, 3.0, results)
        predict.assert_not_called()

    async def test_a_run_over_the_cap_is_refused_before_any_call(self):
        results = Path(self.get_temp_dir())
        (results / "rlm_b25_n64_s0.json").write_text(json.dumps({"cost": 2.5}))

        await self._refused("exceeds the \\$3.00 cap", KEY, results)

    async def test_a_run_without_an_api_key_is_refused_before_any_call(self):
        await self._refused("OPENROUTER_API_KEY", {}, Path(self.get_temp_dir()))

    async def test_a_result_is_never_overwritten(self):
        results = Path(self.get_temp_dir())
        (results / "decision.json").write_text(json.dumps({"cost": 0.1}))

        await self._refused("decision.json exists", KEY, results)

    async def test_a_run_whose_language_model_never_answers_writes_nothing(self):
        results = Path(self.get_temp_dir())
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch.object(
                run_decision.task,
                "predict",
                mock.AsyncMock(return_value=(["malignant"] * 200, [0.1] * 200)),
            ),
            self.assertRaisesRegex(SystemExit, "No language model call succeeded"),
        ):
            await run_decision.main("openrouter/test", 1.0, 30.0, results)

        self.assertEqual(list(results.rglob("*.json")), [])

    async def test_a_run_asks_the_decision_about_each_test_row_and_writes_its_result(
        self,
    ):
        results = Path(self.get_temp_dir())
        prompts = []

        def answer(**kwargs):
            prompts.append(json.dumps(kwargs["messages"]))
            return Response(
                {"choices": [{"message": {"content": ANSWER}}], "usage": USAGE}
            )

        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=answer),
        ):
            await run_decision.main("openrouter/test", 1.0, 30.0, results)

        # 200 rows, one call each. It said "malignant" every time: 75 of them are.
        self.assertEqual(len(prompts), 200)
        result = json.loads((results / "decision.json").read_text())
        self.assertEqual(
            set(result),
            {"test_accuracy", "test_balanced_accuracy", "failed_predictions"}
            | {"seconds_per_prediction", "wall_seconds", "model"}
            | {"prompt_tokens", "completion_tokens", "total_tokens"}
            | {"cost", "cost_per_1000"},
        )
        self.assertEqual(result["test_accuracy"], 75 / 200)
        self.assertEqual(result["test_balanced_accuracy"], 0.5)
        self.assertEqual(result["failed_predictions"], 0)
        self.assertGreater(result["seconds_per_prediction"], 0)
        self.assertEqual(result["model"], "openrouter/test")
        self.assertEqual(result["prompt_tokens"], 200 * 10)
        self.assertAlmostEqual(result["cost"], 200 * COST_PER_CALL)
        self.assertAlmostEqual(result["cost_per_1000"], 1000 * COST_PER_CALL)
        # It reads the question and the descriptions that the agent reads.
        self.assertIn(task.QUESTION, prompts[0])
        self.assertIn(
            task.Features.get_schema()["properties"]["area_mean"]["description"],
            prompts[0],
        )
