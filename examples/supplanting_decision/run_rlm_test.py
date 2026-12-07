import json
import os
from pathlib import Path
from unittest import mock

import guards
import run_rlm

from synalinks.src import testing
from synalinks.src.optimizers.weight_space_programmer import COUNTERS

# Importing the helper also applies that module's skip guard: Keras, jax and scipy come
# with the optional `synalinks[neural]` extra.
from synalinks.src.optimizers.weight_space_programmer_test import scripted_agent

KEY = {"OPENROUTER_API_KEY": "test-key"}
SNIPPETS = [  # propose the starting network, evaluate it, submit it
    "c1 = propose(inputs['architecture'], inputs['weights'])['candidate_id']",
    "print(evaluate(c1))",
    "submit(result={'candidate_id': c1})",
]
COST_PER_CALL = 0.01
SCORES = {"test_accuracy": 0.5, "test_balanced_accuracy": 0.5}
NETWORK = {"architecture": "{}", "weights": []}


class Response(dict):
    """A scripted response that carries the cost litellm computes for a real one."""

    _hidden_params = {"response_cost": COST_PER_CALL}


class RunRlmTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        # Nothing spent outside the temporary results folder.
        for name, value in (("EARLIER", ()), ("OUTSIDE_USD", 0.0)):
            patch = mock.patch.object(guards, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    async def _refused(self, pattern, environ, results):
        """Check that `main` stops with `pattern` and trains nothing."""
        with (
            mock.patch.dict(os.environ, environ, clear=True),
            mock.patch.object(run_rlm.task, "run") as run,
            self.assertRaisesRegex(SystemExit, pattern),
        ):
            await run_rlm.main(25, 64, 0, "openrouter/test", 1.0, 3.0, results)
        run.assert_not_called()

    async def test_a_run_over_the_cap_is_refused_before_training(self):
        results = Path(self.get_temp_dir())
        (results / "decision.json").write_text(json.dumps({"cost": 2.5}))

        await self._refused("exceeds the \\$3.00 cap", KEY, results)

    async def test_a_run_without_an_api_key_is_refused_before_training(self):
        await self._refused("OPENROUTER_API_KEY", {}, Path(self.get_temp_dir()))

    async def test_a_result_is_never_overwritten(self):
        results = Path(self.get_temp_dir())
        (results / "rlm_b25_n64_s0.json").write_text(json.dumps({"cost": 0.1}))

        await self._refused("rlm_b25_n64_s0.json exists", KEY, results)

    async def test_a_trajectory_or_a_network_is_never_overwritten(self):
        for folder in ("trajectories", "networks"):
            with self.subTest(folder):
                results = Path(self.get_temp_dir())
                path = results / folder / "rlm_b25_n64_s0.json"
                path.parent.mkdir()
                path.write_text("[]")

                await self._refused("rlm_b25_n64_s0.json exists", KEY, results)

                self.assertEqual(path.read_text(), "[]")

    async def test_a_run_whose_language_model_never_answers_writes_nothing(self):
        results = Path(self.get_temp_dir())
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch.object(
                run_rlm.task, "run", mock.AsyncMock(return_value=(SCORES, NETWORK))
            ),
            self.assertRaisesRegex(SystemExit, "No language model call succeeded"),
        ):
            await run_rlm.main(25, 64, 0, "openrouter/test", 1.0, 30.0, results)

        self.assertEqual(list(results.rglob("*.json")), [])

    async def test_a_run_writes_its_result_its_trajectory_and_its_network(self):
        results = Path(self.get_temp_dir())
        responses = [Response(r) for r in scripted_agent(SNIPPETS)]
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=responses),
        ):
            await run_rlm.main(25, 16, 3, "openrouter/test", 1.0, 30.0, results)

        result = json.loads((results / "rlm_b25_n16_s3.json").read_text())
        self.assertEqual(
            set(result),
            {"budget", "n", "seed", "evaluate_seconds", "wall_seconds", "cost", "model"}
            | {"test_accuracy", "test_balanced_accuracy", "seconds_per_prediction"}
            | {"prompt_tokens", "completion_tokens", "total_tokens"}
            | set(COUNTERS),
        )
        self.assertEqual((result["budget"], result["n"], result["seed"]), (25, 16, 3))
        self.assertEqual(result["model"], "openrouter/test")
        self.assertEqual(result["evaluations_used"], 1)
        self.assertEqual(len(result["evaluate_seconds"]), 1)
        self.assertTrue(0 <= result["test_accuracy"] <= 1)
        self.assertTrue(0 <= result["test_balanced_accuracy"] <= 1)
        self.assertGreater(result["seconds_per_prediction"], 0)
        self.assertGreater(result["prompt_tokens"], 0)
        self.assertEqual(
            result["total_tokens"], result["prompt_tokens"] + result["completion_tokens"]
        )
        self.assertAlmostEqual(result["cost"], COST_PER_CALL * len(responses))
        trajectory = json.loads(
            (results / "trajectories" / "rlm_b25_n16_s3.json").read_text()
        )
        self.assertIn(SNIPPETS[0], json.dumps(trajectory))
        network = json.loads((results / "networks" / "rlm_b25_n16_s3.json").read_text())
        self.assertEqual(set(network), {"architecture", "weights"})
        # The agent submitted the starting network: 10 -> 8 -> 2.
        shapes = {record["path"]: record["shape"] for record in network["weights"]}
        self.assertEqual(shapes["network/hidden/kernel"], [10, 8])
        self.assertEqual(shapes["network/output/kernel"], [8, 2])
