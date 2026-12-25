import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import litellm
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
GROW = [  # propose the starting network with 3 hidden units instead, evaluate, submit
    "import json, math",
    "architecture = json.loads(inputs['architecture'])",
    "layers = architecture['config']['layers']",
    "layers[1]['config']['units'] = 3",
    "layers[2]['build_config']['input_shape'] = [None, 3]",
    "shapes = {'hidden/kernel': [2, 3], 'hidden/bias': [3]}",
    "shapes |= {'output/kernel': [3, 2], 'output/bias': [2]}",
    "weights = [",
    "    {'path': r['path'], 'shape': s, 'values': [0.1] * math.prod(s)}",
    "    for r in inputs['weights']",
    "    for s in [shapes['/'.join(r['path'].split('/')[-2:])]]",
    "]",
    "c1 = propose(json.dumps(architecture), weights)['candidate_id']",
    "print(evaluate(c1))",
    "submit(result={'candidate_id': c1})",
]
COST_PER_CALL = 0.01
EARLIER, OUTSIDE_USD = run_rlm.EARLIER, run_rlm.OUTSIDE_USD  # `setUp` replaces them


class Response(dict):
    """A scripted response that carries the cost litellm computes for a real one."""

    _hidden_params = {"response_cost": COST_PER_CALL}


class RunRlmTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        # Nothing spent outside the temporary folders, unless a test says so.
        for name, value in (("EARLIER", ()), ("OUTSIDE_USD", 0.0)):
            patch = mock.patch.object(run_rlm, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def _results(self, **costs):
        """A temporary results folder holding one result file per `name=cost`."""
        results = Path(self.get_temp_dir())
        for name, cost in costs.items():
            (results / f"{name}.json").write_text(json.dumps({"cost": cost}))
        return results

    async def _refused(
        self, pattern, environ, results, model="openrouter/test", **kwargs
    ):
        """Check that `main` stops with `pattern` and trains nothing."""
        with (
            mock.patch.dict(os.environ, environ, clear=True),
            mock.patch.object(run_rlm.task, "run") as run,
            self.assertRaisesRegex(SystemExit, pattern),
        ):
            await run_rlm.main(25, 0, model, 1.0, 3.0, results, **kwargs)
        run.assert_not_called()

    async def test_a_run_over_the_cap_is_refused_before_training(self):
        results = self._results(rlm_b25_s0=1.5, rlm_b0_s0=0.6)

        await self._refused("exceeds the \\$3.00 cap", KEY, results)

    async def test_a_run_up_to_the_cap_is_allowed_and_trajectories_do_not_count(self):
        results = self._results(rlm_b25_s0=1.5, rlm_b0_s0=0.5)
        (results / "trajectories").mkdir()
        (results / "trajectories" / "rlm_b25_s1.json").write_text("[]")

        run_rlm.check_cap(results, projected_cost=1.0, cap_usd=3.0)

    def test_an_excluded_run_keeps_its_cost_in_the_cap(self):
        results = self._results(rlm_b25_s0=0.5)
        (results / "excluded").mkdir()
        (results / "excluded" / "rlm_b25_s1.json").write_text(json.dumps({"cost": 2.0}))
        # Only the result files count, not the agent messages beside them.
        (results / "excluded" / "trajectories").mkdir()
        (results / "excluded" / "trajectories" / "rlm_b25_s1.json").write_text("[]")

        run_rlm.check_cap(results, projected_cost=0.5, cap_usd=3.0)
        with self.assertRaisesRegex(SystemExit, "\\$2.50 spent"):
            run_rlm.check_cap(results, projected_cost=0.51, cap_usd=3.0)

    def test_a_result_without_a_cost_counts_nothing(self):
        # The backprop runs use no language model.
        results = self._results(rlm_b25_s0=2.0)
        (results / "backprop_s0.json").write_text(json.dumps({"test_accuracy": 0.9}))

        run_rlm.check_cap(results, projected_cost=1.0, cap_usd=3.0)

    def test_a_negative_projected_cost_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "projected cost"):
            run_rlm.check_cap(self._results(), projected_cost=-1.0, cap_usd=3.0)

    def test_the_cap_counts_the_other_experiment_and_the_spend_outside_both(self):
        other = self._results(rlm_b25_n64_s0=1.0)
        results = Path(self.get_temp_dir()) / "results"
        results.mkdir()
        (results / "rlm_b25_s0.json").write_text(json.dumps({"cost": 0.5}))
        # 1.0 + 0.5 + 1.0 outside + 0.5 projected is exactly 3.0
        with (
            mock.patch.object(run_rlm, "EARLIER", (other,)),
            mock.patch.object(run_rlm, "OUTSIDE_USD", 1.0),
        ):
            run_rlm.check_cap(results, projected_cost=0.5, cap_usd=3.0)
            with self.assertRaisesRegex(SystemExit, "\\$2.50 spent"):
                run_rlm.check_cap(results, projected_cost=0.51, cap_usd=3.0)

    def test_a_missing_folder_of_the_other_experiment_counts_nothing(self):
        missing = Path(self.get_temp_dir()) / "missing"

        with mock.patch.object(run_rlm, "EARLIER", (missing,)):
            run_rlm.check_cap(self._results(), projected_cost=3.0, cap_usd=3.0)

    def test_the_other_experiment_is_the_demo_and_the_outside_spend_is_1_90(self):
        (demo,) = EARLIER
        self.assertEqual(
            (demo.parent.name, demo.name), ("supplanting_decision", "results")
        )
        self.assertEqual(OUTSIDE_USD, 1.90)

    def test_the_cap_defaults_to_the_32_40_dollars_of_the_hackathon(self):
        args = run_rlm.parse_args(
            ["--budget", "25", "--seed", "0", "--model", "openai/test"]
            + ["--projected-cost", "1"]
        )

        self.assertEqual(args.cap_usd, 32.40)

    def test_the_command_line_accepts_budget_50(self):
        # Reaches `check_api_key`, which stops on the provider before any training.
        command = [sys.executable, "run_rlm.py", "--seed", "0", "--projected-cost", "1"]
        command += ["--cap-usd", "3", "--model", "gemini/test"]

        for budget, accepted in (("50", True), ("7", False)):
            with self.subTest(budget=budget):
                run = subprocess.run(
                    [*command, "--budget", budget],
                    cwd=Path(run_rlm.__file__).parent,
                    capture_output=True,
                    text=True,
                )

                self.assertEqual("invalid choice" not in run.stderr, accepted)

    def test_the_command_line_takes_the_proposals_of_a_run(self):
        command = ["--budget", "25", "--seed", "0", "--model", "openai/test"]
        command += ["--projected-cost", "1"]

        self.assertEqual(run_rlm.parse_args(command).proposals, 1)
        self.assertEqual(run_rlm.parse_args([*command, "--proposals", "6"]).proposals, 6)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_rlm.parse_args([*command, "--proposals", "0"])

    async def test_a_run_without_an_api_key_is_refused_before_training(self):
        await self._refused("OPENROUTER_API_KEY", {}, self._results())

    async def test_the_key_is_the_one_of_the_model_provider(self):
        results = self._results()

        await self._refused("ANTHROPIC_API_KEY", KEY, results, "anthropic/test")
        await self._refused("Unsupported provider `gemini`", KEY, results, "gemini/test")

    async def test_a_result_is_never_overwritten(self):
        results = self._results(rlm_b25_s0=0.1)

        await self._refused("rlm_b25_s0.json exists", KEY, results)

    async def test_a_result_with_proposals_is_never_overwritten(self):
        results = self._results(rlm_k6_b25_s0=0.1)

        await self._refused("rlm_k6_b25_s0.json exists", KEY, results, proposals=6)

    async def test_a_leftover_trajectory_or_network_is_never_overwritten(self):
        for folder in ("trajectories", "networks"):
            with self.subTest(folder):
                results = self._results()
                (results / folder).mkdir()
                (results / folder / "rlm_b25_s0.json").write_text("[]")

                # Its own folder there too: the three files of a run share one name.
                pattern = f"{folder}/rlm_b25_s0.json exists.*excluded/{folder}/rlm_b25"
                await self._refused(pattern, KEY, results)

    async def test_a_run_records_the_calls_that_failed_for_good(self):
        # The provider breaks after the first proposal: the run still ends and writes.
        results = Path(self.get_temp_dir())
        answers = [Response(r) for r in scripted_agent(SNIPPETS)]
        refused = litellm.AuthenticationError("refused", "openrouter", "test")
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=[*answers, *[refused] * 9]),
        ):
            await run_rlm.main(
                25, 3, "openrouter/test", 1.0, 30.0, results, hidden=1, proposals=2
            )

        result = json.loads((results / "rlm_h1_k2_b25_s3.json").read_text())
        self.assertGreater(result["failed_calls"], 0)

    async def test_a_run_whose_language_model_never_answers_writes_nothing(self):
        results = Path(self.get_temp_dir())
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch.object(
                run_rlm.task, "run", mock.AsyncMock(return_value=(0.5, {}, [{}], [[]]))
            ),
            self.assertRaisesRegex(SystemExit, "No language model call succeeded"),
        ):
            await run_rlm.main(25, 0, "openrouter/test", 1.0, 30.0, results)

        self.assertEqual(list(results.rglob("*.json")), [])

    async def test_a_run_writes_its_result_and_its_trajectory(self):
        results = Path(self.get_temp_dir())
        responses = [Response(r) for r in scripted_agent(SNIPPETS)]
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=responses),
        ):
            await run_rlm.main(25, 3, "openrouter/test", 1.0, 30.0, results)

        result = json.loads((results / "rlm_b25_s3.json").read_text())
        self.assertEqual(
            set(result),
            {"budget", "seed", "test_accuracy", "evaluate_seconds", "wall_seconds"}
            | {"prompt_tokens", "completion_tokens", "total_tokens", "cost", "model"}
            | {"start_parameters", "parameters", "layer_widths", "failed_calls"}
            | set(COUNTERS),
        )
        self.assertEqual(result["failed_calls"], 0)
        self.assertEqual((result["budget"], result["seed"]), (25, 3))
        self.assertEqual(result["model"], "openrouter/test")
        self.assertEqual(result["evaluations_used"], 1)
        self.assertEqual(
            (result["start_parameters"], result["parameters"], result["layer_widths"]),
            (42, 42, [8, 2]),
        )
        self.assertEqual(len(result["evaluate_seconds"]), 1)
        self.assertGreater(result["prompt_tokens"], 0)
        self.assertGreater(result["completion_tokens"], 0)
        self.assertEqual(
            result["total_tokens"], result["prompt_tokens"] + result["completion_tokens"]
        )
        self.assertAlmostEqual(result["cost"], COST_PER_CALL * len(responses))
        trajectory = json.loads(
            (results / "trajectories" / "rlm_b25_s3.json").read_text()
        )
        self.assertIn(SNIPPETS[0], json.dumps(trajectory))

    async def test_a_run_on_a_smaller_start_writes_a_tagged_file_with_its_size(self):
        results = Path(self.get_temp_dir())
        responses = [Response(r) for r in scripted_agent(SNIPPETS)]
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=responses),
        ):
            await run_rlm.main(25, 3, "openrouter/test", 1.0, 30.0, results, hidden=1)

        result = json.loads((results / "rlm_h1_b25_s3.json").read_text())
        self.assertEqual(
            (result["start_parameters"], result["parameters"], result["layer_widths"]),
            (7, 7, [1, 2]),
        )
        self.assertTrue((results / "trajectories" / "rlm_h1_b25_s3.json").exists())

    async def test_a_grown_network_is_recorded_with_its_own_size_not_the_start_one(self):
        results = Path(self.get_temp_dir())
        responses = [Response(r) for r in scripted_agent(["\n".join(GROW)])]
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=responses),
        ):
            await run_rlm.main(25, 0, "openrouter/test", 1.0, 30.0, results, hidden=1)

        result = json.loads((results / "rlm_h1_b25_s0.json").read_text())
        self.assertEqual(
            (result["start_parameters"], result["parameters"], result["layer_widths"]),
            (7, 17, [3, 2]),
        )

    async def test_each_proposal_starts_from_the_best_child_so_far(self):
        results = Path(self.get_temp_dir())
        task_run = mock.AsyncMock(return_value=(0.5, {}, [{}], [[]]))
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch.object(run_rlm.task, "run", task_run),
            self.assertRaises(SystemExit),  # no language model call
        ):
            await run_rlm.main(25, 0, "openrouter/test", 1.0, 30.0, results, proposals=6)

        optimizer, seed, hidden, proposals, _ = task_run.call_args.args
        self.assertEqual(optimizer.population_size, 1)
        self.assertEqual((seed, hidden, proposals), (0, run_rlm.task.HIDDEN, 6))

    async def test_a_run_with_proposals_writes_each_one_and_its_trajectory(self):
        results = Path(self.get_temp_dir())
        responses = [Response(r) for r in scripted_agent(SNIPPETS) * 2]
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=responses),
        ):
            await run_rlm.main(
                25, 3, "openrouter/test", 1.0, 30.0, results, hidden=1, proposals=2
            )

        result = json.loads((results / "rlm_h1_k2_b25_s3.json").read_text())
        first, second = result["proposals"]
        self.assertEqual(result["test_accuracy"], second["test_accuracy"])
        self.assertEqual(
            set(first),
            {"test_accuracy", "val_reward", "parameters", "layer_widths"}
            | {"cost", "agent_turns"},
        )
        self.assertEqual((first["parameters"], first["layer_widths"]), (7, [1, 2]))
        self.assertEqual(result["agent_turns"], 6)
        self.assertEqual([p["agent_turns"] for p in (first, second)], [3, 3])
        self.assertAlmostEqual(result["cost"], 6 * COST_PER_CALL)
        self.assertAlmostEqual(first["cost"] + second["cost"], result["cost"])
        trajectories = json.loads(
            (results / "trajectories" / "rlm_h1_k2_b25_s3.json").read_text()
        )
        networks = json.loads(
            (results / "networks" / "rlm_h1_k2_b25_s3.json").read_text()
        )
        self.assertEqual(
            [run_rlm.task.network_size(n["weights"]) for n in networks], [(7, [1, 2])] * 2
        )
        self.assertEqual(len(trajectories), 2)
        for trajectory in trajectories:
            self.assertIn(SNIPPETS[0], json.dumps(trajectory))

    async def test_a_run_on_new_data_draws_the_rings_with_its_seed(self):
        results = Path(self.get_temp_dir())
        responses = [Response(r) for r in scripted_agent(SNIPPETS)]
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=responses),
            mock.patch.object(
                run_rlm.task, "make_data", wraps=run_rlm.task.make_data
            ) as make_data,
        ):
            await run_rlm.main(
                25, 3, "openrouter/test", 1.0, 30.0, results, hidden=1, new_data=True
            )

        make_data.assert_called_once_with(3)
        result = json.loads((results / "rlm_h1_new_b25_s3.json").read_text())
        self.assertEqual((result["seed"], result["data_seed"]), (3, 3))
        self.assertTrue((results / "trajectories" / "rlm_h1_new_b25_s3.json").exists())

    async def test_a_run_with_one_proposal_keeps_its_result_without_the_list(self):
        results = Path(self.get_temp_dir())
        responses = [Response(r) for r in scripted_agent(SNIPPETS)]
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=responses),
        ):
            await run_rlm.main(25, 3, "openrouter/test", 1.0, 30.0, results)

        self.assertNotIn(
            "proposals", json.loads((results / "rlm_b25_s3.json").read_text())
        )
        trajectory = json.loads(
            (results / "trajectories" / "rlm_b25_s3.json").read_text()
        )
        self.assertIsInstance(trajectory[0], dict)  # the messages, not a list of them
