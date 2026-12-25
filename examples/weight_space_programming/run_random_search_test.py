import contextlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import run_random_search

from synalinks.src import testing


class ParseArgsTest(testing.TestCase):
    def test_budget_50_is_accepted_on_either_start(self):
        args = run_random_search.parse_args(["--budget", "50", "--seed", "1"])
        self.assertEqual((args.budget, args.seed, args.hidden), (50, 1, 8))

        args = run_random_search.parse_args(
            ["--budget", "25", "--seed", "0", "--hidden", "1"]
        )
        self.assertEqual((args.budget, args.hidden), (25, 1))

    def test_an_unregistered_budget_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_random_search.parse_args(["--budget", "7", "--seed", "0"])

    def test_the_proposals_of_a_run_default_to_one_and_are_at_least_one(self):
        args = run_random_search.parse_args(["--budget", "25", "--seed", "0"])
        self.assertEqual(args.proposals, 1)

        args = run_random_search.parse_args(
            ["--budget", "25", "--seed", "0", "--proposals", "6"]
        )
        self.assertEqual(args.proposals, 6)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_random_search.parse_args(
                ["--budget", "25", "--seed", "0", "--proposals", "0"]
            )

    def test_the_strategy_defaults_to_random_search_and_may_be_the_es(self):
        args = run_random_search.parse_args(["--budget", "25", "--seed", "0"])
        self.assertEqual(args.strategy, "random")

        args = run_random_search.parse_args(
            ["--budget", "25", "--seed", "0", "--strategy", "es"]
        )
        self.assertEqual(args.strategy, "es")


class EvolutionStrategyTest(testing.TestCase):
    async def test_a_child_at_least_as_good_replaces_the_best_and_widens_the_step(self):
        es = run_random_search.EvolutionStrategy(seed=0, max_evaluations=3)
        weights = [{"path": "w", "shape": [3], "values": [0.0, 0.0, 0.0]}]
        state = SimpleNamespace(
            candidates={"parent": {"architecture": "{}", "weights": weights}},
            parent_reward=0.5,
        )
        rewards = iter([0.5, 0.4, 0.6])  # a tie, a worse child, a better one

        async def propose(architecture, weights):
            candidate_id = f"c{len(state.candidates) - 1}"
            state.candidates[candidate_id] = {
                "architecture": architecture,
                "weights": weights,
            }
            return {"candidate_id": candidate_id}

        async def evaluate(candidate_id):
            return {"reward": next(rewards)}

        with (
            mock.patch.object(es, "_propose", propose),
            mock.patch.object(es, "_evaluate", evaluate),
            mock.patch.object(es, "_perturb", lambda values: [v + 1 for v in values]),
        ):
            best = await es._search(state)

        self.assertEqual(best, "c2")
        # c1 was rejected, so c2 is a child of c0, not of c1.
        self.assertEqual(state.candidates["c2"]["weights"][0]["values"], [2.0] * 3)
        # Two successes and a failure, with n = 3 weights: a damping of 2.
        self.assertAlmostEqual(es.sigma, 0.1 * math.exp((0.8 - 0.2 + 0.8) / 2))

    async def test_no_child_as_good_as_the_parent_keeps_the_parent(self):
        es = run_random_search.EvolutionStrategy(seed=0, max_evaluations=2)
        weights = [{"path": "w", "shape": [1], "values": [0.0]}]
        state = SimpleNamespace(
            candidates={"parent": {"architecture": "{}", "weights": weights}},
            parent_reward=0.9,
        )

        async def propose(architecture, weights):
            state.candidates["c"] = {"architecture": architecture, "weights": weights}
            return {"candidate_id": "c"}

        async def evaluate(candidate_id):
            return {"reward": 0.1}

        with (
            mock.patch.object(es, "_propose", propose),
            mock.patch.object(es, "_evaluate", evaluate),
        ):
            self.assertEqual(await es._search(state), "parent")
        self.assertLess(es.sigma, 0.1)


class MainTest(testing.TestCase):
    async def test_a_run_with_proposals_writes_each_one_in_a_tagged_file(self):
        results = Path(self.get_temp_dir())
        random_search = mock.patch.object(
            run_random_search,
            "RandomSearch",
            wraps=run_random_search.RandomSearch,
        )

        with random_search as search:
            await run_random_search.main(2, 0, hidden=1, proposals=2, results=results)

        self.assertEqual(search.call_args.kwargs["population_size"], 1)
        result = json.loads((results / "random_h1_k2_b2_s0.json").read_text())
        first, second = result["proposals"]
        self.assertEqual(result["test_accuracy"], second["test_accuracy"])
        self.assertEqual(first["parameters"], 7)  # random search keeps the start's size
        self.assertEqual(result["evaluations_used"], 4)
        self.assertNotIn("trajectory", first)
        self.assertEqual(list(results.iterdir()), [results / "random_h1_k2_b2_s0.json"])

    async def test_a_run_with_one_proposal_keeps_its_name_and_its_result(self):
        results = Path(self.get_temp_dir())

        await run_random_search.main(2, 0, results=results)

        result = json.loads((results / "random_b2_s0.json").read_text())
        self.assertNotIn("proposals", result)

    async def test_the_evolution_strategy_writes_its_own_file(self):
        results = Path(self.get_temp_dir())

        await run_random_search.main(2, 0, hidden=1, results=results, strategy="es")

        result = json.loads((results / "es_h1_b2_s0.json").read_text())
        self.assertEqual(result["evaluations_used"], 2)
        self.assertEqual(result["parameters"], 7)
