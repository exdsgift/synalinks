import contextlib
import io
import json
from pathlib import Path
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
