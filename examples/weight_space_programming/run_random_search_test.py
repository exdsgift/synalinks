import contextlib
import io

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
