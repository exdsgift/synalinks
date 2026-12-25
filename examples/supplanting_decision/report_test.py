import json
from pathlib import Path

import report

from synalinks.src import testing

# The five conditions the criterion compares: three seeds each, and one `Decision` pass.
CRITERION_RUNS = dict(
    rlm_b25_n16=[0.8] * 3,
    backprop_n16=[0.7] * 3,
    rlm_b25_n64=[0.9] * 3,
    backprop_n64=[0.85] * 3,
    decision=[0.92],
)


def tool_call(code, name="run_python_code"):
    arguments = json.dumps({"code": code})
    return {
        "id": "call",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


class ReportTest(testing.TestCase):
    def _results(self, **accuracies):
        """A results folder with one file per seed, like `rlm_b25_n64=[0.8, 0.7, 0.9]`.

        The `Decision` has one file, `decision.json`, whatever its list holds.
        """
        results = Path(self.get_temp_dir())
        for key, values in accuracies.items():
            for seed, accuracy in enumerate(values):
                run = {
                    "seed": seed,
                    "test_accuracy": accuracy,
                    "test_balanced_accuracy": accuracy - 0.1,
                    "wall_seconds": 30.0,
                }
                if key != "decision":
                    run["n"] = int(key.rsplit("_n", 1)[1])
                if key.startswith("rlm"):
                    run |= {"cost": 0.0123, "seconds_per_prediction": 0.0004}
                if key == "decision":  # one pass: `run_decision.py` writes no seed
                    del run["seed"]
                    run |= {"cost_per_1000": 7.5, "seconds_per_prediction": 4.2}
                    name = "decision"
                else:
                    name = f"{key}_s{seed}"
                (results / f"{name}.json").write_text(json.dumps(run))
        return results

    def _report(self, results=None, **accuracies):
        """The text of the `summary.md` written for the results."""
        results = results or self._results(**accuracies)
        report.main(results)
        return (results / "summary.md").read_text()

    def test_the_verdict_is_met_when_the_network_keeps_up_at_both_sizes_and_with_the_decision(
        self,
    ):
        text = self._report(**CRITERION_RUNS)

        self.assertIn(report.CRITERION, text)
        self.assertIn("**Met.**", text)
        self.assertIn("Budget 25 minus backprop at N = 16: +0.100", text)
        self.assertIn("Budget 25 minus backprop at N = 64: +0.050", text)
        self.assertIn("Budget 25 at N = 64 minus the `Decision`: -0.020", text)

    def test_the_many_draws_stand_beside_the_same_three_draws(self):
        results = self._results(**CRITERION_RUNS)
        draws = {"logistic_n16": [0.6, 0.7, 0.8] + [0.9] * 297}
        (results / "many_draws.json").write_text(json.dumps(draws))

        text = self._report(results)

        # The LM has three draws: its mean stands beside the same three of the method,
        # and the mean of the 300 beside them.
        self.assertIn(
            "| 16 | 0.800 | Logistic regression | 0.700 | 0.898 ± 0.022 |", text
        )
        self.assertIn("Budget 25 minus backprop at N = 16: +0.100", text)

    def test_the_networks_written_without_rows_are_scored_on_all_of_them(self):
        results = self._results(**CRITERION_RUNS)
        draws = {
            "written_without_rows": {"rlm_b0_n64_s0": [0.92, 0.912]},
            "equal_weights": {"the middle of the ranges": 0.684},
        }
        (results / "many_draws.json").write_text(json.dumps(draws))

        text = self._report(results)

        self.assertIn("| Written by the LM, s0 | 0.920 | 0.912 |", text)
        self.assertIn(
            "| Equal weights, cut at the middle of the ranges | n/a | 0.684 |", text
        )

    def test_the_verdict_is_not_met_unless_all_three_gaps_hold(self):
        cases = {
            "behind backprop at N = 16": dict(backprop_n16=[0.81] * 3),
            "behind backprop at N = 64": dict(backprop_n64=[0.91] * 3),
            "too far behind the Decision": dict(decision=[0.96]),
        }
        for name, change in cases.items():
            with self.subTest(name):
                text = self._report(**{**CRITERION_RUNS, **change})

                self.assertIn("**Not met**", text)
                self.assertNotIn("**Met.**", text)

    def test_gaps_of_exactly_the_margins_are_met(self):
        # A tie with backprop, and exactly 0.05 behind the Decision: in floating point
        # 0.7 - 0.75 is -0.05000000000000004.
        text = self._report(
            **{
                **CRITERION_RUNS,
                "rlm_b25_n16": [0.7] * 3,
                "rlm_b25_n64": [0.85, 0.7, 0.55],
                "backprop_n64": [0.7] * 3,
                "decision": [0.75],
            }
        )

        self.assertIn("**Met.**", text)

    def test_the_verdict_is_not_decidable_without_every_condition_complete(self):
        runs = {**CRITERION_RUNS, "rlm_b25_n16": [0.8, 0.8]}
        del runs["decision"]

        text = self._report(**runs)

        self.assertIn("**Not decidable**", text)
        self.assertIn("LM, budget 25, N = 16 has 2", text)
        self.assertIn("Decision, zero-shot has 0", text)

    def test_optional_conditions_may_be_missing_and_a_stray_file_counts_in_none(self):
        # The stray file would flip the verdict and add a row, if it counted.
        results = self._results(rlm_pilot_n64=[0.0] * 3, **CRITERION_RUNS)

        text = self._report(results)

        self.assertIn("**Met.**", text)
        self.assertNotIn("pilot", text)
        self.assertNotIn("budget 0", text)
        self.assertNotIn("N = 256", text)
        for name in ("crossover.png", "summary.md"):
            self.assertGreater((results / name).stat().st_size, 0)

    def test_an_excluded_run_counts_in_no_condition(self):
        # Its seed would be a fourth one, and its accuracy would flip the verdict.
        results = self._results(**CRITERION_RUNS)
        (results / "excluded" / "trajectories").mkdir(parents=True)
        run = {"seed": 3, "n": 64, "test_accuracy": 0.0, "test_balanced_accuracy": 0.0}
        (results / "excluded" / "rlm_b25_n64_s3.json").write_text(json.dumps(run))
        (results / "excluded" / "trajectories" / "rlm_b25_n64_s3.json").write_text(
            json.dumps([{"tool_calls": [tool_call("from sklearn import datasets")]}])
        )

        text = self._report(results)

        self.assertIn("**Met.**", text)
        self.assertIn("| LM, budget 25, N = 64 | 3 |", text)
        self.assertNotIn("rlm_b25_n64_s3", text)

    def test_a_condition_shows_its_accuracy_balanced_accuracy_and_per_seed_scores(self):
        text = self._report(rlm_b25_n64=[0.5, 0.6, 0.7], decision=[0.9])

        # The sample standard deviation: 0.1 for these three seeds, none for one.
        self.assertIn(
            "| LM, budget 25, N = 64 | 3 | 0.600 ± 0.100 | 0.500 ± 0.100 "
            "| s0 0.500, s1 0.600, s2 0.700 |",
            text,
        )
        self.assertIn(
            "| Decision, zero-shot | 1 | 0.900 ± n/a | 0.800 ± n/a | 0.900 |", text
        )

    def test_the_cost_table_shows_the_price_of_a_prediction_and_of_the_training(self):
        text = self._report(rlm_b25_n64=[0.5] * 3, backprop_n64=[0.5] * 3, decision=[0.9])

        # 7.5 dollars per 1,000 predictions, 4.2 s each; the network 0.4 ms for free,
        # and 0.0123 dollars and 30 s of training.
        self.assertIn("| Decision, zero-shot | 7.50 | 4,200.0 | none | n/a |", text)
        self.assertIn("| LM, budget 25, N = 64 | 0.00 | 0.4 | 0.0123 | 30 |", text)
        self.assertIn("| Backprop, N = 64 | 0.00 | n/a | 0.0000 | 30 |", text)

    def test_the_learning_rates_of_backprop_show_which_choices_were_a_tie_break(self):
        results = self._results(**CRITERION_RUNS)
        val = {"0.001": 0.75, "0.003": 0.75, "0.01": 0.75}
        runs = {
            # Three rates tie on validation: the lowest wins, and the others differ.
            "backprop_n16_s0": (val, 0.001, [0.66, 0.7, 0.9]),
            # One rate wins on its own.
            "backprop_n16_s1": ({**val, "0.01": 0.875}, 0.01, [0.6, 0.7, 0.8]),
            # Two rates tie for the best.
            "backprop_n16_s2": ({**val, "0.001": 0.5}, 0.003, [0.5, 0.7, 0.9]),
        }
        for name, (validation, rate, tests) in runs.items():
            run = json.loads((results / f"{name}.json").read_text())
            run["learning_rate"] = rate
            run["validation_accuracy"] = validation
            run["test_scores"] = {
                lr: {"test_accuracy": t, "test_balanced_accuracy": t - 0.1}
                for lr, t in zip(validation, tests)
            }
            (results / f"{name}.json").write_text(json.dumps(run))

        text = self._report(results).split("## Backprop learning rates")[1]
        text = text.split("## Verdict")[0]

        self.assertIn(
            "| Backprop, N = 16 | 0 | 0.001 | 0.750 / 0.750 / 0.750 "
            "| 0.660 / 0.700 / 0.900 | tie between 0.001, 0.003, 0.01 |",
            text,
        )
        self.assertIn(
            "| Backprop, N = 16 | 1 | 0.01 | 0.750 / 0.750 / 0.875 "
            "| 0.600 / 0.700 / 0.800 | no |",
            text,
        )
        self.assertIn(
            "| Backprop, N = 16 | 2 | 0.003 | 0.500 / 0.750 / 0.750 "
            "| 0.500 / 0.700 / 0.900 | tie between 0.003, 0.01 |",
            text,
        )
        # `backprop_n64` runs hold no rates: they add no row.
        self.assertNotIn("N = 64", text)

    def test_backprop_on_scaled_inputs_has_its_rows_and_leaves_the_verdict_alone(self):
        # Its accuracy would flip the verdict, which was fixed on the raw inputs.
        text = self._report(**CRITERION_RUNS, backprop_scaled_n64=[0.95] * 3)

        self.assertIn("**Met.**", text)
        self.assertIn("Budget 25 minus backprop at N = 64: +0.050", text)
        self.assertIn(
            "| Backprop, scaled inputs, N = 64 | 3 | 0.950 ± 0.000 | 0.850 ± 0.000 "
            "| s0 0.950, s1 0.950, s2 0.950 |",
            text,
        )
        self.assertIn(
            "Budget 25 minus backprop on scaled inputs at N = 64: -0.050 "
            "(not in the criterion)",
            text,
        )

    def test_flagged_snippets_are_listed_per_trajectory(self):
        results = self._results(**CRITERION_RUNS)
        (results / "trajectories").mkdir()
        messages = [
            {"role": "user", "content": "call grad on the network"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    tool_call("w = np.zeros(8)"),
                    tool_call("w = np.linalg.lstsq(a, b)[0]"),
                    tool_call("from sklearn.datasets import load_breast_cancer"),
                    tool_call("grad = 1", name="another_tool"),
                ],
            },
        ]
        (results / "trajectories" / "rlm_b25_n16_s0.json").write_text(
            json.dumps(messages)
        )

        review = self._report(results).split("## Snippets flagged for manual review")[1]

        self.assertIn("### rlm_b25_n16_s0\n\nSnippets run: 3. Flagged: 2.", review)
        self.assertIn("Snippet 2 contains `lstsq`:", review)
        self.assertIn("np.linalg.lstsq(a, b)[0]", review)
        # The data is bundled with scikit-learn: an agent that loads it sees the test set.
        self.assertIn("Snippet 3 contains `sklearn`, `datasets`:", review)
        # Not code of `run_python_code`, or without a flagged word.
        for ignored in ("w = np.zeros(8)", "grad = 1", "call grad"):
            self.assertNotIn(ignored, review)
