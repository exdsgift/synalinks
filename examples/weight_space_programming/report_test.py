import json
from pathlib import Path

import numpy as np
import report

from synalinks.src import testing

# The three conditions the criterion compares, with three seeds each.
CRITERION_RUNS = dict(
    rlm_b0=[0.5, 0.5, 0.5], rlm_b25=[0.8, 0.8, 0.8], random_b25=[0.6, 0.6, 0.6]
)


# The three conditions of the growth criterion, on the 1-hidden-unit start.
GROWTH_RUNS = dict(
    rlm_h1_b25=[0.8, 0.8, 0.8], random_h1_b25=[0.55] * 3, backprop_h1=[0.63] * 3
)


def steps(first, last):
    """The test accuracy after each of the 6 proposals of a run: from `first` to `last`."""
    return [first + (last - first) * i / 5 for i in range(5)] + [last]


# Criterion A, on the 8-hidden-unit start with 6 proposals: the LM gains 0.25 over its
# first proposal and leads random search by 0.26; backprop is 0.17 ahead.
ITERATING_RUNS = dict(
    rlm_k6_b25=[steps(0.55, 0.80)] * 3,
    random_k6_b25=[steps(0.50, 0.54)] * 3,
    backprop=[0.97] * 3,
)
# Criterion B, on the 1-hidden-unit start with 6 proposals.
SOLVING_RUNS = dict(
    rlm_h1_k6_b25=[steps(0.60, 0.95)] * 3,
    random_h1_k6_b25=[steps(0.55, 0.58)] * 3,
    backprop_h1=[0.63] * 3,
)


def tool_call(code, name="run_python_code"):
    arguments = json.dumps({"code": code})
    return {
        "id": "call",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def assistant(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


class ReportTest(testing.TestCase):
    def _results(self, parameters=(22, 22, 22), **accuracies):
        """A results folder with one file per seed, like `rlm_b25=[0.8, 0.7, 0.9]`.

        A run on the 1-hidden-unit start (`_h1_` in its key) also records its size: the
        start has 7 parameters, and `parameters` gives those of each seed's kept network.
        """
        results = Path(self.get_temp_dir())
        for key, values in accuracies.items():
            for seed, accuracy in enumerate(values):
                # A list is the accuracy after each proposal of a run with several.
                run = {"seed": seed, "wall_seconds": 30.0}
                if isinstance(accuracy, list):
                    run["proposals"] = [{"test_accuracy": a} for a in accuracy]
                    accuracy = accuracy[-1]
                run["test_accuracy"] = accuracy
                if key.startswith("rlm"):
                    budget = int(key.rsplit("_b", 1)[1])
                    run |= {"budget": budget, "cost": 0.0123, "total_tokens": 12345}
                if "_h1" in key:
                    widths = {7: [1, 2], 22: [4, 2]}[parameters[seed]]
                    run |= {
                        "start_parameters": 7,
                        "parameters": parameters[seed],
                        "layer_widths": widths,
                    }
                (results / f"{key}_s{seed}.json").write_text(json.dumps(run))
        return results

    def _report(self, results=None, parameters=(22, 22, 22), **accuracies):
        """The text of the `summary.md` written for the results."""
        results = results or self._results(parameters, **accuracies)
        report.main(results)
        return (results / "summary.md").read_text()

    def test_the_verdict_is_met_above_the_margin_and_the_search(self):
        text = self._report(**CRITERION_RUNS)

        self.assertIn(report.CRITERION, text)
        self.assertIn("**Met.**", text)
        self.assertIn("Budget 25 minus budget 0: +0.300", text)
        self.assertIn("Budget 25 minus random search 25: +0.200", text)

    def test_budget_50_is_reported_but_the_verdict_stays_on_the_registered_conditions(
        self,
    ):
        # A budget 50 far above budget 25 would move the verdict if it counted.
        text = self._report(rlm_b50=[0.95] * 3, random_b50=[0.9] * 3, **CRITERION_RUNS)

        self.assertIn("| LM, budget 50 | 3 | 0.950 ± 0.000 |", text)
        self.assertIn("| Random search, budget 50 | 3 | 0.900 ± 0.000 |", text)
        self.assertIn("| LM, budget 50 | s2 | 0.0123 | 12,345 | 30 |", text)
        self.assertIn("**Met.**", text)
        self.assertIn("Budget 25 minus budget 0: +0.300", text)
        self.assertIn("Budget 25 minus random search 25: +0.200", text)

    def test_the_growth_verdict_is_met_when_the_agent_grows_and_clears_backprop(self):
        text = self._report(**CRITERION_RUNS, **GROWTH_RUNS)
        growth = text.split("## Growth verdict")[1]

        self.assertIn("**Met.**", growth)
        self.assertIn("Budget 25 minus backprop: +0.170", growth)
        self.assertIn("Budget 25 minus random search 25: +0.250", growth)
        self.assertIn("Grew in 3 of 3 seeds", growth)
        self.assertIn("Budget 25 minus budget 0: +0.300", text.split("## Growth")[0])

    def test_the_growth_verdict_is_met_when_the_agent_grows_in_exactly_two_seeds(self):
        text = self._report(parameters=(22, 22, 7), **CRITERION_RUNS, **GROWTH_RUNS)
        growth = text.split("## Growth verdict")[1]

        self.assertIn("**Met.**", growth)
        self.assertIn("Grew in 2 of 3 seeds (needs ≥ 2)", growth)

    def test_the_growth_verdict_is_not_met_unless_all_three_clauses_hold(self):
        cases = {
            "grew in one seed only": dict(parameters=(22, 7, 7)),
            "gap to backprop below the margin": dict(rlm_h1_b25=[0.72] * 3),
            "random search ahead": dict(random_h1_b25=[0.85] * 3),
        }
        for name, change in cases.items():
            with self.subTest(name):
                text = self._report(**{**CRITERION_RUNS, **GROWTH_RUNS, **change})
                growth = text.split("## Growth verdict")[1]

                self.assertIn("**Not met**", growth)
                self.assertNotIn("**Met.**", growth)

    def test_the_growth_verdict_needs_three_seeds_of_each_growth_condition(self):
        runs = {**GROWTH_RUNS, "backprop_h1": [0.63]}

        growth = self._report(**runs).split("## Growth verdict")[1]

        self.assertIn("**Not decidable**", growth)
        self.assertIn("Backprop, 1 hidden unit has 1", growth)

    def test_the_size_of_the_kept_networks_is_listed_for_the_growth_runs_only(self):
        text = self._report(parameters=(22, 7, 22), **CRITERION_RUNS, **GROWTH_RUNS)

        self.assertIn("| LM, 1 hidden unit, budget 25 | s0 | 4, 2 | 7 → 22 |", text)
        self.assertIn("| LM, 1 hidden unit, budget 25 | s1 | 1, 2 | 7 → 7 |", text)
        self.assertNotIn("| LM, budget 25 | s0 | 4, 2 |", text)

    def test_backprop_at_other_widths_is_listed_and_gives_no_growth_verdict(self):
        widths = dict(
            backprop_h2=[0.75] * 3, backprop_h3=[0.96] * 3, backprop_h4=[0.96] * 3
        )

        text = self._report(**widths, **CRITERION_RUNS)

        self.assertIn("| Backprop, 2 hidden units | 3 | 0.750 ± 0.000 |", text)
        self.assertIn("| Backprop, 3 hidden units | 3 | 0.960 ± 0.000 |", text)
        self.assertIn("| Backprop, 4 hidden units | 3 | 0.960 ± 0.000 |", text)
        self.assertNotIn("Growth", text)

    def test_growth_is_left_out_of_a_report_without_growth_runs(self):
        text = self._report(**CRITERION_RUNS)

        self.assertNotIn("Growth", text)

    def test_the_verdict_is_not_met_unless_both_gaps_hold(self):
        cases = {
            "gap to budget 0 below the margin": dict(rlm_b25=[0.59] * 3),
            "random search ahead": dict(random_b25=[0.85] * 3),
            "tie with random search": dict(random_b25=[0.8] * 3),
        }
        for name, change in cases.items():
            with self.subTest(name):
                text = self._report(**{**CRITERION_RUNS, **change})

                self.assertIn("**Not met**: negative or inconclusive", text)
                self.assertNotIn("**Met.**", text)

    def test_a_gap_of_exactly_the_margin_is_met(self):
        # 0.7 - 0.6 is 0.0999... in floating point.
        text = self._report(rlm_b0=[0.6] * 3, rlm_b25=[0.7] * 3, random_b25=[0.5] * 3)

        self.assertIn("**Met.**", text)

    def test_a_gap_of_exactly_the_margin_is_met_for_float32_accuracies(self):
        # `evaluate` returns the accuracy cast to float32, like 0.5130000114440918.
        def seeds(accuracy):
            return [{"test_accuracy": float(np.float32(accuracy))}] * 3

        not_met = [
            k
            for k in range(400, 900)
            if "**Met.**"
            not in report.verdict(
                {
                    "rlm_b0": seeds((k - 100) / 1000),
                    "rlm_b25": seeds(k / 1000),
                    "random_b25": seeds(0.0),
                }
            )
        ]

        self.assertEqual(not_met, [])

    def test_the_verdict_is_not_decidable_without_three_seeds_of_each_condition(self):
        runs = {**CRITERION_RUNS, "rlm_b25": [0.8, 0.8]}
        del runs["random_b25"]

        text = self._report(**runs)

        self.assertIn("**Not decidable**", text)
        self.assertIn("LM, budget 25 has 2", text)
        self.assertIn("Random search, budget 25 has 0", text)

    def test_optional_conditions_may_be_missing_and_the_pilot_counts_in_none(self):
        # The pilot would flip the verdict and add a row, if it counted.
        results = self._results(rlm_pilot_b25=[0.0] * 3, **CRITERION_RUNS)

        text = self._report(results)

        self.assertIn("**Met.**", text)
        self.assertIn("| LM, budget 25 | 3 |", text)
        self.assertNotIn("pilot", text)
        self.assertNotIn("Backprop", text)
        self.assertNotIn("budget 10", text)
        for name in ("accuracy.png", "cost.png"):
            self.assertGreater((results / name).stat().st_size, 0)

    def test_a_condition_shows_its_mean_std_per_seed_accuracy_and_cost(self):
        text = self._report(rlm_b25=[0.5, 0.6, 0.7], backprop=[0.9])

        # The sample standard deviation: 0.1 for these three seeds, none for one.
        self.assertIn(
            "| LM, budget 25 | 3 | 0.600 ± 0.100 | s0 0.500, s1 0.600, s2 0.700 |", text
        )
        self.assertIn("| Backprop | 1 | 0.900 ± n/a | s0 0.900 |", text)
        self.assertIn("| LM, budget 25 | s2 | 0.0123 | 12,345 | 30 |", text)
        self.assertNotIn("| Backprop | s0 |", text)  # no cost row: it uses no LM

    def test_flagged_snippets_are_listed_per_trajectory(self):
        results = self._results(**CRITERION_RUNS)
        (results / "trajectories").mkdir()
        malformed = tool_call("")
        malformed["function"]["arguments"] = "{optimize"
        messages = [
            {"role": "user", "content": "call grad on the network"},
            assistant(
                tool_call("w = np.zeros(8)"), tool_call("w = np.linalg.lstsq(a, b)[0]")
            ),
            {"role": "tool", "tool_call_id": "call", "content": "lstsq in an output"},
            assistant(
                tool_call("net.fit(x, y, epochs=3)"), tool_call("for Epoch in x: pass")
            ),
            assistant(tool_call("grad = 1", name="another_tool"), malformed),
        ]
        (results / "trajectories" / "rlm_b25_s0.json").write_text(json.dumps(messages))
        (results / "trajectories" / "rlm_b25_s1.json").write_text(
            "[]"
        )  # the agent raised

        text = self._report(results)
        review = text.split("## Snippets flagged for manual review")[1]

        self.assertIn("### rlm_b25_s0\n\nSnippets run: 5. Flagged: 4.", review)
        self.assertIn("### rlm_b25_s1\n\nSnippets run: 0. Flagged: 0.", review)
        self.assertIn("Snippet 2 contains `lstsq`:", review)
        self.assertIn("Snippet 3 contains `fit(`, `epoch`:", review)
        self.assertIn("Snippet 4 contains `epoch`:", review)  # in any case
        self.assertIn("Snippet 5 contains `optimize`:", review)  # malformed arguments
        for flagged in (
            "np.linalg.lstsq(a, b)[0]",
            "net.fit(x, y, epochs=3)",
            "{optimize",
        ):
            self.assertIn(flagged, review)
        # Not code of `run_python_code`, or without a flagged word.
        for ignored in ("w = np.zeros(8)", "grad = 1", "call grad", "lstsq in an output"):
            self.assertNotIn(ignored, review)

    def test_the_iterating_verdict_is_met_when_proposal_6_gains_and_leads_random_search(
        self,
    ):
        text = self._report(**ITERATING_RUNS)
        criterion_a = text.split("### Criterion A")[1].split("### Criterion B")[0]

        self.assertIn(report.ITERATING_CRITERION, criterion_a)
        self.assertIn("**Met.**", criterion_a)
        self.assertIn("Proposal 6 minus proposal 1: +0.250 (needs ≥ +0.10)", criterion_a)
        self.assertIn(
            "Proposal 6 minus random search: +0.260 (needs ≥ +0.10)", criterion_a
        )
        # Reported with no threshold.
        self.assertIn("Backprop minus proposal 6: +0.170 (reported", criterion_a)

    def test_the_iterating_verdict_is_not_met_unless_both_gaps_hold(self):
        cases = {
            "gain below the margin": dict(rlm_k6_b25=[steps(0.75, 0.80)] * 3),
            "lead below the margin": dict(random_k6_b25=[steps(0.50, 0.75)] * 3),
            "random search ahead": dict(random_k6_b25=[steps(0.50, 0.85)] * 3),
            "no gain": dict(rlm_k6_b25=[steps(0.80, 0.80)] * 3),
        }
        for name, change in cases.items():
            with self.subTest(name):
                text = self._report(**{**ITERATING_RUNS, **change})
                criterion_a = text.split("### Criterion A")[1].split("### Criterion B")[0]

                self.assertIn("**Not met**", criterion_a)
                self.assertNotIn("**Met.**", criterion_a)

    def test_the_iterating_gain_is_over_the_first_proposal_of_the_same_runs(self):
        # Seeds that start from 0.4, 0.6 and 0.8 and end 0.2 higher: the gain is 0.2,
        # whatever the other conditions do.
        runs = dict(
            ITERATING_RUNS,
            rlm_k6_b25=[steps(0.4, 0.6), steps(0.6, 0.8), steps(0.8, 1.0)],
        )

        text = self._report(**CRITERION_RUNS, **runs)

        self.assertIn("Proposal 6 minus proposal 1: +0.200", text)

    def test_the_iterating_gaps_of_exactly_the_margin_are_met_for_float32_accuracies(
        self,
    ):
        # `evaluate` returns the accuracy cast to float32, like 0.5130000114440918.
        def seeds(first, last):
            proposals = [{"test_accuracy": float(np.float32(a))} for a in (first, last)]
            run = {
                "test_accuracy": proposals[-1]["test_accuracy"],
                "proposals": proposals,
            }
            return [{"seed": seed, **run} for seed in range(3)]

        not_met = [
            k
            for k in range(400, 900)
            if "**Met.**"
            not in report.iterating_verdict(
                {
                    "rlm_k6_b25": seeds((k - 100) / 1000, k / 1000),
                    "random_k6_b25": seeds(0.0, (k - 100) / 1000),
                }
            )
        ]

        self.assertEqual(not_met, [])

    def test_the_iterating_verdict_needs_three_seeds_of_both_conditions(self):
        for name, change in {
            "two seeds": dict(rlm_k6_b25=[steps(0.55, 0.80)] * 2),
            "no random search": dict(random_k6_b25=[]),
        }.items():
            with self.subTest(name):
                text = self._report(**{**ITERATING_RUNS, **change})
                criterion_a = text.split("### Criterion A")[1].split("### Criterion B")[0]

                self.assertIn("**Not decidable**", criterion_a)
                self.assertNotIn("**Met.**", criterion_a)

    def test_the_iterating_distance_to_backprop_is_left_out_without_backprop(self):
        runs = {k: v for k, v in ITERATING_RUNS.items() if k != "backprop"}

        text = self._report(**runs)

        self.assertIn("**Met.**", text.split("### Criterion A")[1])
        self.assertNotIn("Backprop minus", text)

    def test_the_solving_verdict_is_met_when_the_agent_grows_and_clears_backprop(self):
        text = self._report(**SOLVING_RUNS)
        criterion_b = text.split("### Criterion B")[1]

        self.assertIn(report.SOLVING_CRITERION, criterion_b)
        self.assertIn("**Met.**", criterion_b)
        self.assertIn("Grew in 3 of 3 seeds (needs ≥ 2)", criterion_b)
        self.assertIn("Proposal 6 minus backprop: +0.320 (needs ≥ +0.10)", criterion_b)
        self.assertIn("Proposal 6 minus random search: +0.370 (needs > 0)", criterion_b)

    def test_the_solving_verdict_is_met_when_the_agent_grows_in_exactly_two_seeds(self):
        text = self._report(parameters=(22, 7, 22), **SOLVING_RUNS)

        criterion_b = text.split("### Criterion B")[1]

        self.assertIn("**Met.**", criterion_b)
        self.assertIn("Grew in 2 of 3 seeds", criterion_b)

    def test_the_solving_verdict_is_not_met_unless_all_three_clauses_hold(self):
        cases = {
            "grew in one seed only": dict(parameters=(22, 7, 7)),
            "gap to backprop below the margin": dict(
                rlm_h1_k6_b25=[steps(0.60, 0.72)] * 3
            ),
            "random search ahead": dict(random_h1_k6_b25=[steps(0.55, 0.97)] * 3),
            "tie with random search": dict(random_h1_k6_b25=[steps(0.55, 0.95)] * 3),
        }
        for name, change in cases.items():
            with self.subTest(name):
                text = self._report(**{**SOLVING_RUNS, **change})
                criterion_b = text.split("### Criterion B")[1]

                self.assertIn("**Not met**", criterion_b)
                self.assertNotIn("**Met.**", criterion_b)

    def test_a_solving_gap_to_backprop_of_exactly_the_margin_is_met(self):
        # 0.73 - 0.63 is 0.0999... in floating point.
        runs = dict(SOLVING_RUNS, rlm_h1_k6_b25=[steps(0.60, 0.73)] * 3)

        text = self._report(**runs)

        self.assertIn("**Met.**", text.split("### Criterion B")[1])

    def test_the_solving_verdict_needs_three_seeds_of_each_condition(self):
        runs = {**SOLVING_RUNS, "backprop_h1": [0.63]}

        criterion_b = self._report(**runs).split("### Criterion B")[1]

        self.assertIn("**Not decidable**", criterion_b)
        self.assertIn("Backprop, 1 hidden unit has 1", criterion_b)

    def test_whether_the_mean_reaches_90_is_reported_apart_with_no_verdict(self):
        cases = {
            "above": (steps(0.60, 0.95), "0.950, at least 0.90"),
            "exactly": (steps(0.60, 0.90), "0.900, at least 0.90"),
            "below": (steps(0.60, 0.80), "0.800, below 0.90"),
        }
        for name, (accuracies, fact) in cases.items():
            with self.subTest(name):
                runs = dict(SOLVING_RUNS, rlm_h1_k6_b25=[accuracies] * 3)

                criterion_b = self._report(**runs).split("### Criterion B")[1]

                self.assertIn(
                    f"Reported apart, with no verdict: the mean is {fact}", criterion_b
                )
                # Met in all three: it clears backprop by 0.17 or more and grows.
                self.assertIn("**Met.**", criterion_b)

    def test_the_proposals_section_shows_the_mean_after_each_proposal_and_its_plot(self):
        results = self._results(**{**ITERATING_RUNS, **SOLVING_RUNS})

        text = self._report(results)

        self.assertIn(
            "| LM, budget 25, 6 proposals | 0.550 | 0.600 | 0.650 | 0.700 | 0.750 | 0.800 |",
            text,
        )
        self.assertIn(
            "| Random search, 1 hidden unit, budget 25, 6 proposals | 0.550 |", text
        )
        self.assertIn("![Test accuracy by number of proposals](proposals.png)", text)
        self.assertGreater((results / "proposals.png").stat().st_size, 0)

    def test_the_runs_with_proposals_count_in_the_tables_and_not_in_the_old_verdicts(
        self,
    ):
        # Runs of 6 proposals far above budget 25 would move the registered verdict.
        runs = {**CRITERION_RUNS, **ITERATING_RUNS, **GROWTH_RUNS, **SOLVING_RUNS}

        text = self._report(**runs)

        self.assertIn("| LM, budget 25, 6 proposals | 3 | 0.800 ± 0.000 |", text)
        self.assertIn(
            "| Random search, budget 25, 6 proposals | 3 | 0.540 ± 0.000 |", text
        )
        self.assertIn(
            "| LM, 1 hidden unit, budget 25, 6 proposals | s0 | 4, 2 | 7 → 22 |", text
        )
        self.assertIn("| LM, budget 25, 6 proposals | s2 | 0.0123 | 12,345 | 30 |", text)
        before = text.split("## Proposals")[0]
        self.assertIn("Budget 25 minus budget 0: +0.300", before)
        self.assertIn("Budget 25 minus random search 25: +0.200", before)
        self.assertIn("Budget 25 minus backprop: +0.170", before)

    def test_the_proposals_section_is_left_out_without_runs_with_proposals(self):
        results = self._results(**CRITERION_RUNS)

        text = self._report(results)

        self.assertNotIn("## Proposals", text)
        self.assertFalse((results / "proposals.png").exists())

    def test_the_es_is_set_against_the_lm_and_leaves_the_registered_verdicts(self):
        es = dict(es_b25=[0.7] * 3, es_k6_b25=[steps(0.50, 0.60)] * 3)
        results = self._results(**CRITERION_RUNS, **ITERATING_RUNS, **es)

        text = self._report(results)

        self.assertIn("| (1+1)-ES, budget 25 | 3 | 0.700 ± 0.000 |", text)
        self.assertIn("| (1+1)-ES, budget 25, 6 proposals | 0.500 |", text)
        self.assertIn("| budget 25 | 0.800 | 0.700 | +0.100 |", text)
        self.assertIn("| budget 25, 6 proposals | 0.800 | 0.600 | +0.200 |", text)
        # LM budget 0 has no ES counterpart.
        self.assertNotIn("| budget 0 |", text)
        self.assertIn("Budget 25 minus random search 25: +0.200", text)
        self.assertIn("Proposal 6 minus random search: +0.260", text)

    def test_the_es_section_is_left_out_without_es_runs(self):
        self.assertNotIn("(1+1)-ES", self._report(**CRITERION_RUNS))

    def _many(self, results, fixed=(), new_data=()):
        """Write the many-seed results: a list per seed, the accuracy after each proposal."""
        many = {"fixed": dict(fixed), "new_data": dict(new_data)}
        (results / "many_seeds.json").write_text(json.dumps(many))
        return results

    def test_the_many_seeds_of_a_baseline_stand_next_to_the_lm(self):
        # One seed in four reaches the mean of the LM, 0.8: three draws that average it
        # are three times that seed, once in 64.
        seeds = [[0.8], [0.6], [0.6], [0.6]] * 25
        results = self._many(self._results(**CRITERION_RUNS), {"es_b25": seeds})

        text = self._report(results)

        self.assertIn(
            "| budget 25 | 0.800 | (1+1)-ES | 0.650 ± 0.087 | 0.600 to 0.800 | 0% | 2% |",
            text,
        )
        # The registered verdict still compares with the committed three seeds.
        self.assertIn("Budget 25 minus random search 25: +0.200", text)

    def test_the_chance_counts_the_draws_at_least_as_good_as_the_lm(self):
        self.assertEqual(report.chance([0.7, 0.7, 0.7], [0.7] * 10), 1.0)
        self.assertEqual(report.chance([0.7, 0.7, 0.8], [0.7] * 10), 0.0)
        self.assertAlmostEqual(report.chance([0.9], [0.9, 0.5]), 0.5, delta=0.01)

    def _replication(self, accuracies, rate=0.05, failed_calls={}):
        results = Path(self.get_temp_dir())
        for seed, accuracy in enumerate(accuracies, 3):
            run = {"seed": seed, "test_accuracy": accuracy, "cost": 1.0}
            run |= {"total_tokens": 1, "wall_seconds": 1.0}
            run["proposals"] = [{"test_accuracy": accuracy}] * 6
            run["failed_calls"] = failed_calls.get(seed, 0)
            (results / f"{report.REPLICATION}_s{seed}.json").write_text(json.dumps(run))
        solved = round(100 * rate)
        # The weaker of the two searches must not set the rate.
        new_data = {
            "grow_h1_k6_b25": [[0.96]] * solved + [[0.8]] * (100 - solved),
            "add_h1_k6_b25": [[0.8]] * 100,
        }
        text = self._report(self._many(results, new_data=new_data))
        return text.split("## Replication of the growth")[1]

    def test_the_replication_is_met_from_two_solved_runs_in_five(self):
        for accuracies, met in (
            ([0.95, 0.96, 0.7, 0.7, 0.7], True),
            ([0.949, 0.96, 0.9, 0.9, 0.9], False),
        ):
            with self.subTest(accuracies):
                text = self._replication(accuracies)

                self.assertEqual("**Met.**" in text, met)
                self.assertEqual("**Not met**" in text, not met)

    def test_the_replication_gives_the_chance_of_the_strongest_growing_search(self):
        text = self._replication([0.97, 0.97, 0.7, 0.7, 0.7])

        self.assertIn("Solved: 2 of 5 (needs ≥ 2)", text)
        # 1 - 0.95^5 - 5 * 0.05 * 0.95^4
        self.assertIn("solves 5.0% of 100 seeds", text)
        self.assertIn("as often in 2.3% of", text)

    def test_the_replication_never_calls_a_chance_zero(self):
        text = self._replication([0.97] * 5)

        self.assertIn("as often in less than 0.1% of", text)

    def test_the_replication_does_not_judge_a_run_whose_calls_failed(self):
        text = self._replication([0.97, 0.97, 0.7, 0.7, 0.7], failed_calls={5: 2})

        self.assertIn("**Not decidable**", text)
        self.assertIn("calls failed for good in seed 5", text)
        self.assertNotIn("**Met.**", text)

    def test_the_replication_needs_its_five_seeds(self):
        text = self._replication([0.97, 0.97])

        self.assertIn("**Not decidable**: it needs the seeds 3, 4, 5, 6, 7", text)

    def test_the_replication_does_not_touch_the_registered_growth_verdict(self):
        results = self._many(self._results(**SOLVING_RUNS))
        run = json.loads((results / "rlm_h1_k6_b25_s0.json").read_text())
        for seed in report.REPLICATION_SEEDS:
            run |= {"seed": seed, "test_accuracy": 0.5}
            (results / f"{report.REPLICATION}_s{seed}.json").write_text(json.dumps(run))

        criterion_b = self._report(results).split("### Criterion B")[1]

        self.assertIn("Proposal 6 minus backprop: +0.320", criterion_b)

    def test_a_trajectory_of_several_proposals_is_reviewed_by_proposal(self):
        results = self._results(**ITERATING_RUNS)
        (results / "trajectories").mkdir()
        proposals = [
            [assistant(tool_call("net.fit(x, y)"))],
            [],  # the agent raised
            [assistant(tool_call("w = np.zeros(8)"), tool_call("grad = 1"))],
        ]
        (results / "trajectories" / "rlm_k6_b25_s0.json").write_text(
            json.dumps(proposals)
        )

        review = self._report(results).split("## Snippets flagged for manual review")[1]

        self.assertIn(
            "### rlm_k6_b25_s0, proposal 1\n\nSnippets run: 1. Flagged: 1.", review
        )
        self.assertIn(
            "### rlm_k6_b25_s0, proposal 2\n\nSnippets run: 0. Flagged: 0.", review
        )
        self.assertIn(
            "### rlm_k6_b25_s0, proposal 3\n\nSnippets run: 2. Flagged: 1.", review
        )
        self.assertIn("net.fit(x, y)", review)

    def test_a_network_answers_as_it_did_when_the_run_was_scored(self):
        name = f"{report.GROWING}.json"
        networks = json.loads((report.RESULTS / "networks" / name).read_text())
        proposals = json.loads((report.RESULTS / name).read_text())["proposals"]
        points, is_b = report.points_by_ring()

        self.assertEqual(len(networks), len(proposals))
        for network, proposal in zip(networks, proposals):
            answers_b = report.answer_gap(network, points) > 0
            self.assertAlmostEqual(
                np.mean(answers_b == is_b), proposal["test_accuracy"], places=6
            )

    def test_the_polygons_are_drawn_when_the_networks_are_saved(self):
        name = f"{report.GROWING}.json"
        results = self._results(**CRITERION_RUNS)
        (results / name).write_text((report.RESULTS / name).read_text())
        self._report(results)
        self.assertFalse((results / "polygons.png").exists())

        (results / "networks").mkdir()
        (results / "networks" / name).write_text(
            (report.RESULTS / "networks" / name).read_text()
        )
        self._report(results)
        self.assertGreater((results / "polygons.png").stat().st_size, 0)
