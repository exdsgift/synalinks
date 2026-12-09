import json
import os
from pathlib import Path
from unittest import mock

import guards

from synalinks.src import testing

KEY = {"OPENROUTER_API_KEY": "test-key"}
EARLIER = guards.EARLIER  # `setUp` replaces it in the module


class GuardsTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        # Nothing spent outside the temporary folders, unless a test says so.
        for name, value in (("EARLIER", ()), ("OUTSIDE_USD", 0.0)):
            patch = mock.patch.object(guards, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def _results(self, **costs):
        """A temporary results folder holding one result file per `name=cost`."""
        results = Path(self.get_temp_dir())
        for name, cost in costs.items():
            (results / f"{name}.json").write_text(json.dumps({"cost": cost}))
        return results

    def test_a_run_over_the_cap_is_refused(self):
        results = self._results(rlm_b25_n64_s0=1.5, decision=0.6)

        with self.assertRaisesRegex(SystemExit, "exceeds the \\$3.00 cap"):
            guards.check_cap(results, projected_cost=1.0, cap_usd=3.0)

    def test_a_run_up_to_the_cap_is_allowed_and_only_the_cost_of_a_result_counts(self):
        results = self._results(rlm_b25_n64_s0=1.5, decision=0.5)
        (results / "backprop_n16_s0.json").write_text(json.dumps({"seed": 0}))
        (results / "trajectories").mkdir()
        (results / "trajectories" / "rlm_b25_n64_s1.json").write_text("[]")

        guards.check_cap(results, projected_cost=1.0, cap_usd=3.0)

    def test_an_excluded_run_keeps_its_cost_in_the_cap(self):
        results = self._results(decision=0.5)
        (results / "excluded").mkdir()
        (results / "excluded" / "rlm_b25_n256_s0.json").write_text(
            json.dumps({"cost": 2.0})
        )
        # Only the result files count, not the trajectories and networks beside them.
        (results / "excluded" / "trajectories").mkdir()
        (results / "excluded" / "trajectories" / "rlm_b25_n256_s0.json").write_text("[]")

        guards.check_cap(results, projected_cost=0.5, cap_usd=3.0)
        with self.assertRaisesRegex(SystemExit, "\\$2.50 spent"):
            guards.check_cap(results, projected_cost=0.51, cap_usd=3.0)

    def test_a_result_moved_to_any_subfolder_keeps_its_cost_in_the_cap(self):
        results = self._results(decision=0.5)
        for folder in ("old", "old/older"):
            (results / folder).mkdir(parents=True, exist_ok=True)
            (results / folder / "rlm_b25_n64_s0.json").write_text(
                json.dumps({"cost": 1.0})
            )
        # What an agent and a network write is not a result, at any depth.
        for folder in ("trajectories", "old/networks"):
            (results / folder).mkdir(parents=True, exist_ok=True)
            (results / folder / "rlm_b25_n64_s0.json").write_text("[]")

        guards.check_cap(results, projected_cost=0.5, cap_usd=3.0)
        with self.assertRaisesRegex(SystemExit, "\\$2.50 spent"):
            guards.check_cap(results, projected_cost=0.51, cap_usd=3.0)

    def test_a_negative_projected_cost_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "projected cost"):
            guards.check_cap(self._results(), projected_cost=-1.0, cap_usd=3.0)

    def test_the_cap_counts_the_earlier_experiment_and_the_spend_outside_both(self):
        earlier = self._results(rlm_b25_s0=1.0)
        results = Path(self.get_temp_dir()) / "results"
        results.mkdir()
        (results / "decision.json").write_text(json.dumps({"cost": 0.5}))
        # 1.0 + 0.5 + 1.0 outside + 0.5 projected is exactly 3.0
        with (
            mock.patch.object(guards, "EARLIER", (earlier,)),
            mock.patch.object(guards, "OUTSIDE_USD", 1.0),
        ):
            guards.check_cap(results, projected_cost=0.5, cap_usd=3.0)
            with self.assertRaisesRegex(SystemExit, "\\$2.50 spent"):
                guards.check_cap(results, projected_cost=0.51, cap_usd=3.0)

    def test_the_earlier_experiment_is_the_rings_and_its_cost_is_found(self):
        (rings,) = EARLIER
        self.assertEqual(rings.parent.name, "weight_space_programming")
        self.assertGreater(guards.recorded_cost(rings), 1.0)

    def test_a_run_without_an_api_key_is_refused(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(SystemExit, "OPENROUTER_API_KEY"),
        ):
            guards.check_api_key("openrouter/test")

    def test_the_key_is_the_one_of_the_model_provider(self):
        with mock.patch.dict(os.environ, KEY, clear=True):
            guards.check_api_key("openrouter/test")
            with self.assertRaisesRegex(SystemExit, "ANTHROPIC_API_KEY"):
                guards.check_api_key("anthropic/test")
            with self.assertRaisesRegex(SystemExit, "Unsupported provider `gemini`"):
                guards.check_api_key("gemini/test")
