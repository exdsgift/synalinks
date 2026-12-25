import copy
import json
import os
from pathlib import Path
from unittest import mock

import replay
import run_rlm
import task
from run_rlm_test import GROW
from run_rlm_test import KEY
from run_rlm_test import SNIPPETS
from run_rlm_test import Response

from synalinks.src import testing
from synalinks.src.optimizers.weight_space_programmer_test import scripted_agent

NAME = "rlm_h1_k2_new_b25_s3"


class ReplayTest(testing.TestCase):
    async def _recorded(self):
        """A run on new data, of two proposals: the first one grows the start."""
        results = Path(self.get_temp_dir())
        script = scripted_agent(["\n".join(GROW), *SNIPPETS])
        with (
            mock.patch.dict(os.environ, KEY),
            mock.patch("litellm.acompletion", side_effect=[Response(r) for r in script]),
        ):
            await run_rlm.main(
                *(25, 3, "openrouter/test", 1.0, 30.0, results),
                hidden=1,
                proposals=2,
                new_data=True,
            )
        (results / "networks" / f"{NAME}.json").unlink()
        return results

    async def test_a_replay_saves_the_network_kept_after_each_proposal(self):
        results = await self._recorded()

        with mock.patch.object(task, "make_data", wraps=task.make_data) as make_data:
            await replay.main(NAME, results)

        make_data.assert_called_once_with(3)
        networks = json.loads((results / "networks" / f"{NAME}.json").read_text())
        recorded = json.loads((results / f"{NAME}.json").read_text())["proposals"]
        self.assertEqual(
            [task.network_size(n["weights"]) for n in networks],
            [(p["parameters"], p["layer_widths"]) for p in recorded],
        )
        self.assertEqual(recorded[0]["layer_widths"], [3, 2])

    async def test_a_run_that_does_not_replay_writes_nothing(self):
        results = await self._recorded()
        path = results / f"{NAME}.json"
        recorded = json.loads(path.read_text())
        recorded["proposals"][1]["test_accuracy"] += 0.001
        path.write_text(json.dumps(recorded))

        with self.assertRaisesRegex(SystemExit, "Proposal 2"):
            await replay.main(NAME, results)

        self.assertEqual(list((results / "networks").iterdir()), [])

    def test_a_replay_is_checked_beyond_the_network_it_keeps(self):
        # Proposal 5 of this run kept the network of proposal 4: only its turns tell a
        # replay from an agent that failed.
        recorded = json.loads((run_rlm.RESULTS / "rlm_h1_k6_b25_s0.json").read_text())
        replay.check("run", recorded, recorded)

        turns = copy.deepcopy(recorded)
        turns["proposals"][4]["agent_turns"] = 0
        evaluations = {**recorded, "evaluations_used": 149}
        for replayed, pattern in (
            (turns, "Proposal 5 of run .* agent_turns is 0"),
            (evaluations, "The total of run .* evaluations_used is 149"),
        ):
            with (
                self.subTest(pattern=pattern),
                self.assertRaisesRegex(SystemExit, pattern),
            ):
                replay.check("run", replayed, recorded)
