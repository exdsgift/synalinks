import json
import subprocess
import sys
from pathlib import Path

from synalinks.src import testing

# `run_backprop` binds Keras to jax when it is imported: a process of its own keeps that
# away from the tests that run on numpy.
SCRIPT = """
import json, sys
from pathlib import Path

import run_backprop

run_backprop.EPOCHS = 1
sizes = []
start = run_backprop.task.starting_network


def spy(seed, hidden=8):
    network = start(seed, hidden)
    sizes.append(network.count_params())
    return network


run_backprop.task.starting_network = spy
args = run_backprop.parse_args(["--seed", "1", "--hidden", "2"])
run_backprop.main(args.seed, args.hidden, Path(sys.argv[1]))
print(json.dumps(sizes))
"""


class RunBackpropTest(testing.TestCase):
    def test_the_hidden_units_set_the_start_network_and_tag_the_result_file(self):
        results = Path(self.get_temp_dir())

        run = subprocess.run(
            [sys.executable, "-c", SCRIPT, str(results)],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )

        self.assertEqual(json.loads(run.stdout.splitlines()[-1]), [12])  # 2 hidden units
        self.assertEqual(
            [f.name for f in results.glob("*.json")], ["backprop_h2_s1.json"]
        )
