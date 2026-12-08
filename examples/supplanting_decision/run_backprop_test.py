import json
import subprocess
import sys
from pathlib import Path

from synalinks.src import testing

FOLDER = Path(__file__).parent


def run_backprop(n, seed, results):
    """Run `main` in a process of its own: it binds Keras to the jax backend."""
    code = (
        "import sys; from pathlib import Path; import run_backprop; "
        "run_backprop.main(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))"
    )
    subprocess.run(
        [sys.executable, "-c", code, str(n), str(seed), str(results)],
        cwd=FOLDER,
        check=True,
    )
    return json.loads((results / f"backprop_n{n}_s{seed}.json").read_text())


class RunBackpropTest(testing.TestCase):
    def test_a_run_trains_on_every_labelled_row_and_keeps_the_best_rate_on_validation(
        self,
    ):
        results = Path(self.get_temp_dir())

        result = run_backprop(369, 0, results)

        self.assertEqual(
            set(result),
            {"n", "seed", "learning_rate", "validation_accuracy", "wall_seconds"}
            | {"test_accuracy", "test_balanced_accuracy", "test_scores"},
        )
        self.assertEqual((result["n"], result["seed"]), (369, 0))
        rates = result["validation_accuracy"]
        # `max` keeps the first of a tie: the lowest rate.
        best = max(rates, key=rates.get)
        self.assertEqual(float(best), result["learning_rate"])
        # Every rate has its test scores beside its validation accuracy, and the result
        # reports those of the chosen one.
        self.assertEqual(set(result["test_scores"]), set(rates))
        for score in ("test_accuracy", "test_balanced_accuracy"):
            self.assertEqual(result["test_scores"][best][score], result[score])
        # The labels follow the features: the test set is 62.5% benign, and 185 rows
        # teach a network far more than that.
        self.assertGreater(result["test_accuracy"], 0.7)
        self.assertGreater(result["test_balanced_accuracy"], 0.6)

    def test_a_result_is_never_overwritten(self):
        results = Path(self.get_temp_dir())
        path = results / "backprop_n16_s0.json"
        path.write_text("{}")

        with self.assertRaises(subprocess.CalledProcessError):
            run_backprop(16, 0, results)

        self.assertEqual(path.read_text(), "{}")
