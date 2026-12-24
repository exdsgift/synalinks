import json
import subprocess
import sys
from pathlib import Path

from synalinks.src import testing

FOLDER = Path(__file__).parent


def run_backprop(n, seed, results, scaled=False):
    """Run `main` in a process of its own: it binds Keras to the jax backend."""
    code = (
        "import sys; from pathlib import Path; import run_backprop; "
        "run_backprop.main("
        f"int(sys.argv[1]), int(sys.argv[2]), {scaled}, Path(sys.argv[3]))"
    )
    subprocess.run(
        [sys.executable, "-c", code, str(n), str(seed), str(results)],
        cwd=FOLDER,
        check=True,
    )
    name = "backprop_scaled" if scaled else "backprop"
    return json.loads((results / f"{name}_n{n}_s{seed}.json").read_text())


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

    def test_a_scaled_run_trains_on_the_documented_ranges_beside_the_raw_one(self):
        results = Path(self.get_temp_dir())
        (results / "backprop_n369_s0.json").write_text("{}")  # not its file

        result = run_backprop(369, 0, results, scaled=True)

        self.assertGreater(result["test_accuracy"], 0.9)
        self.assertEqual((results / "backprop_n369_s0.json").read_text(), "{}")

    def test_scaled_features_run_from_0_to_1(self):
        # The documented ranges are those of the 569 rows, rounded to three decimals.
        code = (
            "import json, run_backprop as b; "
            "data = b.task._data(range(569)); "
            "x = b.arrays(data, scaled=True)[0]; "
            "print(json.dumps([x.min(axis=0).tolist(), x.max(axis=0).tolist()]))"
        )
        output = subprocess.run(
            [sys.executable, "-c", code], cwd=FOLDER, check=True, stdout=subprocess.PIPE
        ).stdout

        low, high = json.loads(output)

        for column, (a, b) in enumerate(zip(low, high, strict=True)):
            with self.subTest(column=column):
                self.assertAlmostEqual(a, 0.0, delta=0.02)
                self.assertAlmostEqual(b, 1.0, delta=0.02)

    def test_a_result_is_never_overwritten(self):
        results = Path(self.get_temp_dir())
        path = results / "backprop_n16_s0.json"
        path.write_text("{}")

        with self.assertRaises(subprocess.CalledProcessError):
            run_backprop(16, 0, results)

        self.assertEqual(path.read_text(), "{}")
