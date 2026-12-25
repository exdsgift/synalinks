import json

import many_draws
import numpy as np

from synalinks.src import testing


class ManyDrawsTest(testing.TestCase):
    def test_the_numpy_backprop_gives_a_committed_result(self):
        recorded = json.loads(
            (many_draws.RESULTS / "backprop_scaled_n16_s1.json").read_text()
        )

        accuracy = many_draws.backprop(1, 16, scaled=True)

        self.assertAlmostEqual(accuracy, recorded["test_accuracy"], places=6)

    def test_logistic_regression_puts_the_border_between_the_classes(self):
        x = np.array([[0.0], [1.0], [3.0], [4.0]])
        y = np.array([0, 0, 1, 1])

        predict = many_draws.logistic_regression(x, y)

        np.testing.assert_array_equal(predict(np.array([[1.9], [2.1]])), [0, 1])

    def test_a_class_missing_from_the_rows_is_never_predicted(self):
        predict = many_draws.logistic_regression(
            np.array([[0.0], [1.0]]), np.array([1, 1])
        )

        np.testing.assert_array_equal(predict(np.array([[-9.0], [9.0]])), 1)

    def test_logistic_regression_trains_on_the_training_rows_of_the_seed(self):
        train, _ = many_draws.task.labelled_data(1, 16)
        x, y = many_draws.arrays(many_draws.task.test_data())
        predict = many_draws.logistic_regression(*many_draws.arrays(train))

        self.assertAlmostEqual(
            many_draws.job(("logistic", 1, 16)), np.mean(predict(x) == y), places=6
        )

    def test_the_written_networks_score_as_recorded_on_the_test_rows(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                name = f"rlm_b0_n64_s{seed}"
                recorded = json.loads((many_draws.RESULTS / f"{name}.json").read_text())

                on_test, on_all = many_draws.written_network(name)

                self.assertAlmostEqual(on_test, recorded["test_accuracy"], places=6)
                self.assertGreater(on_all, 0.9)
