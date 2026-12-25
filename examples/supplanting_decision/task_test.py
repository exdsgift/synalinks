import re
from collections import Counter

import numpy as np
import task

from synalinks.src import testing


def labels(y):
    return [row.label for row in y]


class DataTest(testing.TestCase):
    def test_the_test_set_is_stratified_fixed_and_shared_by_every_seed(self):
        x, y = task.test_data()

        self.assertEqual(len(x), 200)
        # 200 * 212 / 569 = 74.5 malignant rows: the proportion of the dataset.
        self.assertEqual(Counter(labels(y)), {"malignant": 75, "benign": 125})
        self.assertEqual(task.test_data()[0][0].get_json(), x[0].get_json())

    def test_the_labelled_rows_split_in_halves_and_never_touch_the_test_set(self):
        test = {tuple(row.get_json().values()) for row in task.test_data()[0]}
        for n in (16, 64, 256, 369):
            with self.subTest(n=n):
                (x_train, y_train), (x_val, y_val) = task.labelled_data(0, n)

                self.assertEqual((len(x_train), len(y_train)), (n // 2, n // 2))
                self.assertEqual((len(x_val), len(y_val)), (n - n // 2, n - n // 2))
                rows = {tuple(row.get_json().values()) for row in (*x_train, *x_val)}
                self.assertEqual(len(rows), n)  # no row twice
                self.assertFalse(rows & test)

    def test_a_seed_draws_the_same_rows_again_and_other_seeds_other_rows(self):
        def first_row(seed):
            return task.labelled_data(seed, 16)[0][0][0].get_json()

        self.assertEqual(first_row(0), first_row(0))
        self.assertNotEqual(first_row(0), first_row(1))

    def test_every_labelled_row_is_one_of_the_369_rows_left(self):
        (x_train, _), (x_val, _) = task.labelled_data(0, 369)

        self.assertEqual(len(x_train) + len(x_val), 369)

    def test_more_labels_than_rows_left_are_refused(self):
        with self.assertRaisesRegex(ValueError, "370"):
            task.labelled_data(0, 370)

    def test_the_rows_lie_in_the_ranges_the_field_descriptions_document(self):
        properties = task.Features.get_schema()["properties"]
        rows = [r.get_json() for r in task.test_data()[0]]
        (x_train, _), (x_val, _) = task.labelled_data(0, 369)
        rows += [r.get_json() for r in (*x_train, *x_val)]
        self.assertEqual(len(properties), 10)
        for name, node in properties.items():
            with self.subTest(name):
                number = r"(\d+(?:\.\d+)?)"
                match = re.search(f"range {number} to {number}", node["description"])
                low, high = map(float, match.groups())
                values = [row[name] for row in rows]
                # `DESCR` rounds its table to three decimals: 0.04996 is shown as 0.05.
                self.assertGreaterEqual(min(values), low - 0.0005)
                self.assertLessEqual(max(values), high + 0.0005)

    def test_the_diagnosis_labels_are_in_the_order_of_the_output_units(self):
        self.assertEqual(task.LABELS, ("malignant", "benign"))
        self.assertEqual(
            task.Diagnosis.get_schema()["properties"]["label"]["enum"], list(task.LABELS)
        )


class ScoresTest(testing.TestCase):
    def test_accuracy_and_balanced_accuracy_count_a_missing_prediction_as_a_miss(self):
        truth = ["malignant"] * 2 + ["benign"] * 6
        predictions = ["malignant", None] + ["benign"] * 5 + ["malignant"]

        scores = task.scores(truth, predictions)

        self.assertAlmostEqual(scores["test_accuracy"], 6 / 8)
        # recall 1/2 on malignant, 5/6 on benign
        self.assertAlmostEqual(scores["test_balanced_accuracy"], (1 / 2 + 5 / 6) / 2)


class NetworkTest(testing.TestCase):
    def test_the_starting_network_has_106_parameters_and_is_the_same_for_a_seed(self):
        first = task.starting_network(0)

        self.assertEqual(first.count_params(), 106)
        self.assertEqual(first.input_shape, (None, 10))
        self.assertEqual(first.output_shape, (None, 2))
        for a, b in zip(first.get_weights(), task.starting_network(0).get_weights()):
            np.testing.assert_array_equal(a, b)

    async def test_the_program_predicts_a_label_per_row_and_times_each_call(self):
        program = await task.build_program(0)
        x, y = task.test_data()

        predictions, seconds = await task.predict(program, x[:5], "label")

        self.assertEqual(len(predictions), 5)
        self.assertTrue(set(predictions) <= set(task.LABELS))
        self.assertEqual(len(seconds), 5)
        self.assertTrue(all(s > 0 for s in seconds))

    async def test_the_network_description_carries_the_field_descriptions(self):
        program = await task.build_program(0)
        description = program.trainable_variables[0].description

        for name, node in task.Features.get_schema()["properties"].items():
            self.assertIn(f"- {name}: {node['description']}", description)

    async def test_a_call_that_outputs_nothing_predicts_none(self):
        async def program(row):
            return None

        predictions, seconds = await task.predict(program, [0, 1], "label")

        self.assertEqual(predictions, [None, None])
        self.assertEqual(len(seconds), 2)
