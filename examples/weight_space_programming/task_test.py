import os

import task

from synalinks.src import testing


def records(*shapes):
    return [
        {"path": f"w{i}", "shape": list(s), "values": []} for i, s in enumerate(shapes)
    ]


class TaskTest(testing.TestCase):
    def test_the_default_start_is_the_42_parameter_network(self):
        os.environ.setdefault("KERAS_BACKEND", "numpy")

        self.assertEqual(task.starting_network(0).count_params(), 42)
        self.assertEqual(task.starting_network(0, hidden=1).count_params(), 7)

    def test_the_start_widths_of_the_capacity_table_have_its_parameter_counts(self):
        os.environ.setdefault("KERAS_BACKEND", "numpy")

        counts = {
            h: task.starting_network(0, hidden=h).count_params() for h in (1, 2, 3, 4, 8)
        }

        self.assertEqual(counts, {1: 7, 2: 12, 3: 17, 4: 22, 8: 42})

    def test_a_network_size_is_its_parameter_count_and_its_layer_widths(self):
        weights = records((2, 8), (8,), (8, 2), (2,))

        self.assertEqual(task.network_size(weights), (42, [8, 2]))
        self.assertEqual(
            task.network_size(records((2, 4), (4,), (4, 3), (3,), (3, 2), (2,))),
            (4 * 2 + 4 + 4 * 3 + 3 + 3 * 2 + 2, [4, 3, 2]),
        )

    def test_a_file_name_tag_marks_every_start_but_the_default(self):
        self.assertEqual(task.variant(task.HIDDEN), "")
        self.assertEqual(task.variant(1), "_h1")
