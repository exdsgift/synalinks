import json

import many_seeds
import numpy as np
import task

from synalinks.src import testing


class ManySeedsTest(testing.TestCase):
    def test_the_numpy_copy_gives_every_committed_result(self):
        # The test accuracy of each random search and (1+1)-ES run of `results/`.
        self.assertEqual(many_seeds.check(many_seeds.RESULTS), 36)

    def test_a_result_that_the_copy_does_not_give_stops_the_script(self):
        results = many_seeds.Path(self.get_temp_dir())
        wrong = {"budget": 10, "seed": 0, "test_accuracy": 0.9}
        (results / "random_b10_s0.json").write_text(json.dumps(wrong))

        with self.assertRaisesRegex(SystemExit, "random_b10_s0"):
            many_seeds.check(results)

    def test_a_new_unit_leaves_the_others_as_they_are(self):
        start = many_seeds.start(0, 1)

        kernel, bias, out_kernel, out_bias = many_seeds.add_unit(
            start, np.random.default_rng(0)
        )

        self.assertEqual(kernel.shape, (2, 2))
        self.assertEqual(out_kernel.shape, (2, 2))
        np.testing.assert_array_equal(kernel[:, :1], start[0])
        np.testing.assert_array_equal(bias[:1], start[1])
        np.testing.assert_array_equal(out_kernel[:1], start[2])
        np.testing.assert_array_equal(out_bias, start[3])

    def test_the_searches_that_add_units_pass_the_ceiling_of_one_unit(self):
        # One ReLU unit draws one line: 0.631 at best on the rings, plus the test noise.
        def best(strategy):
            return max(many_seeds.run(strategy, 25, s, 1, 6)[-1] for s in range(5))

        self.assertLess(best("es"), 0.68)
        self.assertGreater(best("grow"), 0.75)
        self.assertGreater(best("add"), 0.75)

    def test_new_data_is_another_draw_of_the_same_rings(self):
        def points(seed):
            return many_seeds.arrays(seed)[0][0]

        np.testing.assert_array_equal(points(task.DATA_SEED), points(task.DATA_SEED))
        self.assertFalse(np.array_equal(points(task.DATA_SEED), points(3)))
