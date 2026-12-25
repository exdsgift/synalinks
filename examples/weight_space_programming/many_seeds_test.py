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

    def test_a_kept_network_is_measured_twice_per_proposal(self):
        # As the parent of a proposal and at the end of its epoch: at proposal 4 it rests
        # on 1,400 rows, and a child on its own 200 must gain 3 of them, not 2.
        kept = None
        for _ in range(3):
            kept = many_seeds.keep(kept, ("kept", 0.8), 200)

        self.assertEqual(kept[2], 1200)
        self.assertEqual(many_seeds.keep(kept, ("child", 0.81), 200)[0], "kept")
        self.assertEqual(many_seeds.keep(kept, ("child", 0.815), 200)[0], "child")

    def test_the_seeds_on_new_data_each_draw_their_own_rings(self):
        results = many_seeds.Path(self.get_temp_dir())

        many_seeds.main(1, 2, results)

        written = json.loads((results / "many_seeds.json").read_text())
        for key, strategy in (("grow_h1_k6_b25", "grow"), ("add_h1_k6_b25", "add")):
            with self.subTest(key):
                expected = [
                    many_seeds.run(strategy, 25, s, 1, 6, many_seeds.NEW_DATA + s)
                    for s in range(2)
                ]
                self.assertEqual(written["new_data"][key], expected)
                self.assertEqual(
                    written["fixed"][key], [many_seeds.run(strategy, 25, 0, 1, 6)]
                )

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
