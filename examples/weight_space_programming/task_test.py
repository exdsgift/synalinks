import os

import numpy as np
import task

import synalinks
from synalinks.src import testing
from synalinks.src.modules.neural_networks import keras_adapter


def records(*shapes):
    return [
        {"path": f"w{i}", "shape": list(s), "values": []} for i, s in enumerate(shapes)
    ]


def network(units, *weights):
    """The `(architecture, weights)` of a network with `units` hidden units: the hidden
    kernel and bias, then the output ones, as Keras orders them."""
    model = task.starting_network(0, hidden=units)
    model.set_weights([np.array(w, dtype="float32") for w in weights])
    return keras_adapter.to_variable(model)


def constant(bias=(0, 0)):
    """The 7-parameter network that always answers "a": half of each split."""
    return network(1, np.zeros((2, 1)), [0], np.zeros((1, 2)), bias)


def square():
    """The 22-parameter network that answers "b" outside the square of half-width 1.3."""
    hidden = [[1, -1, 0, 0], [0, 0, 1, -1]]
    return network(4, hidden, [-1.3] * 4, [[0, 10]] * 4, [0, 0])


class Scripted(synalinks.WeightSpaceProgrammer):
    """Proposes the next of `networks` at each proposal, and bills `bills` for it."""

    def __init__(self, networks, bills=(), **kwargs):
        language_model = synalinks.LanguageModel(model="ollama/mistral")
        super().__init__(language_model=language_model, **kwargs)
        self.networks, self.bills, self.parents = list(networks), list(bills), []

    async def _search(self, state):
        architecture, weights = self.networks.pop(0)
        self.parents.append(task.network_size(state.candidates["parent"]["weights"]))
        self.agent_turns += 2
        if self.bills:
            self.language_model.cumulated_cost += self.bills.pop(0)
        self.last_trajectory = [{"role": "assistant", "content": f"{self.agent_turns}"}]
        return (await self._propose(architecture, weights))["candidate_id"]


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
        self.assertEqual(task.variant(1, 6, new_data=True), "_h1_k6_new")


class RunTest(testing.TestCase):
    async def _run(self, networks, proposals, **kwargs):
        optimizer = Scripted(networks, population_size=1, **kwargs)
        return optimizer, await task.run(optimizer, 0, hidden=1, proposals=proposals)

    async def test_each_proposal_records_the_network_kept_after_it(self):
        # The third child is worse than the second network, which stays the best.
        networks = [constant(), square(), constant([1, 0])]

        optimizer, (_, _, records, _) = await self._run(networks, 3)

        self.assertEqual(
            [(r["parameters"], r["layer_widths"]) for r in records],
            [(7, [1, 2]), (22, [4, 2]), (22, [4, 2])],
        )
        self.assertEqual(records[0]["val_reward"], 0.5)
        self.assertEqual(records[0]["test_accuracy"], 0.5)
        self.assertGreater(records[1]["val_reward"], 0.9)
        self.assertGreater(records[1]["test_accuracy"], 0.9)
        self.assertEqual(records[2]["val_reward"], records[1]["val_reward"])
        self.assertEqual(records[2]["test_accuracy"], records[1]["test_accuracy"])
        # Each proposal starts from the best network so far.
        self.assertEqual(optimizer.parents, [(7, [1, 2]), (7, [1, 2]), (22, [4, 2])])

    async def test_the_result_is_the_last_proposal_and_the_start_is_kept_apart(self):
        _, (accuracy, size, records, _) = await self._run([constant(), square()], 2)

        self.assertEqual(accuracy, records[-1]["test_accuracy"])
        self.assertEqual(
            size, {"start_parameters": 7, "parameters": 22, "layer_widths": [4, 2]}
        )

    async def test_each_proposal_records_its_own_cost_and_turns_and_trajectory(self):
        bills = [0.25, 0.5, 0.125]  # exact in binary: the deltas of a running total

        _, (_, _, records, trajectories) = await self._run(
            [constant(), square(), constant([1, 0])], 3, bills=bills
        )

        self.assertEqual([r["cost"] for r in records], bills)
        self.assertEqual([r["agent_turns"] for r in records], [2, 2, 2])
        self.assertEqual(
            trajectories, [[{"role": "assistant", "content": f"{n}"}] for n in (2, 4, 6)]
        )
        self.assertEqual(
            set(records[0]),
            {"test_accuracy", "val_reward", "parameters", "layer_widths"}
            | {"cost", "agent_turns"},
        )

    async def test_a_proposal_whose_agent_raised_records_an_empty_trajectory(self):
        class Raising(Scripted):
            async def _search(self, state):
                candidate = await super()._search(state)
                self.last_trajectory = None
                return candidate

        optimizer = Raising([constant()], population_size=1)

        _, _, _, trajectories = await task.run(optimizer, 0, hidden=1)

        self.assertEqual(trajectories, [[]])

    async def test_an_optimizer_without_a_language_model_costs_nothing(self):
        optimizer = Scripted([constant(), square()], population_size=1)
        optimizer.language_model = None

        _, _, records, _ = await task.run(optimizer, 0, hidden=1, proposals=2)

        self.assertEqual([r["cost"] for r in records], [0.0, 0.0])

    async def test_one_proposal_is_the_default_and_gives_one_record(self):
        optimizer = Scripted([square()], population_size=1)

        accuracy, size, records, trajectories = await task.run(optimizer, 0, hidden=1)

        self.assertEqual(len(records), 1)
        self.assertEqual(len(trajectories), 1)
        self.assertEqual(records[0]["test_accuracy"], accuracy)
        self.assertEqual(records[0]["parameters"], size["parameters"])
