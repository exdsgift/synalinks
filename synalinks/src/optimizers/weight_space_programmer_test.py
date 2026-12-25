# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import asyncio
import json
import os
from typing import Literal
from unittest import mock

import numpy as np
import pytest

from synalinks.src import backend
from synalinks.src import optimizers
from synalinks.src import testing
from synalinks.src.backend import DataModel
from synalinks.src.backend import Trainable
from synalinks.src.initializers import Empty
from synalinks.src.metrics.lm_metrics import OptimizerTotalTokens
from synalinks.src.modules.agents.rlm_agent import RecursiveLanguageModelAgent
from synalinks.src.modules.core.input_module import Input
from synalinks.src.modules.language_models import LanguageModel
from synalinks.src.modules.neural_networks import keras_adapter
from synalinks.src.modules.neural_networks.neural_network import NeuralNetwork
from synalinks.src.optimizers.weight_space_programmer import WSP_INSTRUCTIONS
from synalinks.src.optimizers.weight_space_programmer import WeightSpaceProgrammer
from synalinks.src.programs.program import Program
from synalinks.src.rewards.exact_match import ExactMatch
from synalinks.src.sandboxes.mirage_sandbox import MirageSandbox

# Skip guard: Keras, jax and scipy come with the optional `synalinks[neural]` extra.
# Keras binds its backend when it is imported, so the environment is restored right
# after: a lingering KERAS_BACKEND would let other test modules import a real Keras
# where they expect none (keras_tuner_utils_test).
with mock.patch.dict(os.environ):
    os.environ.setdefault("KERAS_BACKEND", "numpy")
    pytest.importorskip("jax")
    pytest.importorskip("scipy")
    try:
        keras = keras_adapter._keras()
    except ImportError:
        pytest.skip("synalinks[neural] is not installed", allow_module_level=True)


class Point(DataModel):
    x: float
    y: float


class Label(DataModel):
    label: Literal["low", "high"]


class Estimate(DataModel):
    value: float


class Count(DataModel):
    a: int
    b: int


class Other(Trainable):
    note: str = ""


# The task: "low" when x > y. The kernels below are what the network is worth on
# the four training samples: `RIGHT` gets all of them, `HALF` only the "low" ones
# (it always answers "low"), `WRONG` none.
RIGHT = [[1, 0], [0, 1]]
HALF = [[1, 1], [0, 0]]
WRONG = [[0, 1], [1, 0]]

TRAIN_X = np.array(
    [Point(x=0.9, y=0.1), Point(x=0.8, y=0.2), Point(x=0.1, y=0.9), Point(x=0.2, y=0.8)],
    dtype="object",
)
TRAIN_Y = np.array(
    [Label(label="low"), Label(label="low"), Label(label="high"), Label(label="high")],
    dtype="object",
)


def _linear(kernel, name="linear"):
    """A single `Dense` layer with the given kernel and no bias.

    Every layer and `Input` is named: Keras numbers auto-generated names across the
    models of one process, so unnamed identical networks would differ.
    """
    model = keras.Sequential(
        [
            keras.Input((2,), name="features"),
            keras.layers.Dense(np.shape(kernel)[1], use_bias=False, name="dense"),
        ],
        name=name,
    )
    model.set_weights([np.asarray(kernel, dtype="float32")])
    return model


async def _program(kernel=HALF, optimizer=None, data_model=Label):
    """A program holding one `NeuralNetwork`, compiled with the optimizer."""
    inputs = Input(data_model=Point)
    network = NeuralNetwork(
        model=_linear(kernel),
        data_model=data_model,
        name="nn",
        description="Tell low from high.",
    )
    outputs = await network(inputs)
    program = Program(inputs=inputs, outputs=outputs, name="program")
    program.compile(reward=ExactMatch(), optimizer=optimizer or WeightSpaceProgrammer())
    return program, network


class WeightSpaceProgrammerConstructionTest(testing.TestCase):
    def test_rejects_a_negative_budget(self):
        with self.assertRaisesRegex(ValueError, "max_evaluations"):
            WeightSpaceProgrammer(max_evaluations=-1)

    def test_rejects_a_max_iterations_that_is_not_a_non_negative_int(self):
        for max_iterations in (1.5, "3", -1):
            with self.subTest(max_iterations=max_iterations):
                with self.assertRaisesRegex(ValueError, "max_iterations"):
                    WeightSpaceProgrammer(max_iterations=max_iterations)

    def test_rejects_a_timeout_that_is_not_positive(self):
        for timeout in (0, -1, "60"):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(ValueError, "timeout"):
                    WeightSpaceProgrammer(timeout=timeout)

    def test_optimizers_get_builds_an_instance_from_either_spelling(self):
        for identifier in ("weight_space_programmer", "WeightSpaceProgrammer"):
            with self.subTest(identifier=identifier):
                self.assertIsInstance(optimizers.get(identifier), WeightSpaceProgrammer)

    def test_a_model_id_is_resolved_and_kept_on_the_optimizer(self):
        optimizer = WeightSpaceProgrammer(language_model="openai/gpt-4o-mini")

        self.assertIsInstance(optimizer.language_model, LanguageModel)
        self.assertEqual(optimizer.language_model.model, "openai/gpt-4o-mini")

    def test_no_language_model_is_kept_as_none(self):
        self.assertIsNone(WeightSpaceProgrammer().language_model)

    def test_the_config_round_trips(self):
        optimizer = WeightSpaceProgrammer(
            language_model=LanguageModel(model="openai/gpt-4o-mini"),
            max_evaluations=3,
            max_iterations=7,
            timeout=2.5,
            population_size=4,
            name="programmer",
        )

        restored = WeightSpaceProgrammer.from_config(optimizer.get_config())

        self.assertEqual(restored.get_config(), optimizer.get_config())
        self.assertEqual(restored.language_model.model, "openai/gpt-4o-mini")
        self.assertEqual(
            (restored.max_evaluations, restored.max_iterations, restored.timeout),
            (3, 7, 2.5),
        )
        self.assertEqual((restored.population_size, restored.name), (4, "programmer"))

    def test_the_config_without_a_language_model_round_trips(self):
        optimizer = WeightSpaceProgrammer()

        restored = WeightSpaceProgrammer.from_config(optimizer.get_config())

        self.assertIsNone(restored.language_model)


class WeightSpaceProgrammerBuildTest(testing.TestCase):
    async def test_build_maps_the_network_variable_to_its_module_without_an_lm(self):
        program, network = await _program()
        optimizer = program.optimizer
        tracked = list(optimizer._modules)

        await optimizer.build(program.trainable_variables)

        self.assertTrue(optimizer.built)
        self.assertEqual(optimizer._modules, tracked)

    async def test_build_raises_without_a_network_variable(self):
        program, _ = await _program()
        other = backend.Variable(
            initializer=Empty(data_model=Other), data_model=Other, name="other"
        )

        with self.assertRaisesRegex(ValueError, "KerasNetwork"):
            await program.optimizer.build([other])

    async def test_build_raises_when_a_network_variable_has_no_owning_module(self):
        program, _ = await _program()
        orphan = NeuralNetwork(
            model=_linear(HALF, name="orphan"), data_model=Label, name="orphan"
        ).state

        with self.assertRaisesRegex(ValueError, "orphan"):
            await program.optimizer.build([orphan])


class Scripted(WeightSpaceProgrammer):
    """Drives the `_search` seam with a test script instead of an LM."""

    def __init__(self, script, **kwargs):
        super().__init__(**kwargs)
        self._script = script

    async def _search(self, state):
        return await self._script(self, state)


def _script(*, propose=(), evaluate=(), returns=None):
    """A search that proposes the kernels, evaluates the ids, then returns an id."""

    async def script(optimizer, state):
        for kernel in propose:
            await optimizer._propose(*_network(kernel))
        for candidate_id in evaluate:
            await optimizer._evaluate(candidate_id)
        return returns

    return script


def _network(kernel):
    """The architecture and weight records that a proposal sends for the kernel."""
    return keras_adapter.to_variable(_linear(kernel))


def _kernel(variable):
    """The kernel that a `KerasNetwork` variable holds."""
    (record,) = variable.get("weights")
    return np.reshape(record["values"], record["shape"]).tolist()


async def _step(program, x=TRAIN_X, y=TRAIN_Y, rewards=(0.5, 0.5, 0.5, 0.5)):
    """One proposal, the way `optimize` runs it after scoring the training batch."""
    optimizer = program.optimizer
    variables = program.trainable_variables
    await optimizer.build(variables)
    await optimizer.propose_new_candidates(
        0, variables, x=x, y=y, y_pred=None, rewards=list(rewards), training=True
    )


class WeightSpaceProgrammerProposeTest(testing.TestCase):
    async def test_every_valid_candidate_gets_the_next_id_duplicates_included(self):
        seen = {}

        async def script(optimizer, state):
            seen["ids"] = [
                (await optimizer._propose(*_network(kernel)))["candidate_id"]
                for kernel in (RIGHT, RIGHT, WRONG)
            ]
            seen["state"] = state

        program, _ = await _program(optimizer=Scripted(script))
        await _step(program)

        state = seen["state"]
        self.assertEqual(seen["ids"], ["c1", "c2", "c3"])
        self.assertEqual(set(state.candidates), {"parent", "c1", "c2", "c3"})
        self.assertEqual(state.last_valid, "c3")

    async def test_a_candidate_is_stored_with_a_sorted_architecture_and_float32_values(
        self,
    ):
        architecture, weights = _network(RIGHT)
        config = json.loads(architecture)
        unsorted = json.dumps(dict(reversed(list(config.items()))), indent=2)
        weights = [{**weights[0], "values": [0.1, 0.2, 0.3, 0.4]}]
        seen = {}

        async def script(optimizer, state):
            await optimizer._propose(unsorted, weights)
            seen["candidate"] = state.candidates["c1"]

        program, _ = await _program(optimizer=Scripted(script))
        await _step(program)

        candidate = seen["candidate"]
        self.assertEqual(candidate["architecture"], architecture)
        self.assertEqual(
            candidate["weights"][0]["values"],
            [
                0.10000000149011612,
                0.20000000298023224,
                0.30000001192092896,
                0.4000000059604645,
            ],
        )

    async def test_an_invalid_candidate_is_rejected_for_free(self):
        seen = {}

        async def script(optimizer, state):
            seen["result"] = await optimizer._propose("not json", [])
            seen["state"] = state

        optimizer = Scripted(script)
        program, _ = await _program(optimizer=optimizer)
        await _step(program)

        self.assertIn("error", seen["result"])
        self.assertEqual(optimizer.rejected_candidates, 1)
        self.assertEqual(optimizer.evaluations_used, 0)
        self.assertEqual(set(seen["state"].candidates), {"parent"})
        self.assertIsNone(seen["state"].last_valid)

    async def test_a_candidate_is_validated_with_the_limits_of_the_module(self):
        architecture, weights = _network(RIGHT)

        async def script(optimizer, state):
            await optimizer._propose(architecture, weights)

        program, _ = await _program(optimizer=Scripted(script))
        with mock.patch.object(
            keras_adapter, "build_network", wraps=keras_adapter.build_network
        ) as build:
            await _step(program)

        build.assert_called_once_with(architecture, weights, 2, 2, 10_000)

    async def test_the_65th_candidate_is_refused_and_counted(self):
        architecture, weights = _network(RIGHT)
        results = []

        async def script(optimizer, state):
            for _ in range(65):
                results.append(await optimizer._propose(architecture, weights))

        optimizer = Scripted(script)
        program, _ = await _program(optimizer=optimizer)
        await _step(program)

        self.assertEqual(results[63], {"candidate_id": "c64"})
        self.assertIn("error", results[64])
        self.assertEqual(optimizer.rejected_candidates, 1)

    async def test_an_exception_inside_build_network_comes_back_as_an_error(self):
        architecture, weights = _network(RIGHT)
        seen = {}

        async def script(optimizer, state):
            seen["result"] = await optimizer._propose(architecture, weights)

        optimizer = Scripted(script)
        program, _ = await _program(optimizer=optimizer)
        with mock.patch.object(
            keras_adapter, "build_network", side_effect=RuntimeError("boom")
        ):
            await _step(program)

        self.assertEqual(seen["result"], {"error": "RuntimeError: boom"})
        self.assertEqual(optimizer.rejected_candidates, 1)

    async def test_the_host_tools_return_an_error_outside_a_proposal(self):
        optimizer = WeightSpaceProgrammer()

        self.assertIn("error", await optimizer._propose("{}", []))
        self.assertIn("error", await optimizer._evaluate("parent"))


class WeightSpaceProgrammerEvaluateTest(testing.TestCase):
    async def test_the_budget_ends_the_program_runs(self):
        results = []

        async def script(optimizer, state):
            for _ in range(3):
                results.append(await optimizer._evaluate("parent"))

        optimizer = Scripted(script, max_evaluations=2)
        program, _ = await _program(optimizer=optimizer)
        with mock.patch.object(
            program, "predict_on_batch", wraps=program.predict_on_batch
        ) as predict:
            await _step(program)

        self.assertEqual(predict.call_count, 2)
        self.assertEqual([r.get("reward") for r in results[:2]], [0.5, 0.5])
        self.assertEqual(results[2], {"error": "evaluation budget exhausted"})
        self.assertEqual(optimizer.evaluations_used, 2)

    async def test_a_zero_budget_rejects_every_call(self):
        results = []

        async def script(optimizer, state):
            results.append(await optimizer._evaluate("parent"))

        optimizer = Scripted(script, max_evaluations=0)
        program, _ = await _program(optimizer=optimizer)
        with mock.patch.object(
            program, "predict_on_batch", wraps=program.predict_on_batch
        ) as predict:
            await _step(program)

        self.assertEqual(results, [{"error": "evaluation budget exhausted"}])
        predict.assert_not_called()
        self.assertEqual(optimizer.evaluations_used, 0)

    async def test_an_unknown_id_costs_nothing(self):
        results = []

        async def script(optimizer, state):
            results.append(await optimizer._evaluate("c9"))
            results.append(await optimizer._evaluate("parent"))

        optimizer = Scripted(script, max_evaluations=1)
        program, _ = await _program(optimizer=optimizer)
        await _step(program)

        self.assertIn("error", results[0])
        self.assertEqual(results[1]["reward"], 0.5)
        self.assertEqual(optimizer.evaluations_used, 1)

    async def test_the_parent_can_be_evaluated_without_being_proposed(self):
        results = []

        async def script(optimizer, state):
            results.append(await optimizer._evaluate("parent"))

        optimizer = Scripted(script)
        program, _ = await _program(optimizer=optimizer)
        await _step(program)

        self.assertEqual(results[0]["reward"], 0.5)
        self.assertEqual(optimizer.rejected_candidates, 0)

    async def test_a_candidate_is_scored_by_the_mean_of_its_per_sample_rewards(self):
        results = {}

        async def script(optimizer, state):
            for name, kernel in (("right", RIGHT), ("wrong", WRONG)):
                candidate = await optimizer._propose(*_network(kernel))
                results[name] = await optimizer._evaluate(candidate["candidate_id"])

        program, _ = await _program(optimizer=Scripted(script))
        await _step(program)

        self.assertEqual(results["right"]["reward"], 1.0)
        self.assertEqual(results["wrong"]["reward"], 0.0)

    async def test_the_candidate_is_swapped_in_for_the_run_and_the_variable_restored(
        self,
    ):
        seen = {}

        async def script(optimizer, state):
            candidate = await optimizer._propose(*_network(RIGHT))
            await optimizer._evaluate(candidate["candidate_id"])
            seen["after"] = _kernel(state.variable)

        program, network = await _program(optimizer=Scripted(script))
        predict_on_batch = program.predict_on_batch

        async def predict(x, training=False):
            seen["during"] = _kernel(network.state)
            return await predict_on_batch(x, training=training)

        with mock.patch.object(program, "predict_on_batch", side_effect=predict):
            await _step(program)

        self.assertEqual(seen["during"], RIGHT)
        self.assertEqual(seen["after"], HALF)

    async def test_the_run_uses_the_training_batch_in_inference_mode(self):
        async def script(optimizer, state):
            await optimizer._evaluate("parent")

        program, _ = await _program(optimizer=Scripted(script))
        with mock.patch.object(
            program, "predict_on_batch", wraps=program.predict_on_batch
        ) as predict:
            await _step(program)

        predict.assert_awaited_once()
        self.assertIs(predict.call_args.kwargs["x"], TRAIN_X)
        self.assertIs(predict.call_args.kwargs["training"], False)

    async def test_a_failing_program_restores_the_variable_and_still_costs_a_unit(self):
        results = []
        seen = {}

        async def script(optimizer, state):
            candidate = await optimizer._propose(*_network(RIGHT))
            results.append(await optimizer._evaluate(candidate["candidate_id"]))
            results.append(await optimizer._evaluate("parent"))
            seen["after"] = _kernel(state.variable)

        optimizer = Scripted(script, max_evaluations=1)
        program, network = await _program(optimizer=optimizer)

        async def failing(x, training=False):
            seen["during"] = _kernel(network.state)
            raise RuntimeError("boom")

        with mock.patch.object(program, "predict_on_batch", side_effect=failing):
            await _step(program)

        self.assertEqual(seen["during"], RIGHT)
        self.assertEqual(results[0], {"error": "RuntimeError: boom"})
        self.assertEqual(results[1], {"error": "evaluation budget exhausted"})
        self.assertEqual(seen["after"], HALF)
        self.assertEqual(optimizer.evaluations_used, 1)

    async def test_a_candidate_that_overflows_loses_its_rows_and_not_the_step(self):
        results = []

        async def script(optimizer, state):
            # Finite weights that overflow on the first row and answer 0, 0 on the second.
            candidate = await optimizer._propose(*_network([[3e38, 0], [3e38, 1]]))
            results.append(await optimizer._evaluate(candidate["candidate_id"]))
            return candidate["candidate_id"]

        program, _ = await _program(optimizer=Scripted(script), data_model=Count)
        x = np.array([Point(x=2, y=2), Point(x=0, y=0)], dtype="object")
        y = np.array([Count(a=1, b=1), Count(a=0, b=0)], dtype="object")

        history = await program.fit(
            x=x, y=y, validation_data=(x, y), batch_size=2, epochs=1, verbose=0
        )

        self.assertEqual(results, [{"reward": 0.5}])
        self.assertEqual(history.history["val_reward"], [0.5])

    async def test_evaluate_seconds_records_each_program_run(self):
        async def script(optimizer, state):
            await optimizer._evaluate("parent")
            await optimizer._evaluate("parent")

        optimizer = Scripted(script, max_evaluations=1)
        program, _ = await _program(optimizer=optimizer)
        await _step(program)

        self.assertEqual(len(optimizer.evaluate_seconds), 1)
        self.assertGreater(optimizer.evaluate_seconds[0], 0)

    async def test_the_reward_is_also_given_per_class_for_a_classification(self):
        results = []

        async def script(optimizer, state):
            results.append(await optimizer._evaluate("parent"))

        program, _ = await _program(optimizer=Scripted(script))
        await _step(program)

        self.assertEqual(
            results[0]["reward_by_class"],
            {'{"label": "low"}': 1.0, '{"label": "high"}': 0.0},
        )

    async def test_the_reward_is_not_given_per_class_for_a_regression(self):
        results = []

        async def script(optimizer, state):
            results.append(await optimizer._evaluate("parent"))

        program, _ = await _program(
            [[1], [0]], optimizer=Scripted(script), data_model=Estimate
        )
        await _step(program, y=np.array([Estimate(value=0.9)] * 4, dtype="object"))

        self.assertNotIn("reward_by_class", results[0])
        self.assertIn("reward", results[0])


class WeightSpaceProgrammerChoiceTest(testing.TestCase):
    async def _assigned(self, kernel=HALF, **search):
        """The kernel and the optimizer after one proposal whose search is scripted."""
        optimizer = Scripted(_script(**search))
        program, network = await _program(kernel, optimizer)
        await _step(program)
        return _kernel(network.state), optimizer

    async def test_a_stored_id_is_assigned(self):
        kernel, optimizer = await self._assigned(propose=[RIGHT, WRONG], returns="c1")

        self.assertEqual(kernel, RIGHT)
        self.assertEqual(optimizer.failed_proposals, 0)

    async def test_an_unknown_or_missing_id_falls_back_to_the_best_evaluated(self):
        for returns in ("c9", None):
            with self.subTest(returns=returns):
                kernel, _ = await self._assigned(
                    propose=[RIGHT, WRONG], evaluate=["c1", "c2"], returns=returns
                )

                self.assertEqual(kernel, RIGHT)

    async def test_without_an_evaluation_the_fallback_is_the_last_valid_candidate(self):
        for returns in ("c9", None):
            with self.subTest(returns=returns):
                kernel, _ = await self._assigned(propose=[RIGHT, WRONG], returns=returns)

                self.assertEqual(kernel, WRONG)

    async def test_with_nothing_valid_the_variable_is_unchanged_and_the_step_failed(
        self,
    ):
        for returns in ("c9", None):
            with self.subTest(returns=returns):
                kernel, optimizer = await self._assigned(returns=returns)

                self.assertEqual(kernel, HALF)
                self.assertEqual(optimizer.failed_proposals, 1)

    async def test_choosing_the_parent_leaves_the_variable_unchanged(self):
        kernel, optimizer = await self._assigned(propose=[RIGHT], returns="parent")

        self.assertEqual(kernel, HALF)
        self.assertEqual(optimizer.failed_proposals, 0)

    async def test_a_best_evaluated_parent_leaves_the_variable_unchanged(self):
        kernel, optimizer = await self._assigned(
            propose=[WRONG], evaluate=["parent", "c1"], returns=None
        )

        self.assertEqual(kernel, HALF)
        self.assertEqual(optimizer.failed_proposals, 0)

    async def test_without_a_language_model_the_search_raises(self):
        program, _ = await _program()

        with self.assertRaisesRegex(ValueError, "language model"):
            await _step(program)


class WeightSpaceProgrammerSeamTest(testing.TestCase):
    async def test_a_search_that_returns_an_id_gets_it_assigned_under_the_lock(self):
        class Probe(Scripted):
            async def assign_candidate(self, trainable_variable, new_candidate=None):
                self.held = self._proposal.lock.locked()
                await super().assign_candidate(trainable_variable, new_candidate)

        optimizer = Probe(_script(propose=[RIGHT], returns="c1"))
        program, network = await _program(optimizer=optimizer)
        with mock.patch("litellm.acompletion") as completion:
            await _step(program)

        completion.assert_not_called()
        self.assertEqual(_kernel(network.state), RIGHT)
        self.assertTrue(optimizer.held)

    async def test_an_evaluation_still_running_cannot_undo_the_assignment(self):
        late = []

        async def script(optimizer, state):
            await optimizer._propose(*_network(RIGHT))
            await optimizer._propose(*_network(WRONG))
            # Left running when the search ends, as after a snippet timeout.
            late.append(asyncio.ensure_future(optimizer._evaluate("c2")))
            await asyncio.sleep(0)
            return "c1"

        program, network = await _program(optimizer=Scripted(script))
        predict_on_batch = program.predict_on_batch

        async def slow(x, training=False):
            await asyncio.sleep(0.05)
            return await predict_on_batch(x, training=training)

        with mock.patch.object(program, "predict_on_batch", side_effect=slow):
            await _step(program)
            await late[0]

        self.assertEqual(_kernel(network.state), RIGHT)

    async def test_the_proposal_starts_from_the_training_batch_and_the_parent(self):
        states = []

        async def script(optimizer, state):
            states.append(state)

        program, network = await _program(optimizer=Scripted(script))
        parent = {key: network.state.get(key) for key in ("architecture", "weights")}
        await _step(program, rewards=(1.0, 0.0, 0.0, 0.0))
        await _step(program)

        first, second = states
        self.assertIsNot(first, second)
        self.assertIs(first.x, TRAIN_X)
        self.assertIs(first.y, TRAIN_Y)
        self.assertIs(first.variable, network.state)
        self.assertIs(first.module, network)
        self.assertEqual(first.parent_reward, 0.25)
        self.assertEqual(first.candidates, {"parent": parent})
        self.assertEqual(second.parent_reward, 0.5)
        self.assertEqual(second.evaluation_count, 0)
        self.assertIsNone(second.best_evaluated)
        self.assertIsNone(second.last_valid)


COUNTERS = (
    "agent_turns",
    "code_executions",
    "evaluations_used",
    "rejected_candidates",
    "failed_proposals",
)


USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def scripted_agent(snippets, final_candidate_id=None):
    """The `litellm.acompletion` responses of an agent that runs the snippets.

    One `run_python_code` call per snippet, then, when `final_candidate_id` is
    given, the structured response of the RLM's closing call.
    """
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"call_{i}",
                                "type": "function",
                                "function": {
                                    "name": "run_python_code",
                                    "arguments": json.dumps({"code": code}),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": USAGE,
        }
        for i, code in enumerate(snippets)
    ]
    if final_candidate_id is not None:
        content = json.dumps({"candidate_id": final_candidate_id})
        responses.append({"choices": [{"message": {"content": content}}], "usage": USAGE})
    return responses


def _agent(**kwargs):
    """An optimizer whose search is the RLM agent, on a scripted LM."""
    return WeightSpaceProgrammer(
        language_model=LanguageModel(model="ollama/mistral"), **kwargs
    )


async def _agent_step(program, snippets, final_candidate_id=None):
    """One proposal whose agent runs the snippets."""
    with mock.patch(
        "litellm.acompletion",
        side_effect=scripted_agent(snippets, final_candidate_id),
    ):
        await _step(program)


def _propose_code(kernel):
    """A snippet that proposes the network of the kernel and prints the result."""
    architecture, weights = _network(kernel)
    return f"print(propose({architecture!r}, {weights!r}))"


def _codes(trajectory):
    """The snippets that a trajectory ran, in order."""
    return [
        json.loads(call["function"]["arguments"])["code"]
        for message in trajectory
        for call in message.get("tool_calls") or []
    ]


def _printed(optimizer):
    """What each snippet of the last proposal printed."""
    return [
        json.loads(message["content"])["stdout"]
        for message in optimizer.last_trajectory
        if message["role"] == "tool"
    ]


class WeightSpaceProgrammerAgentTest(testing.TestCase):
    async def test_the_agent_sees_the_network_and_the_fields_but_no_data(self):
        optimizer = _agent()
        program, _ = await _program(optimizer=optimizer)

        await _agent_step(
            program,
            [
                "import json\nprint(json.dumps(inputs))",
                "submit(result={'candidate_id': 'parent'})",
            ],
        )

        architecture, weights = _network(HALF)
        self.assertEqual(
            json.loads(_printed(optimizer)[0]),
            {
                "description": "Tell low from high.",
                "architecture": architecture,
                "weights": weights,
                "max_params": 10_000,
                "input_fields": [
                    {"name": "x", "type": "float"},
                    {"name": "y", "type": "float"},
                ],
                "output_fields": [
                    {"name": "label", "type": "str", "allowed_values": ["low", "high"]}
                ],
                "parent_reward": 0.5,
                "max_evaluations": 10,
            },
        )

    async def test_each_proposal_runs_in_a_new_sandbox_on_the_numpy_backend(self):
        optimizer = _agent()
        program, _ = await _program(optimizer=optimizer)
        submit = "submit(result={'candidate_id': 'parent'})"

        await _agent_step(
            program,
            [
                "import os\nsecret = 1\nopen('note.txt', 'w').write('x')\n"
                "print(os.environ['KERAS_BACKEND'])\n" + submit
            ],
        )
        first = _printed(optimizer)
        await _agent_step(
            program,
            [
                "import os\nprint('secret' in globals(), os.path.exists('note.txt'))\n"
                + submit
            ],
        )

        self.assertEqual(first, ["numpy"])
        self.assertEqual(_printed(optimizer), ["False False"])

    async def test_a_snippet_cannot_read_a_file_outside_the_sandbox(self):
        path = os.path.join(self.get_temp_dir(), "dataset.csv")
        with open(path, "w") as f:
            f.write("x,y,label")
        optimizer = _agent()
        program, _ = await _program(optimizer=optimizer)

        await _agent_step(
            program,
            [
                f"print(open({path!r}).read())",
                "submit(result={'candidate_id': 'parent'})",
            ],
        )

        tool_message, _ = [m for m in optimizer.last_trajectory if m["role"] == "tool"]
        content = json.loads(tool_message["content"])
        self.assertNotIn("label", content["stdout"])
        self.assertIn("error", content)

    async def test_a_stored_id_written_by_the_closing_call_is_assigned(self):
        optimizer = _agent(max_iterations=1)
        program, network = await _program(optimizer=optimizer)

        await _agent_step(
            program,
            [_propose_code(RIGHT) + "\n" + _propose_code(WRONG)],
            final_candidate_id="c1",
        )

        self.assertEqual(_kernel(network.state), RIGHT)
        self.assertEqual((optimizer.agent_turns, optimizer.code_executions), (2, 1))

    async def test_an_agent_call_that_raises_warns_and_falls_back(self):
        architecture, weights = _network(RIGHT)

        async def failing(agent, inputs, training=False, sandbox=None):
            await agent.tools["propose"](architecture=architecture, weights=weights)
            raise RuntimeError("boom")

        optimizer = _agent()
        optimizer.last_trajectory = ["stale"]
        program, network = await _program(optimizer=optimizer)
        with (
            mock.patch.object(
                RecursiveLanguageModelAgent, "call", autospec=True, side_effect=failing
            ),
            mock.patch.object(
                MirageSandbox, "aclose", autospec=True, side_effect=MirageSandbox.aclose
            ) as aclose,
            self.assertWarnsRegex(UserWarning, "RuntimeError: boom"),
        ):
            await _step(program)

        self.assertEqual(_kernel(network.state), RIGHT)
        self.assertIsNone(optimizer.last_trajectory)
        aclose.assert_awaited_once()

    async def test_the_turns_of_an_agent_that_raises_still_count(self):
        call = RecursiveLanguageModelAgent.call

        async def failing(agent, *args, **kwargs):
            await call(agent, *args, **kwargs)
            raise RuntimeError("boom")

        optimizer = _agent()
        program, _ = await _program(optimizer=optimizer)
        with (
            mock.patch.object(
                RecursiveLanguageModelAgent, "call", autospec=True, side_effect=failing
            ),
            self.assertWarnsRegex(UserWarning, "RuntimeError: boom"),
        ):
            await _agent_step(
                program, ["print(1)", "submit(result={'candidate_id': 'parent'})"]
            )

        self.assertEqual(optimizer.agent_turns, 2)

    def test_the_instructions_name_every_allowed_layer(self):
        self.assertTrue(
            all(f"`{name}`" in WSP_INSTRUCTIONS for name in keras_adapter.ALLOWED_LAYERS)
        )

    async def test_a_proposal_records_its_trajectory_and_its_cost(self):
        snippets = [
            "print(propose('not json', []))",
            "print(evaluate('parent'))\nsubmit(result={'candidate_id': 'parent'})",
        ]
        optimizer = _agent()
        program, _ = await _program(optimizer=optimizer)

        await _agent_step(program, snippets)

        self.assertEqual(
            {name: getattr(optimizer, name) for name in COUNTERS},
            {
                "agent_turns": 2,
                "code_executions": 2,
                "evaluations_used": 1,
                "rejected_candidates": 1,
                "failed_proposals": 0,
            },
        )
        self.assertEqual(_codes(optimizer.last_trajectory), snippets)

        await optimizer.on_train_begin(program.trainable_variables)

        self.assertEqual([getattr(optimizer, name) for name in COUNTERS], [0] * 5)
        self.assertIsNone(optimizer.last_trajectory)


async def _busy_search(optimizer, state):
    """A search that spends two evaluations and has one candidate rejected."""
    await optimizer._propose("not json", [])
    await optimizer._evaluate("parent")
    await optimizer._evaluate("parent")


class WeightSpaceProgrammerRunStateTest(testing.TestCase):
    async def test_optimize_adds_the_five_counters_to_the_metrics(self):
        program, _ = await _program(optimizer=Scripted(_busy_search))
        await program.optimizer.build(program.trainable_variables)

        metrics = await program.optimizer.optimize(
            0,
            program.trainable_variables,
            x=TRAIN_X,
            y=TRAIN_Y,
            val_x=TRAIN_X,
            val_y=TRAIN_Y,
        )

        self.assertEqual(
            {name: metrics[name] for name in COUNTERS},
            {
                "agent_turns": 0,
                "code_executions": 0,
                "evaluations_used": 2,
                "rejected_candidates": 1,
                "failed_proposals": 0,
            },
        )
        self.assertIn("reward", metrics)

    async def test_on_train_begin_resets_the_run_state(self):
        optimizer = Scripted(_busy_search)
        program, _ = await _program(optimizer=optimizer)
        await _step(program)
        self.assertEqual(optimizer.evaluations_used, 2)
        self.assertEqual(len(optimizer.evaluate_seconds), 2)

        await optimizer.on_train_begin(program.trainable_variables)

        self.assertEqual([getattr(optimizer, name) for name in COUNTERS], [0] * 5)
        self.assertEqual(optimizer.evaluate_seconds, [])
        self.assertIsNone(optimizer.last_trajectory)


class WeightSpaceProgrammerFitTest(testing.TestCase):
    async def test_fit_trains_the_network_through_the_real_trainer(self):
        val_x = np.array([Point(x=0.7, y=0.3), Point(x=0.3, y=0.7)], dtype="object")
        val_y = np.array([Label(label="low"), Label(label="high")], dtype="object")
        seen = {}

        async def script(optimizer, state):
            candidate = await optimizer._propose(*_network(RIGHT))
            await optimizer._evaluate(candidate["candidate_id"])
            seen["x"] = [point.get_json() for point in state.x]
            return candidate["candidate_id"]

        optimizer = Scripted(script, max_evaluations=1)
        program, network = await _program(WRONG, optimizer)

        history = await program.fit(
            x=TRAIN_X,
            y=TRAIN_Y,
            validation_data=(val_x, val_y),
            batch_size=len(TRAIN_X),
            minibatch_size=None,
            epochs=1,
            verbose=0,
        )

        self.assertEqual(_kernel(network.state), RIGHT)
        self.assertEqual(len(network.state.get("best_candidates")), 1)
        self.assertEqual(history.history["val_reward"], [1.0])
        for name in COUNTERS:
            self.assertIn(name, history.history)
        self.assertEqual(history.history["evaluations_used"], [1])
        self.assertEqual(
            sorted(seen["x"], key=str), sorted((p.get_json() for p in TRAIN_X), key=str)
        )


class Bits(DataModel):
    a: float
    b: float


class Parity(DataModel):
    label: Literal["same", "different"]


XOR_X = np.array(
    [Bits(a=0, b=0), Bits(a=1, b=1), Bits(a=0, b=1), Bits(a=1, b=0)], dtype="object"
)
XOR_Y = np.array(
    [Parity(label=label) for label in ("same", "same", "different", "different")],
    dtype="object",
)
# The weight values of an XOR network, record by record: `different` wins when
# exactly one bit is set.
XOR = [[1, 1, 1, 1], [0, -1], [0, 1, 0, -2], [0.5, 0]]
PROPOSE_XOR = (
    f"xor = [dict(r, values=v) for r, v in zip(inputs['weights'], {XOR})]\n"
    "c1 = propose(inputs['architecture'], xor)['candidate_id']"
)


class WeightSpaceProgrammerAgentFitTest(testing.TestCase):
    async def _fit(self, optimizer, snippets, final_candidate_id=None):
        """Train an MLP that starts at zero on XOR, with a scripted agent."""
        mlp = keras.Sequential(
            [
                keras.Input((2,), name="bits"),
                keras.layers.Dense(2, activation="relu", name="hidden"),
                keras.layers.Dense(2, name="output"),
            ],
            name="mlp",
        )
        mlp.set_weights([np.zeros(w.shape, "float32") for w in mlp.weights])
        inputs = Input(data_model=Bits)
        network = NeuralNetwork(
            model=mlp, data_model=Parity, name="nn", description="Compute XOR."
        )
        program = Program(inputs=inputs, outputs=await network(inputs), name="xor")
        program.compile(
            reward=ExactMatch(), optimizer=optimizer, metrics=[OptimizerTotalTokens()]
        )
        self.assertEqual(len(network.state.get("best_candidates")), 0)
        with mock.patch(
            "litellm.acompletion",
            side_effect=scripted_agent(snippets, final_candidate_id),
        ):
            history = await program.fit(
                x=XOR_X,
                y=XOR_Y,
                validation_data=(XOR_X, XOR_Y),
                batch_size=len(XOR_X),
                minibatch_size=None,
                epochs=1,
                verbose=0,
            )
        values = [record["values"] for record in network.state.get("weights")]
        return values, network, history.history

    async def test_the_agent_trains_the_network_through_fit(self):
        values, network, logs = await self._fit(
            _agent(),
            [
                PROPOSE_XOR,
                "print(evaluate(c1))",
                "submit(result={'candidate_id': c1})",
            ],
        )

        self.assertEqual(values, XOR)
        self.assertEqual(len(network.state.get("best_candidates")), 1)
        self.assertEqual(logs["val_reward"], [1.0])
        self.assertIn("reward", logs)
        self.assertEqual(
            {name: logs[name] for name in COUNTERS},
            {
                "agent_turns": [3],
                "code_executions": [3],
                "evaluations_used": [1],
                "rejected_candidates": [0],
                "failed_proposals": [0],
            },
        )
        self.assertGreater(logs["optimizer_total_tokens"][0], 0)

    async def test_an_agent_that_never_submits_gets_its_best_evaluated_candidate(self):
        values, _, logs = await self._fit(
            _agent(max_iterations=2),
            [
                PROPOSE_XOR + "\nc2 = propose(inputs['architecture'], inputs['weights'])",
                "print(evaluate(c1), evaluate(c2['candidate_id']))",
            ],
            final_candidate_id="c9",
        )

        self.assertEqual(values, XOR)
        self.assertEqual(logs["agent_turns"], [3])
        self.assertEqual(logs["evaluations_used"], [2])
        self.assertEqual(logs["failed_proposals"], [0])
