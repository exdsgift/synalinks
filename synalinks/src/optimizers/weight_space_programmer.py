# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import asyncio
import functools
import json
import time
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend import JsonDataModel
from synalinks.src.backend.common.json_schema_utils import contains_schema
from synalinks.src.modules import language_models
from synalinks.src.modules.decision_models.decision_model import _resolve_ref
from synalinks.src.modules.neural import keras_adapter
from synalinks.src.modules.neural.neural_network import KerasNetwork
from synalinks.src.optimizers.optimizer import Optimizer
from synalinks.src.saving import serialization_lib
from synalinks.src.utils import tracking

# The fields of a `KerasNetwork` that a candidate sets.
CONTENT_KEYS = ("architecture", "weights")
# The most candidates one proposal stores, the parent excluded.
MAX_CANDIDATES = 64
# The cost counters, reported by `optimize` as running totals.
COUNTERS = (
    "agent_turns",
    "code_executions",
    "evaluations_used",
    "rejected_candidates",
    "failed_proposals",
)


@dataclass
class _ProposalState:
    """What one proposal works on. A fresh one is created for every proposal."""

    x: object
    y: object
    variable: object
    module: object
    parent_reward: float
    evaluation_count: int = 0
    candidates: dict = field(default_factory=dict)
    best_evaluated: tuple | None = None
    last_valid: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _never_raises(method):
    """A host tool returns its failure as `{"error": ...}`: `Tool.call` retries any
    exception, and the agent should read the reason instead."""

    @functools.wraps(method)
    async def wrapper(self, *args, **kwargs):
        try:
            return await method(self, *args, **kwargs)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    return wrapper


def _labels(schema):
    """The allowed values of an output with one enum field, or `None`."""
    fields = [_resolve_ref(schema, node) for node in schema["properties"].values()]
    if len(fields) == 1 and "enum" in fields[0]:
        return fields[0]["enum"]
    return None


def _content(variable):
    return {key: variable.get(key) for key in CONTENT_KEYS}


def _is_count(value):
    return isinstance(value, int) and value >= 0


@synalinks_export(
    ["synalinks.WeightSpaceProgrammer", "synalinks.optimizers.WeightSpaceProgrammer"]
)
class WeightSpaceProgrammer(Optimizer):
    """Writes the weights of the `NeuralNetwork` modules of a program.

    At each proposal, `_search` chooses a candidate network among the ones it
    proposes through `_propose` and scores through `_evaluate`. The optimizer
    validates every candidate, spends a budget of `max_evaluations` program runs
    on the training batch only, restores the variable after every run, and assigns
    the chosen candidate. The base `_search` is left to a subclass.

    Args:
        language_model (LanguageModel | str): The language model of the search.
        max_evaluations (int): The program runs one proposal may spend.
        max_iterations (int): The most turns of the search of one proposal.
        timeout (float): The seconds a sandbox snippet may run.
        name (str): Optional. The name of the optimizer.
        description (str): Optional. The description of the optimizer.
        **kwargs (keyword params): The arguments of `Optimizer`.
    """

    def __init__(
        self,
        *,
        language_model=None,
        max_evaluations=10,
        max_iterations=30,
        timeout=60,
        name=None,
        description=None,
        **kwargs,
    ):
        for argument, value in (
            ("max_evaluations", max_evaluations),
            ("max_iterations", max_iterations),
        ):
            if not _is_count(value):
                raise ValueError(
                    f"`{argument}` must be a non-negative int. Received: {value!r}"
                )
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError(
                f"`timeout` must be a positive number. Received: {timeout!r}"
            )
        super().__init__(name=name, description=description, **kwargs)
        if language_model is not None:
            language_model = language_models.get(language_model)
        self.language_model = language_model
        self.max_evaluations = max_evaluations
        self.max_iterations = max_iterations
        self.timeout = timeout
        self._owners = {}
        self._proposal = None
        self._reset_run_state()

    def _reset_run_state(self):
        for counter in COUNTERS:
            setattr(self, counter, 0)
        self.last_trajectory = None
        self.evaluate_seconds = []

    async def build(self, trainable_variables):
        self._map_owners(trainable_variables)
        self.built = True

    @tracking.no_automatic_dependency_tracking
    def _map_owners(self, trainable_variables):
        """Map each `KerasNetwork` variable, by name, to the module that holds it."""
        modules = self.program._flatten_modules()
        owners = {}
        for variable in trainable_variables:
            if not contains_schema(variable.get_schema(), KerasNetwork.get_schema()):
                continue
            owner = next(
                (m for m in modules if getattr(m, "state", None) is variable), None
            )
            if owner is None:
                raise ValueError(
                    f"The KerasNetwork variable {variable.name!r} has no owning module "
                    "in the program."
                )
            owners[variable.name] = owner
        if not owners:
            raise ValueError(
                "The program has no KerasNetwork variable. Add a `NeuralNetwork` module."
            )
        self._owners = owners

    async def on_train_begin(self, trainable_variables):
        await super().on_train_begin(trainable_variables)
        self._reset_run_state()

    @_never_raises
    async def _propose(self, architecture, weights):
        """Validate a candidate network and store it. Free.

        Returns:
            (dict): `{"candidate_id": ...}`, or `{"error": ...}`.
        """
        state = self._proposal
        module = state.module
        try:
            if len(state.candidates) > MAX_CANDIDATES:
                raise ValueError(f"At most {MAX_CANDIDATES} candidates per proposal.")
            keras_adapter.build_network(
                architecture,
                weights,
                module.input_size,
                module.output_size,
                module.max_params,
            )
        except Exception:
            self.rejected_candidates += 1
            raise
        candidate_id = f"c{len(state.candidates)}"
        state.candidates[candidate_id] = {
            "architecture": json.dumps(json.loads(architecture), sort_keys=True),
            "weights": [
                {
                    "path": record["path"],
                    "shape": list(record["shape"]),
                    "values": np.asarray(record["values"], dtype=np.float32).tolist(),
                }
                for record in weights
            ],
        }
        state.last_valid = candidate_id
        return {"candidate_id": candidate_id}

    @_never_raises
    async def _evaluate(self, candidate_id):
        """Run the program on the training batch with the candidate swapped in.

        Returns:
            (dict): The `reward`, and the `reward_by_class` of a classification,
                or `{"error": ...}`.
        """
        # Imported here: the trainer imports the optimizers.
        from synalinks.src.trainers.trainer import _target_key

        state = self._proposal
        candidate = state.candidates.get(candidate_id)
        if candidate is None:
            return {"error": f"Unknown candidate_id {candidate_id!r}."}
        if state.evaluation_count >= self.max_evaluations:
            return {"error": "evaluation budget exhausted"}
        state.evaluation_count += 1
        self.evaluations_used += 1
        async with state.lock:
            saved = _content(state.variable)
            started = time.perf_counter()
            try:
                state.variable.update(candidate)
                y_pred = await self.program.predict_on_batch(x=state.x, training=False)
                rewards = await self.program.compute_reward(
                    x=state.x, y=state.y, y_pred=y_pred
                )
            finally:
                state.variable.update(saved)
                self.evaluate_seconds.append(time.perf_counter() - started)
        reward = float(np.mean(rewards))
        if state.best_evaluated is None or reward > state.best_evaluated[1]:
            state.best_evaluated = (candidate_id, reward)
        result = {"reward": reward}
        if _labels(state.module.output_schema) is not None:
            by_class = {}
            for target, value in zip(state.y, rewards):
                by_class.setdefault(_target_key(target), []).append(value)
            result["reward_by_class"] = {
                key: float(np.mean(values)) for key, values in by_class.items()
            }
        return result

    async def _search(self, state):
        """Choose a candidate id of `state.candidates`, or `None`.

        The only method that calls the language model: it proposes candidates
        through `_propose`, scores them through `_evaluate`, and returns the id of
        the one to assign.
        """
        raise NotImplementedError(
            "`WeightSpaceProgrammer._search` has no agent yet: override it."
        )

    async def propose_new_candidates(
        self,
        step,
        trainable_variables,
        x=None,
        y=None,
        y_pred=None,
        rewards=None,
        training=False,
    ):
        networks = [v for v in trainable_variables if v.name in self._owners]
        name = await self.select_variable_name_to_update(networks)
        variable = next(v for v in networks if v.name == name)
        state = _ProposalState(
            x=x,
            y=y,
            variable=variable,
            module=self._owners[name],
            parent_reward=float(np.mean(rewards or [0.0])),
        )
        state.candidates["parent"] = _content(variable)
        self._proposal = state

        candidate_id = await self._search(state)
        if candidate_id not in state.candidates:
            candidate_id = (
                state.best_evaluated[0] if state.best_evaluated else state.last_valid
            )
        if candidate_id is None:
            self.failed_proposals += 1
        elif candidate_id != "parent":
            # An evaluation that outlived the search restores the variable first.
            async with state.lock:
                await self.assign_candidate(
                    variable,
                    JsonDataModel(
                        json=state.candidates[candidate_id],
                        schema=KerasNetwork.get_schema(),
                    ),
                )

    async def optimize(
        self, step, trainable_variables, x=None, y=None, val_x=None, val_y=None
    ):
        metrics = await super().optimize(
            step, trainable_variables, x=x, y=y, val_x=val_x, val_y=val_y
        )
        return {**metrics, **{name: getattr(self, name) for name in COUNTERS}}

    def get_config(self):
        return {
            **super().get_config(),
            "language_model": serialization_lib.serialize_synalinks_object(
                self.language_model
            ),
            "max_evaluations": self.max_evaluations,
            "max_iterations": self.max_iterations,
            "timeout": self.timeout,
        }

    @classmethod
    def from_config(cls, config):
        language_model = serialization_lib.deserialize_synalinks_object(
            config.pop("language_model")
        )
        return cls(language_model=language_model, **config)
