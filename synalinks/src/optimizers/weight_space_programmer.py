# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import asyncio
import functools
import json
import time
import warnings
from dataclasses import dataclass
from dataclasses import field
from typing import Literal

import numpy as np

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend import DataModel
from synalinks.src.backend import Field
from synalinks.src.backend import JsonDataModel
from synalinks.src.backend.common.json_schema_utils import contains_schema
from synalinks.src.modules import language_models
from synalinks.src.modules.agents.rlm_agent import RecursiveLanguageModelAgent
from synalinks.src.modules.agents.rlm_agent import get_default_instructions
from synalinks.src.modules.core.tool import Tool
from synalinks.src.modules.decision_models.decision_model import _resolve_ref
from synalinks.src.modules.neural_networks import keras_adapter
from synalinks.src.modules.neural_networks.neural_network import KerasNetwork
from synalinks.src.modules.neural_networks.neural_network import WeightRecord
from synalinks.src.optimizers.optimizer import Optimizer
from synalinks.src.sandboxes.mirage_sandbox import MirageSandbox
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

# The Python name of each JSON schema type a field may have.
_TYPES = {"integer": "int", "number": "float", "boolean": "bool", "string": "str"}


class FieldSpec(DataModel):
    """An input field of the network, one input unit."""

    name: str
    type: Literal["int", "float", "bool"]


class OutputSpec(DataModel):
    """An output field of the network."""

    name: str
    type: str
    allowed_values: list | None = None


class AgentInputs(DataModel):
    """What the agent knows at the start of a proposal. No data rows, no labels."""

    description: str
    architecture: str
    weights: list[WeightRecord]
    max_params: int
    input_fields: list[FieldSpec]
    output_fields: list[OutputSpec]
    parent_reward: float
    max_evaluations: int


class AgentOutput(DataModel):
    """The candidate the agent chose."""

    candidate_id: str = Field(
        description="The id of the candidate to keep, as `propose` returned it, "
        'or "parent".'
    )


# The layers the Keras adapter accepts, in its table order.
_LAYERS = [
    f"`{name}`"
    for name, entry in keras_adapter.ALLOWED_LAYERS.items()
    if entry["module"] == "keras.layers"
]

# The instructions the agent gets after the RLM's own. Frozen: the experiment's
# README quotes them.
WSP_INSTRUCTIONS = """
Your task: write the weights of a small neural network so that the program
that holds it earns the highest reward. Read the network, decide what each
unit should compute, and set the weights yourself.

`inputs` holds:
- `description`: what the network is for.
- `architecture`: the Keras config of the network, as a JSON string.
- `weights`: one record per weight array, `{"path", "shape", "values"}`, with
  the values flattened in row-major order. A Dense kernel has the shape
  `[inputs, units]`.
- `max_params`: the most parameters the network may have.
- `input_fields`: the input fields, in the order of the input units.
- `output_fields`: the output fields, in the order of the output units. With
  one field that has `allowed_values`, output unit i stands for
  `allowed_values[i]` and the largest output wins. Otherwise each field is one
  output unit, read as its value.
- `parent_reward`: the mean reward of the current network on the training
  batch.
- `max_evaluations`: how many times you may call `evaluate` in this proposal.
You never see the training data or its labels.

Sandbox functions. Their arguments and results are JSON only: turn NumPy
arrays into lists with `.tolist()`, and the config into a string with
`json.dumps`.
- `propose(architecture, weights)` checks a whole network, both arguments
  required, and stores it. It returns `{"candidate_id": "c1"}` (then "c2", and
  so on; the same network proposed twice gets a new id) or `{"error": ...}`
  naming the problem. It is free, but every rejected network is counted. At
  most 64 candidates per proposal. The network must be a `Sequential` or
  `Functional` model with at most `inputs["max_params"]` parameters, built
  only from these layers: {layers}. A layer's `build_config` may be null:
  when you change a width, set the `build_config` of the layers it feeds to
  null, or `propose` rejects them for the old width.
- `evaluate(candidate_id)` runs the program on the training batch with that
  candidate and returns `{"reward": ...}`, the mean of the per-sample rewards.
  When the output is one field with allowed values, it also returns
  `reward_by_class`: the mean reward per target, keyed by the whole target
  written as JSON, for example the key '{"label": "low"}'. Each call that runs
  the program costs one evaluation, even if the program fails; an unknown id
  costs nothing. The current network is the candidate "parent": you can
  evaluate it without proposing it.
- Once `max_evaluations` evaluations are spent, `evaluate` returns
  `{"error": "evaluation budget exhausted"}` and runs nothing. It does not
  tell you how many remain: count them yourself. With `max_evaluations` 0,
  every call returns that error.
- `submit(result={"candidate_id": ...})` ends the proposal and keeps that
  candidate; "parent" keeps the current network. If you run out of turns
  without `submit`, you are asked for a candidate id once more; an unknown id
  keeps the best evaluated candidate, else the last valid one.

The sandbox keeps its variables between the snippets of this proposal, and
starts empty in the next proposal. Keep the weights as NumPy arrays and the
config as a dict, and send them to `propose` when they are ready. You may run
the network yourself in NumPy on inputs you choose, for example a grid over
the input space, to see what it computes.

Do not train the network: no gradient descent, and no iterative or
least-squares fitting, not even on data you make up. Write the weights by
reasoning about what each unit computes.

To add capacity without losing what the network already computes, widen a
hidden layer by copying a unit and splitting its outgoing weights between the
copies (Net2Net).
""".strip().replace("{layers}", ", ".join(_LAYERS[:-1]) + " and " + _LAYERS[-1])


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


def _target_key(target):
    """The JSON of a target, as the key of its class."""
    return json.dumps(target.get_json(), sort_keys=True, default=str)


def _content(variable):
    return {key: variable.get(key) for key in CONTENT_KEYS}


def _fields(schema):
    """`(name, type, allowed values)` of each field of a schema, in schema order."""
    for name, node in schema["properties"].items():
        node = _resolve_ref(schema, node)
        yield name, _TYPES[node.get("type", "string")], node.get("enum")


def _is_count(value):
    return isinstance(value, int) and value >= 0


@synalinks_export(
    ["synalinks.WeightSpaceProgrammer", "synalinks.optimizers.WeightSpaceProgrammer"]
)
class WeightSpaceProgrammer(Optimizer):
    """Writes the weights of the `NeuralNetwork` modules of a program.

    At each proposal, a `RecursiveLanguageModelAgent` works in a new sandbox,
    where it sees the network and its fields, never a data row or a label. It
    calls three host tools: `propose` checks a candidate network and stores it,
    `evaluate` scores a stored candidate with one program run on the training
    batch, within a budget of `max_evaluations`, and `submit` names the
    candidate to keep. The optimizer restores the variable after every run and
    assigns the chosen candidate.

    Example:

    ```python
    import synalinks

    async def main():
        # ... a program with a `NeuralNetwork` module

        program.compile(
            reward=synalinks.rewards.ExactMatch(),
            optimizer=synalinks.optimizers.WeightSpaceProgrammer(
                language_model="openai/gpt-5.5",
                max_evaluations=25,
            ),
        )
        history = await program.fit(x=x_train, y=y_train)
    ```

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
        self._agent = None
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

        The only method that calls the language model: an agent proposes
        candidates through `_propose`, scores them through `_evaluate`, and returns
        the id of the one to assign. Each proposal runs in a new sandbox.
        """
        if self._agent is None:
            self._build_agent()
        language_model = self._agent.language_model
        calls = language_model.cumulated_calls
        sandbox = MirageSandbox(timeout=self.timeout)
        sandbox.envs["KERAS_BACKEND"] = "numpy"
        try:
            output = await self._agent(
                self._agent_inputs(state), sandbox=sandbox, training=False
            )
        except Exception as e:
            warnings.warn(f"The agent failed, falling back: {type(e).__name__}: {e}")
            self.last_trajectory = None
            return None
        finally:
            await sandbox.aclose()
            self.agent_turns += language_model.cumulated_calls - calls
        self.last_trajectory = output.get("messages")
        self.code_executions += sum(
            call["function"]["name"] == "run_python_code"
            for message in self.last_trajectory
            for call in message.get("tool_calls") or []
        )
        return output.get("candidate_id")

    @tracking.no_automatic_dependency_tracking
    def _build_agent(self):
        language_model = language_models.get(self.language_model)
        if language_model is None:
            raise ValueError(
                "The WeightSpaceProgrammer needs a language model: pass "
                "`language_model`, or set a default one."
            )

        async def propose(architecture: str, weights: list[dict]) -> dict:
            """Validate a candidate network and store it. Free.

            Args:
                architecture (str): The Keras config of the network, as a JSON
                    string.
                weights (list[dict]): One `{"path", "shape", "values"}` record per
                    weight array, with the values flattened in row-major order.
            """
            return await self._propose(architecture, weights)

        async def evaluate(candidate_id: str) -> dict:
            """Score a candidate on the training batch. Costs one evaluation.

            Args:
                candidate_id (str): An id that `propose` returned, or "parent".
            """
            return await self._evaluate(candidate_id)

        self._agent = RecursiveLanguageModelAgent(
            data_model=AgentOutput,
            language_model=language_model,
            recursive=False,
            tools=[Tool(propose), Tool(evaluate)],
            instructions=get_default_instructions() + "\n\n" + WSP_INSTRUCTIONS,
            max_iterations=self.max_iterations,
            timeout=self.timeout,
        )

    def _agent_inputs(self, state):
        module = state.module
        return AgentInputs(
            description=state.variable.description,
            **state.candidates["parent"],
            max_params=module.max_params,
            input_fields=[
                FieldSpec(name=name, type=kind)
                for name, kind, _ in _fields(module.input_schema)
            ],
            output_fields=[
                OutputSpec(name=name, type=kind, allowed_values=values)
                for name, kind, values in _fields(module.output_schema)
            ],
            parent_reward=state.parent_reward,
            max_evaluations=self.max_evaluations,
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
