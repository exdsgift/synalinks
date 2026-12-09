"""The checks and the writer shared by the scripts that call a language model."""

import json
import os
from pathlib import Path

# The variable litellm reads the key from, by the provider prefix of the model id.
API_KEY_VARIABLES = {
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}
# The cap of the hackathon is shared with the rings experiment, whose `results/` folder
# records what it spent.
EARLIER = (Path(__file__).parent.parent / "weight_space_programming" / "results",)
# Spent outside both `results/` folders: the pilot, the development runs and the first
# full set of the rings experiment.
OUTSIDE_USD = 1.90


def check_api_key(model):
    provider = model.split("/", 1)[0]
    variable = API_KEY_VARIABLES.get(provider)
    if variable is None:
        raise SystemExit(
            f"Unsupported provider `{provider}`: use {sorted(API_KEY_VARIABLES)}."
        )
    if not os.environ.get(variable):
        raise SystemExit(f"Set {variable} to your `{provider}` API key.")


def recorded_cost(results):
    """The cost that the result files of `results` record, wherever they lie in it: a
    result moved to a subfolder, or set aside from the report, is money spent. The
    agent messages and the networks (`trajectories/`, `networks/`) are not results, and
    a result of a condition that uses no language model records no cost."""
    files = (
        f
        for f in results.rglob("*.json")
        if not {"trajectories", "networks"} & set(f.relative_to(results).parts)
    )
    return sum(json.loads(f.read_text()).get("cost", 0) for f in files)


def check_cap(results, projected_cost, cap_usd):
    """Refuse a run that would take the LM spend over `cap_usd`.

    The check does not cover a run that crashes after its LM calls, which leaves no
    result file, nor two runs that start at once.
    """
    if projected_cost < 0:
        raise SystemExit(f"The projected cost must not be negative: ${projected_cost}.")
    spent = OUTSIDE_USD + sum(recorded_cost(folder) for folder in (results, *EARLIER))
    if spent + projected_cost > cap_usd:
        raise SystemExit(
            f"Refusing to run: ${spent:.2f} spent plus ${projected_cost:.2f} projected "
            f"exceeds the ${cap_usd:.2f} cap."
        )


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
