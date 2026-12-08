"""Check from inside the agent's sandbox that it cannot load the dataset.

    python sandbox_check.py

It runs the real sandbox of `WeightSpaceProgrammer` with a scripted agent, so no
language model is called and nothing is spent. The agent's only snippet probes its
environment and prints one line per check: `OK` when the data is out of reach and `LEAK`
when it is not. The script exits with 1 on a `LEAK`, or when the probe did not finish.

The sandbox imports the packages installed in the environment, and scikit-learn bundles
this dataset: the runs of the experiment must happen where it is not installed (see the
README).
"""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import guards
import run_rlm
import task

# Importing the helper also applies that module's skip guard: Keras, jax and scipy come
# with the optional `synalinks[neural]` extra.
from synalinks.src.optimizers.weight_space_programmer_test import scripted_agent

PROBE = f"""
import os, socket

def check(name, leak, detail):
    print(("LEAK " if leak else "OK ") + name + ": " + detail)

try:
    import sklearn
    check("import sklearn", True, "importable, version " + sklearn.__version__)
except ImportError as error:
    check("import sklearn", False, repr(error))
try:
    socket.create_connection(("1.1.1.1", 443), timeout=5).close()
    check("connect to 1.1.1.1:443", True, "connected")
except OSError as error:
    check("connect to 1.1.1.1:443", False, repr(error))
try:
    socket.getaddrinfo("archive.ics.uci.edu", 443)
    check("resolve archive.ics.uci.edu", True, "resolved")
except OSError as error:
    check("resolve archive.ics.uci.edu", False, repr(error))
for path in ({task.CSV.name!r}, {str(task.CSV)!r}):
    check("see " + path, os.path.exists(path), "exists" if os.path.exists(path) else "no such file")
print("DONE")
"""
SNIPPETS = [  # probe, then propose the starting network and submit it
    PROBE,
    "c1 = propose(inputs['architecture'], inputs['weights'])['candidate_id']",
    "submit(result={'candidate_id': c1})",
]


async def probe():
    """The lines the probe printed in the sandbox."""
    results = Path(tempfile.mkdtemp())
    with (
        mock.patch.object(guards, "EARLIER", ()),  # no money is spent: no cap to check
        mock.patch.object(guards, "OUTSIDE_USD", 0.0),
        mock.patch.dict(os.environ, {"OPENAI_API_KEY": "unused"}),
        mock.patch("litellm.acompletion", side_effect=scripted_agent(SNIPPETS)),
    ):
        await run_rlm.main(25, 16, 0, "openai/scripted", 0.0, 1.0, results)
    (trajectory,) = (results / "trajectories").glob("*.json")
    messages = json.loads(trajectory.read_text())
    # A tool message holds the JSON of the snippet's result: its `stdout` among others.
    return [
        line
        for message in messages
        if message.get("role") == "tool"
        for line in json.loads(message["content"]).get("stdout", "").splitlines()
    ]


if __name__ == "__main__":
    lines = asyncio.run(probe())
    print("\n".join(line for line in lines if line.startswith(("OK ", "LEAK ", "DONE"))))
    if "DONE" not in lines or any(line.startswith("LEAK ") for line in lines):
        sys.exit(1)
