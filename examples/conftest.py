import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent


def pytest_collectstart(collector):
    # Each example folder is a flat set of scripts (`task`, `report`, `run_rlm`, ...)
    # run from inside the folder, and two folders share module names. Before pytest
    # imports a test module, forget the modules of the other example folders, so the
    # test and its `import task` get the ones next to it.
    if not isinstance(collector, pytest.Module):
        return
    here = collector.path.parent
    for name, module in list(sys.modules.items()):
        path = Path(getattr(module, "__file__", None) or "/").resolve()
        if path.parent.parent == EXAMPLES and path.parent != here:
            del sys.modules[name]
