
On Apple silicon the sandbox of the search agent runs in a microVM where the agent cannot import Keras. Its snippets work with NumPy and call the host tools `propose`, `evaluate` and `submit`.

::: synalinks.src.optimizers.weight_space_programmer
