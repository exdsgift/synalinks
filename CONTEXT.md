# Context: weight-space programming in Synalinks

**Weight-space programming**: an LM reads a neural network's raw weights and writes new weights (and possibly a new architecture) from a plain-language goal, without gradients.

**NeuralNetwork**: the module that runs a small neural network inside a Synalinks program; numeric input fields go in, a data model comes out. Inference only.

**KerasNetwork**: the trainable variable holding a network as data: its architecture, its named weights and a description.

**Candidate**: one proposed value of a trainable variable, competing in the optimizer's population.

**Valid candidate**: a candidate that passes every structural check (safe rebuild, matching weight paths and shapes, matching input/output shapes, working forward pass, within the parameter limit). Invalid candidates are rejected before any evaluation.

**Evaluation**: scoring one candidate on the training batch at the agent's request.

**Evaluation budget**: the maximum number of evaluations the agent may spend on one proposal; it resets at every proposal. A budget of zero means no evaluations inside a proposal (the agent still sees the parent's training reward, and the outer loop still selects on validation).

**Training batch / validation batch**: the agent may only ever see scores on the training batch; the validation batch alone decides whether a candidate survives.

**RLM optimizer** (working name): the optimizer that, for each proposal, runs a Recursive Language Model agent that writes and runs code against the network and finally submits a candidate.

**Weight record**: one named weight of a network: its path, its shape and its values.

**Allowlists**: the fixed sets of layer, container, dtype-policy, initializer and activation kinds a network config may contain; anything else makes the candidate invalid.

**Proposal**: one training step of the optimizer (one call of `propose_new_candidates`): one agent call that ends with one candidate assigned, or none. _Avoid_: using it for issue #390 or for a single `propose` call.

**Rejected candidate**: a `propose` call that fails validation or is refused because the candidate store is full; it costs no evaluation and is counted.

**Failed proposal**: a proposal that ends with no valid candidate, so the variable stays unchanged; it is counted. Choosing the parent also leaves the variable unchanged, but it is a choice, not a failure.

**Supplanting**: replacing one LM-driven module of a program (for example a `Decision`) with a NeuralNetwork that does the same job. The supplanted module costs one LM call per prediction; the supplanting network costs none. _Avoid_: "compiling", which names the subject's longer-term idea of turning a whole program into networks, one module at a time.

**Domain prior**: what the LM knows about the meaning of the input fields (their names and descriptions) before it sees any score. A prior-free task, such as the two rings, gives the LM none.
