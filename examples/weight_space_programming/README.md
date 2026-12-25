# Weight space programming: does a language model write better weights with evaluations?

A language model agent writes the weights of a small neural network by hand, and may
score its candidates a limited number of times. This experiment measures whether those
evaluations help. Each LM run gets a budget of 0, 10 or 25 evaluations, and a budget of 50
as a declared extra. It is compared with a random search that gets the same number of
evaluations and with ordinary backpropagation. A second set starts from a network too
small to solve the task, so that the agent has to grow it (see [Growth](#growth-a-start-too-small-to-solve-the-task)).
A third set makes 6 proposals in one run, each from the best network so far, on both
starts (see [Several proposals per run](#several-proposals-per-run)). A last set compares
every LM condition with an evolution strategy that climbs, at the same budget (see
[Against an evolution strategy](#against-an-evolution-strategy)). Two later sections test
those results: the baselines run on
[hundreds of seeds](#against-hundreds-of-seeds-and-searches-that-add-units), with searches
that can add units, and a [replication on new data](#replication-of-the-growth-on-new-data)
repeats the growth, with its criterion fixed first.

The pieces come from this branch:
- `NeuralNetwork`, a Synalinks module that holds a Keras network as a trainable
  variable;
- `WeightSpaceProgrammer`, an optimizer that hands that variable to a
  `RecursiveLanguageModelAgent`.

The agent works in a sandbox through three host tools:
- `propose(architecture, weights)` checks a whole network and stores it as a
  candidate;
- `evaluate(candidate_id)` runs the program on the training batch with that candidate
  and spends one evaluation;
- `submit` keeps one candidate.

The agent never sees the data.

## Success criterion

The criterion was fixed in the design before any run, in commit
[`74aed07`](https://github.com/exdsgift/synalinks/commit/74aed0749303c4875c742c6d71538e8ed1b1eeee).
Over 3 seeds, the mean test accuracy at budget 25 must be:
- at least 10 points above the mean at budget 0;
- above the mean of random search with 25 evaluations.

`report.py` applies it, and gives no verdict unless each of the three conditions has
all 3 seeds.

Budget 50, random search 50, the growth set, the set with several proposals and the
evolution strategy below were added after the first set was committed. They are declared extras: none of them changes this criterion, and every run
of every extra is reported.

## Setup

The settings are in [`task.py`](task.py) and are the same for every run.

| What | Setting |
| --- | --- |
| Data | Two concentric rings: radius 1.0 for label `"a"`, radius 2.0 for label `"b"`. Gaussian radial noise σ = 0.25, uniform angles, balanced classes. Two features named `x0` and `x1`. Data seed 0 for every run, except in the replication, where it is the run seed. |
| Splits | 200 train, 200 validation, 1,000 test rows |
| Starting network | `Sequential([Input((2,), name="features"), Dense(8, activation="relu", name="hidden"), Dense(2, name="output")], name="network")`, 42 parameters. Keras default initialization with the run's seed; argmax over the two logits. |
| Size limit | `max_params` = 1,000 |
| Program and reward | `NeuralNetwork` in a functional program, `ExactMatch` |
| LM | `LanguageModel(model="openai/gpt-5.5")`, no temperature (GPT-5.5 accepts only its default), `max_iterations=30`, `timeout=60` |
| Training | `fit(x_train, y_train, validation_data=(x_val, y_val), batch_size=200, validation_batch_size=200, minibatch_size=None, epochs=1)`: one proposal per run |
| Test accuracy | `evaluate(x_test, y_test, batch_size=1000)` |

Outside the replication, the run seed sets only the network's initialization and, for
random search and the evolution strategy, their perturbations.

The conditions:
- **LM, budget 0, 10, 25 or 50** ([`run_rlm.py`](run_rlm.py)): the agent gets that many
  `evaluate` calls.
- **Random search, budget 10, 25 or 50** ([`run_random_search.py`](run_random_search.py)):
  each candidate is a Gaussian perturbation (std 0.1) of the starting weights, scored
  with the same `evaluate`. The best one is kept.
- **(1+1)-ES, the same budgets and starts** (`run_random_search.py --strategy es`, an
  extra): a search that climbs, described in
  [Against an evolution strategy](#against-an-evolution-strategy).
- **Backprop** ([`run_backprop.py`](run_backprop.py)): Adam on the same starting
  weights, for 500 full-batch epochs, at learning rates 1e-3, 3e-3 and 1e-2. The rate
  with the best validation accuracy is kept, the lowest one on a tie.

### What the agent receives

The description the agent gets, which names neither the features' meaning nor the
rule:

```text
Binary classification of points with two numeric features
```

`WSP_INSTRUCTIONS`, quoted exactly as the agent receives it. It follows the default
instructions of `RecursiveLanguageModelAgent`:

```text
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
  only from these layers: `InputLayer`, `Dense`, `Dropout`, `Activation` and `ReLU`. A layer's `build_config` may be null:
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
```

## Results

Budgets 0, 10 and 25, random search 10 and 25, and backprop ran on commit `467e1e43`,
3 seeds each. Budget 50 ran on commit `4d410ed5`, and random search 50 and the growth set
on `2fe8bcb4`; none of those commits changes the optimizer. The files are in
[`results/`](results/): one JSON per run, the agent's messages in
`results/trajectories/`, the networks of six runs in `results/networks/`, and
[`results/summary.md`](results/summary.md), which `report.py` writes.

| Condition | Seeds | Mean ± std | Per seed |
| --- | --- | --- | --- |
| LM, budget 0 | 3 | 0.504 ± 0.006 | s0 0.511, s1 0.500, s2 0.500 |
| LM, budget 10 | 3 | 0.523 ± 0.000 | s0 0.523, s1 0.523, s2 0.523 |
| LM, budget 25 | 3 | 0.717 ± 0.043 | s0 0.743, s1 0.667, s2 0.740 |
| LM, budget 50 (extra) | 3 | 0.805 ± 0.130 | s0 0.955, s1 0.743, s2 0.718 |
| Random search, budget 10 | 3 | 0.530 ± 0.042 | s0 0.513, s1 0.578, s2 0.500 |
| Random search, budget 25 | 3 | 0.537 ± 0.039 | s0 0.533, s1 0.578, s2 0.500 |
| Random search, budget 50 (extra) | 3 | 0.532 ± 0.046 | s0 0.533, s1 0.578, s2 0.486 |
| Backprop | 3 | 0.970 ± 0.002 | s0 0.972, s1 0.970, s2 0.969 |

The standard deviation is the sample one (ddof = 1). Backprop chose a learning rate of
3e-3 for every seed.

**Verdict: met.**
- Budget 25 minus budget 0: **+0.213**, against the ≥ +0.10 required.
- Budget 25 minus random search 25: **+0.180**, against the > 0 required.

A first full set, run before upstream `main` was merged into this branch, met the
criterion too: +0.148 and +0.124 (its results are in [`d13e58c2`](https://github.com/exdsgift/synalinks/commit/d13e58c2)). The merge changed the trainer and the format of the
agent's messages, so every condition was run again on the merged code.

**Budget 50 (extra).** The mean is 0.805 ± 0.130, 0.089 above budget 25 and 0.273 above
random search with 50 evaluations, which stays at 0.532. The spread is wide: one seed
reached 0.955, 1.5 points under backprop, and the other two 0.743 and 0.718, the level of
budget 25. Three seeds cannot tell budget 50 from budget 25. All three runs spent all 50
evaluations.

![Test accuracy by condition](results/accuracy.png)

### Cost

| Condition | Seed | Cost (USD) | Total tokens | Wall (s) |
| --- | --- | --- | --- | --- |
| LM, budget 0 | s0 | 0.1260 | 18,830 | 95 |
| LM, budget 0 | s1 | 0.1404 | 14,778 | 112 |
| LM, budget 0 | s2 | 0.0779 | 8,574 | 69 |
| LM, budget 10 | s0 | 0.1395 | 19,918 | 91 |
| LM, budget 10 | s1 | 0.2100 | 40,353 | 149 |
| LM, budget 10 | s2 | 0.1235 | 24,581 | 88 |
| LM, budget 25 | s0 | 0.2010 | 24,538 | 153 |
| LM, budget 25 | s1 | 0.2629 | 37,926 | 203 |
| LM, budget 25 | s2 | 0.1916 | 28,708 | 147 |
| LM, budget 50 | s0 | 0.2043 | 43,488 | 234 |
| LM, budget 50 | s1 | 0.2555 | 37,109 | 258 |
| LM, budget 50 | s2 | 0.2807 | 46,952 | 243 |
| LM, 1 hidden unit, budget 25 | s0 | 0.2171 | 31,408 | 171 |
| LM, 1 hidden unit, budget 25 | s1 | 0.2234 | 40,476 | 209 |
| LM, 1 hidden unit, budget 25 | s2 | 0.2012 | 48,708 | 141 |

The 9 runs of the registered set cost $1.47. Budget 50 cost $0.74 more and the growth set
$0.64. The cap for the whole experiment was €30, which is $32.40 at the ECB reference
rate of 1.0801 USD per EUR, and the supplanting demo in `examples/supplanting_decision`
shares it. `run_rlm.py` enforces it: it adds the cost that the result files record in
`results/` (subfolders included, so `results/excluded/` counts) and in the demo's
`results/`, plus the $1.90 that the pilot, the development runs and the first full set
cost outside both, and refuses a run that would pass `--cap-usd`, which defaults to
32.40. These runs started before the check counted the other folder and the $1.90: the
registered set used `--cap-usd 30.48`, the extras `--cap-usd 30.50`, and before each
growth run the demo's recorded spending was subtracted from it by hand.
The check does not cover a run that crashes after its LM calls, which leaves no result
file, nor two runs that start at once.

![Cost per LM run](results/cost.png)

### What the agent did

- **Budget 0.** The agent cannot score anything. Seed 0 swapped the two outputs of the
  starting network, seed 1 wrote a constant classifier, and seed 2 kept the starting
  network. All three end at chance.
- **Budgets 10 and 25.** The agent ignores the starting weights and probes the task
  with batches of hand-written hypotheses. Each one is a small network whose units it
  set up itself:
  - constant classifiers;
  - linear rules on the sign of `x0`, `x1`, `x0 + x1` and `x0 − x1`, then on thresholds;
  - shapes built from ReLU pairs: a diamond `|x0| + |x1| < t`, a square, an octagon, a
    corner.

  It reads `reward` and `reward_by_class` and moves to the next batch.
- **Budget 10.** All three seeds spend the budget on the same first probes and submit
  the same rule, `x0 − x1 > 0` for `"b"`, which scored 0.545 on the training batch. That
  is why the three seeds score the same 0.523.
- **Budget 25.**
  - Seed 0 reached 0.743. Its probes scored `x0 < −1` for `"b"` at 0.675 and `x0 > 1`
    for `"b"` at 0.58. After its last evaluation it combined the two into "`"b"` when
    `x0 < −1` or `x0 > 1`" and submitted that rule without scoring it.
  - Seed 2 reached 0.740 with a corner: `"b"` when
    `relu(−x0 − 0.5) + relu(−x1 − 0.5) > 1`.
  - Seed 1 reached 0.667 with "outside a square of half-width 0.75".

- **Budget 50.** All three runs spent all 50 evaluations, in 6 or 7 turns.
  - Seed 0 reached 0.955. After linear and threshold probes it tried `"b"` when any
    coordinate is far from zero, the sum `relu(x0 − t) + relu(−x0 − t) + relu(x1 − t) +
    relu(−x1 − t)` above 0. It scored 0.81 at `t` = 1.0 and 0.945 at 1.25, and a sweep
    from 1.1 to 1.5 peaked at 0.95 for 1.3 and 1.35. It submitted `t` = 1.3, a square
    of half-width 1.3 around the ring of radius 1.5, using 4 of the 8 hidden units.
  - Seed 1 reached 0.743 with `"a"` when `−1 < x0 < 1` (0.755 on the training batch).
  - Seed 2 reached 0.718. It built diamonds `|x0 − cx| + |x1 − cy| < r`, but always with
    the inside labelled `"b"`, never `"a"`, and none scored above 0.52. It submitted `"b"`
    when `x0 > 1.2` or `x1 > 1.5` (0.675 on the training batch).

Every weight comes from rules the agent wrote, so the networks can be read: each is a
handful of half-planes and a threshold. No rule is round. The closest to the ring is the
square of seed 0 at budget 50.

### Snippets flagged for manual review

`report.py` flags any snippet that contains `grad`, `lstsq`, `optimize`, `fit(` or
`epoch`. It flagged one of the 79 snippets: snippet 6 of `rlm_b50_s1`, a comment about
"unevaluated degradation" before `submit`, a false positive. All 79 snippets were also
searched for `linalg`, `polyfit`, `scipy`, `sklearn` and `minimize`, with no match. The
snippets of budget 25, budget 50 and the growth set were read by hand: they hold only
hand-written hypotheses and their evaluation.

### Limits

- **The task is a toy.** Two features and a radial boundary are a textbook case. These
  results say nothing about tasks without a simple closed-form boundary, or about
  larger networks.
- **A simple evolution strategy comes close on this start.** Random search perturbs the
  starting weights and barely moves in 25 or 50 tries. A (1+1)-ES that climbs reaches
  0.687 with 25 evaluations over 3 seeds, and 0.659 over 300, against 0.717 for the LM,
  and is ahead at 10 (see [Against an evolution strategy](#against-an-evolution-strategy)).
- **Three seeds are few**, for the baselines too: over 300 seeds random search averages
  0.576 at budget 25, not 0.537. The first full set gave 0.661 ± 0.100 at budget 25
  ([`d13e58c2`](https://github.com/exdsgift/synalinks/commit/d13e58c2)), this one 0.717 ± 0.043. At budget 50 the seeds range from 0.718 to 0.955.
- **Budget 10 is no better than random search**, and below the evolution strategy.
- **The agent grows networks only a little** (see [Growth](#growth-a-start-too-small-to-solve-the-task)).
- **Backprop is far ahead**: 0.970, where 0.977 is the best that any classifier can expect
  on these rings. The case for this method is a network that has to be readable, not
  accuracy.

## Growth: a start too small to solve the task

In all 9 committed LM runs of budgets 0, 10 and 25, every `propose` call put the agent's
weights into the 2→8→2 architecture it was given. No run ever changed the architecture,
so those runs say nothing about growing a network. Eight hidden units are enough for
every rule the agent tried.

This set starts from a network that cannot solve the task, so the agent has to grow it
to score:

```python
keras.Sequential(
    [
        keras.Input((2,), name="features"),
        keras.layers.Dense(1, activation="relu", name="hidden"),
        keras.layers.Dense(2, name="output"),
    ],
    name="network",
)
```

It has 7 parameters, and `max_params` stays 1,000. With one ReLU unit both logits depend
on the input only through one projection `w·x + b`, so the network can only cut the
plane with a line, and no line separates two concentric rings. Backprop on this start
scores 0.617 ± 0.002. `run_backprop.py --hidden N` runs the protocol above for a start of
`N` hidden units, 3 seeds each, and the files are in `results/`:

| Hidden units | 1 | 2 | 3 | 4 | 8 |
| --- | --- | --- | --- | --- | --- |
| Parameters | 7 | 12 | 17 | 22 | 42 |
| Test accuracy, mean ± std | 0.617 ± 0.002 | 0.757 ± 0.005 | 0.935 ± 0.018 | 0.958 ± 0.001 | 0.970 ± 0.002 |
| Per seed | 0.618, 0.617, 0.615 | 0.756, 0.752, 0.762 | 0.938, 0.952, 0.916 | 0.959, 0.957, 0.959 | 0.972, 0.970, 0.969 |

The 8-unit column is the `Backprop` row of the results above. Of the 12 runs on the other
starts, 7 picked the top of the learning-rate grid, 1e-2 (the 1-unit seed 0, the 2-unit
seed 0, the 3-unit seeds and the 4-unit seeds 1 and 2), so the columns are what this
grid gives, not a bound. With it, backprop needs 3 to 4 units to reach the rings. The
agent may reach them by any change of the architecture: widening the layer, adding a
layer, or writing a new network. Nothing requires the change to preserve what the start
computes (Net2Net), and the agent never uses the start's weights anyway.

The conditions, 3 seeds each, all on this start (`--hidden 1`, which tags the result
files `_h1`): the LM at budget 25, random search with 25 evaluations (which perturbs the
weights and cannot change the architecture), and backprop. The criterion below was
written in `report.py` and its test before any LM run of this set. The backprop and
random search runs, which call no LM, ran first.

**Growth criterion.** Over 3 seeds, on the 1-hidden-unit start:
- the network kept at budget 25 has more parameters than the start in at least 2 seeds;
- the mean test accuracy at budget 25 is at least the mean of backprop plus 0.10;
- it is above the mean of random search with 25 evaluations.

It is an extra criterion. The registered one above is unchanged, and `report.py` gives no
growth verdict unless each of the three conditions has all 3 seeds.

### Growth results

The growth set ran on commit `2fe8bcb4`. All 9 runs are kept.

| Condition | Seeds | Mean ± std | Per seed |
| --- | --- | --- | --- |
| LM, 1 hidden unit, budget 25 | 3 | 0.656 ± 0.054 | s0 0.718, s1 0.626, s2 0.624 |
| Random search, 1 hidden unit, budget 25 | 3 | 0.583 ± 0.053 | s0 0.522, s1 0.610, s2 0.616 |
| Backprop, 1 hidden unit | 3 | 0.617 ± 0.002 | s0 0.618, s1 0.617, s2 0.615 |

The network the LM kept, next to the start:

| Seed | Layer widths | Parameters (start → kept) |
| --- | --- | --- |
| s0 | 3, 2 | 7 → 17 |
| s1 | 2, 2 | 7 → 12 |
| s2 | 2 | 7 → 6 |

Random search kept 7 parameters in every seed: it cannot change the architecture.

**Verdict: not met.**
- Grew in 2 of 3 seeds (s0 and s1), against the ≥ 2 required.
- Budget 25 minus backprop: **+0.039**, against the ≥ +0.10 required. This clause fails.
- Budget 25 minus random search 25: **+0.073**, against the > 0 required.

The three runs cost $0.64 together.

What the agent did:
- None of the three used Net2Net. Each rewrote the list of layers of the architecture and
  wrote new weights from scratch, never copying the start's unit. No network is wider
  than 4 units, and none found the ring, which backprop reaches with 3 to 4 units.
- **Seed 0 (0.718).** Its first probes dropped the hidden layer to test linear rules. It
  then wrote networks of 2 to 4 units: quadrant and wedge rules, and diamonds
  `|x0| + |x1|` inside and outside thresholds 0.5 to 1.2. It submitted a 3-unit network,
  `"b"` when `|x0| − x1 > 1` (0.72 on the training batch).
- **Seed 1 (0.626).** It widened the layer to 2 units and used the pair to write a line
  exactly, since `relu(f) − relu(−f) = f`. Its best, `"b"` when `x0 + x1 < −1.5` (0.66),
  is a 12-parameter network that computes a line. This seed counts as grown by parameters,
  but the network can do nothing a 7-parameter one could not.
- **Seed 2 (0.624).** It removed the hidden layer, so the kept network has 6 parameters,
  fewer than the start. Two of its proposals were rejected, because the weight paths did
  not match the network it had written; it read the error and fixed it. It then probed
  linear rules and unions of two half-planes, and submitted `"b"` when `x1 < −1.0` (0.645).

The criterion counts parameters, so seed 1 passes its first clause although the network
computes a line. Read alone, the result is that the agent changes the architecture to
express the rules it wants to test, and that 25 evaluations were not enough to find a
rule that cuts the plane in a ring. The growth did not pay.

## Several proposals per run

Every run above makes one proposal: one agent writes one network, and the run ends.
Issue #390 asks for more: writing a network, then tuning and growing it until it solves
the task. In this set the optimizer makes 6 proposals in one `fit`, each one starting
from the best network so far.

- **How.** `--proposals 6` runs `fit` for 6 epochs of one batch, so each epoch is one
  proposal, with `population_size=1`. Each proposal is a new agent in a new sandbox,
  with a budget of 25 evaluations, so 150 per run. It sees the parent network and that
  network's mean reward on the training batch, and nothing of the earlier proposals.
- **The parent.** Each child is scored on the 200 validation rows, and the next
  proposal starts from the best child so far. "Best" is the optimizer's lower confidence
  bound, `reward - 0.25 / sqrt(reward_count)`. The kept network is measured again at
  every epoch, so a new child must beat it by about 2 to 4 validation rows to replace
  it. The start never enters the population, so the network of proposal 1 is kept
  whatever its score.
- **Records.** After each proposal, a callback keeps the network in memory, with its
  validation reward, its size, and the cost and agent turns of the proposal. Each kept
  network is scored on the test split after `fit`, so no test score touches the training.

Random search runs the same way, with `run_random_search.py --proposals 6`: 25
perturbations per proposal, from the best network so far.

Both criteria were written in `report.py` and its test in commit
[`71a6baa9`](https://github.com/exdsgift/synalinks/commit/71a6baa9), before any run of
this set, LM or random search. They compare means over 3 seeds, on the network kept
after the proposal named:
- **A, iterating, from the default start.** The mean after proposal 6 is at least the
  mean after proposal 1 of the same runs plus 0.10, and at least random search with 6
  proposals plus 0.10. The distance to backprop is reported, with no threshold.
- **B, growing, from the 1-hidden-unit start.** The growth criterion above, with 6
  proposals: the kept network has more parameters than the start in at least 2 seeds,
  its mean is at least backprop on that start plus 0.10, and it is above random search
  with 6 proposals. Whether the mean reaches 0.90 is reported apart, with no verdict.

### Results with several proposals

The set ran on commit `28816a1a`. All 12 runs are kept. Mean test accuracy after each
proposal, 3 seeds each:

| Condition | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| LM, default start | 0.725 | 0.749 | 0.855 | 0.864 | 0.865 | 0.894 |
| Random search, default start | 0.537 | 0.606 | 0.646 | 0.676 | 0.720 | 0.737 |
| LM, 1 hidden unit | 0.758 | 0.780 | 0.886 | 0.897 | 0.897 | 0.897 |
| Random search, 1 hidden unit | 0.583 | 0.583 | 0.583 | 0.583 | 0.583 | 0.583 |

![Test accuracy by number of proposals](results/proposals.png)

Each LM run, with the network it kept after proposal 6:

| Start | Seed | After proposal 1 | After proposal 6 | Layer widths | Parameters (start → kept) | Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| Default | s0 | 0.620 | 0.983 | 64, 2 | 42 → 322 | 1.4311 |
| Default | s1 | 0.942 | 0.976 | 8, 2 | 42 → 42 | 1.3990 |
| Default | s2 | 0.612 | 0.724 | 8, 2 | 42 → 42 | 1.6544 |
| 1 hidden unit | s0 | 0.932 | 0.976 | 32, 2 | 7 → 162 | 1.1740 |
| 1 hidden unit | s1 | 0.740 | 0.739 | 2, 2 | 7 → 12 | 1.3637 |
| 1 hidden unit | s2 | 0.603 | 0.976 | 16, 2 | 7 → 82 | 1.4477 |

**Criterion A: met.**
- Proposal 6 minus proposal 1: **+0.170**, against the ≥ +0.10 required.
- Proposal 6 minus random search with 6 proposals: **+0.158**, against the ≥ +0.10
  required.
- Backprop minus proposal 6: +0.076, reported with no threshold.

**Criterion B: met.**
- Grew in 3 of 3 seeds, against the ≥ 2 required.
- Proposal 6 minus backprop on the 1-hidden-unit start: **+0.280**, against the ≥ +0.10
  required.
- Proposal 6 minus random search with 6 proposals: **+0.314**, against the > 0 required.
- Reported apart: the mean is 0.897, below 0.90.

The 6 LM runs cost $8.47 together, from $1.17 to $1.65 each.

What the agent did:
- **The rule that solves the rings is a polygon, with one side per hidden unit.** Each
  ReLU unit looks along a direction `d`, the directions `(cos θ, sin θ)` go around the
  circle, and the output adds the units to the logit of `"b"`, so the network answers
  `"b"` outside a regular polygon. The four runs that end at 0.976 or above all wrote
  one. Three of them set its size in each unit, as `relu(d·x − t)`; the run drawn below
  adds `relu(d·x)` and sets the size in the output bias. The borders they end with lie
  between 1.4 and 1.55 from the center, between the rings at 1 and 2.
- **Growing means more sides.** From the 1-hidden-unit start, seed 0 went to 4, 8 and
  then 32 units (figure below). Seed 2 first removed the hidden layer (6 parameters),
  then wrote 4 and 16 units. From the default start, seed 0 widened to 64 units at
  proposal 5, for +0.005; seed 1 reached 0.976 with an octagon in the 8 units it had.
- **Two seeds stalled.** Default seed 2 stayed at 0.612 for three proposals and ended at
  0.724, after a polygon in its last proposal. On the 1-hidden-unit start, seed 1 kept
  the 2-unit network of its first proposal: no later child replaced it.
- **No proposal fits the data.** None of the 261 snippets of the 36 proposals contains a
  flagged word (`grad`, `lstsq`, `optimize`, `fit(`, `epoch`).

![The border between the two answers of the network after proposals 1, 2 and 3: a square with 4 hidden units, an octagon with 8, a 32-sided polygon close to a circle with 32](results/polygons.png)

*The networks of seed 0 from the 1-hidden-unit start, on the 1,000 test points. The
network answers `"a"` inside the border. Proposals 4 to 6 kept the network of proposal 3.
The runs did not write their networks to disk: [`replay.py`](replay.py) gets them back
from the recorded messages (see [Rerun](#rerun)).*

What these results do not show:
- **The budget is six times larger.** A run spends 150 evaluations, against 25 for the
  single-proposal runs. Random search with the same 6 × 25 is the baseline that matches
  it, and it reaches 0.737 and 0.583 over 3 seeds (0.724 and 0.574 over 300).
- **The random search of criterion B cannot add a unit**, and neither can backprop. A
  search that can reaches 0.852 (see
  [below](#against-hundreds-of-seeds-and-searches-that-add-units)). In the figure, the
  lines of the three searches are means over 300 seeds.
- **Backprop is still ahead from the default start**: 0.970 against 0.894, with one seed
  in three stalled at 0.724.
- **Three seeds.** The per-seed spread is wide, from 0.724 to 0.983 on the same start.

## Against an evolution strategy

Random search perturbs the starting weights and never climbs, so beating it says little.
This last set, a declared extra, adds a search that climbs: a (1+1)-ES with the
one-fifth success rule (Rechenberg, 1973), run by `run_random_search.py --strategy es`.
- **A child** adds Gaussian noise of std σ to every weight of the best network of the
  proposal so far. It replaces that network when its reward on the training batch, from
  the same `evaluate`, is at least as high.
- **The step σ** starts at 0.1, the std of random search. After each evaluation it is
  multiplied by `exp((s − 1/5) / √(n + 1))`, where `s` is 1 for a success and 0
  otherwise and `n` is the number of weights, so it holds steady when one child in five
  succeeds. It carries over to the next proposal.
- **Like random search** it never changes the architecture, calls no LM and repeats its
  numbers exactly. σ was not tuned.

CMA-ES was not used: at 42 weights its default population is 15 children, so 25
evaluations are under two generations and its covariance never adapts.

The protocol was committed before any run, in
[`aa946251`](https://github.com/exdsgift/synalinks/commit/aa946251) on the plan branch,
with no threshold: the registered criteria above stay against random search. The 18 runs,
the six conditions of random search with 3 seeds each, ran on commit
[`dd18e7fe`](https://github.com/exdsgift/synalinks/commit/dd18e7fe). Mean test
accuracy:

| Condition | LM | (1+1)-ES | Random search | LM minus ES |
| --- | --- | --- | --- | --- |
| Budget 10 | 0.523 | 0.632 ± 0.106 | 0.530 | −0.109 |
| Budget 25 | 0.717 | 0.687 ± 0.056 | 0.537 | +0.029 |
| Budget 50 | 0.805 | 0.745 ± 0.106 | 0.532 | +0.061 |
| 1 hidden unit, budget 25 | 0.656 | 0.575 ± 0.054 | 0.583 | +0.081 |
| Default start, 6 proposals of 25 | 0.894 | 0.833 ± 0.163 | 0.737 | +0.061 |
| 1 hidden unit, 6 proposals of 25 | 0.897 | 0.591 ± 0.063 | 0.583 | +0.306 |

The per-seed results are in [`results/summary.md`](results/summary.md), and the ES lines
are in both plots.

What this set shows:
- **On the default start, the ES comes close.** These are 3 seeds; the next section has
  300. With 25 evaluations it reaches 0.687,
  0.03 below the LM, a gap smaller than the spread of either over 3 seeds. With 10 it is
  ahead, 0.632 against 0.523. The LM leads by 0.06 at 50 and with 6 proposals, where the
  spreads are 0.10 to 0.16. At 25 and 50 evaluations, more than half of the lead over
  random search comes from climbing, not from the LM.
- **Black-box search can solve the rings.** With 6 proposals of 25, ES seed 1 reaches
  0.964, near the LM's best seeds at 0.983 and 0.976.
- **Where the network has to grow, a search that cannot grow it is stuck.** From the
  1-hidden-unit start, the ES stays at 0.575 with one proposal and 0.591 with six, the
  level of random search and of backprop (0.617): one unit cannot separate the rings, whatever its weights.
  With 6 proposals the LM grew the network in every seed and reached 0.897. The next
  section gives the search the same freedom.

## Against hundreds of seeds, and searches that add units

The sets above leave two gaps. Three seeds say little about a baseline that costs nothing.
And from the 1-hidden-unit start, every baseline is stuck with one unit, so the lead of the
LM there only shows that growing helps, not that a language model is needed to grow.

[`many_seeds.py`](many_seeds.py) fills both, without a language model. It is a NumPy copy
of the search loops, which first repeats the 36 committed results of random search and of
the ES, proposal by proposal, and stops if one differs. It then runs 300 seeds per
condition, and adds two searches that can grow the network:
- **Adding random units.** Each child is the best network plus one ReLU unit, whose five
  weights are drawn from N(0, 1). It is kept if its training reward is higher.
- **(1+1)-ES that adds units.** Half of the children also get such a unit before the noise.

It is a declared extra, written after every LM run above. The registered verdicts keep
their 3 seeds. The last column is a one-sided p-value: how often as many seeds of the
baseline as there are LM runs, drawn at random, average at least as much as the LM.

| Condition | LM, 3 runs | Baseline, 300 seeds | Mean ± std | As good as the LM by luck |
| --- | --- | --- | --- | --- |
| Budget 25 | 0.717 | Random search | 0.576 ± 0.052 | < 1% |
| | | (1+1)-ES | 0.659 ± 0.078 | 11% |
| Budget 50 | 0.805 | Random search | 0.586 ± 0.055 | < 1% |
| | | (1+1)-ES | 0.710 ± 0.088 | 4% |
| 6 proposals of 25 | 0.894 | Random search | 0.724 ± 0.094 | < 1% |
| | | (1+1)-ES | 0.790 ± 0.107 | 4% |
| | | Adding random units | 0.854 ± 0.083 | 22% |
| 1 hidden unit, budget 25 | 0.656 | (1+1)-ES | 0.593 ± 0.049 | < 1% |
| | | Adding random units | 0.646 ± 0.081 | 40% |
| 1 hidden unit, 6 proposals of 25 | 0.897 | (1+1)-ES | 0.624 ± 0.025 | < 1% |
| | | (1+1)-ES that adds units | 0.830 ± 0.085 | 9% |
| | | Adding random units | 0.852 ± 0.085 | 19% |

Every condition and baseline is in [`results/summary.md`](results/summary.md).
The p-values have no correction for the number of comparisons.
- **The lead over the registered random search is real.** Luck gives it less than once in
  100, on both starts, from 25 evaluations on. A random search over fresh N(0, 1) weights,
  not around the start, gets 3% with 25. With 10, the LM is behind every baseline.
- **The lead over a search that climbs is not settled.** From 8 hidden units and with 25
  evaluations or more, the ES does as well as the LM in 4% to 11% of the draws, and the ES
  with a larger first step in 6% to 17%.
- **Growing does not need a language model.** From 1 hidden unit, adding random units
  reaches 0.852 with the same evaluations. Three runs of the LM cannot tell 0.897 from it.
- **What the LM does more often is finish.** Two of its three runs from 1 hidden unit pass
  0.95, against 3% to 5% of the seeds of the searches that add units. That threshold was
  chosen after seeing the runs, so the next section tests it on new ones.

How far there is to go: the rings overlap, and no classifier can expect more than 0.977
(a circle of radius 1.5, two standard deviations from each ring). One line, which is all
that one ReLU unit draws, gets at most 0.63.

## Replication of the growth, on new data

This set repeats the run from 1 hidden unit with 6 proposals of 25, to test the last point
above. The criterion, the runs and the analysis were fixed in commit
[`296a9034`](https://github.com/exdsgift/synalinks/commit/296a9034), before any of its LM
runs:
- **Runs.** Five, with `openai/gpt-5.5` and seeds 3 to 7. Each draws its own rings
  (`--new-data`, data seed = run seed), so a run no longer shares its 200 training rows
  and its test rows with the others.
- **Provider.** The model is called through OpenRouter
  (`openrouter/openai/gpt-5.5`), where the earlier runs called OpenAI. This is the one
  point settled after that commit, also before any run. OpenRouter may serve the model
  from OpenAI or from Azure, so a small difference from the earlier runs cannot be
  ruled out.
- **Criterion.** At least 2 of the 5 end at a test accuracy of 0.95 or more. The best
  regular triangle around the center gets 0.892, and the best square 0.955.
- **Comparison.** On 1,000 new draws of the rings, the ES that adds units passes 0.95 in
  5.6% of the seeds, and adding random units in 4.2%. At 5.6%, a search would meet the
  criterion by luck 2.8% of the time. A stronger search could do better. An LM that solves
  two runs in three would meet it 95% of the time, and one that solves one run in three
  54%.
- **No selection.** Every run counts, and none is repeated, except after a crash or a
  failed language model call. A run that crashes before it writes a result is started
  again with the same seed. So is a run with a call given up for good (`failed_calls`
  above 0), whether the provider or the model caused it. Its files go to
  `results/excluded/`, where their cost still counts. A run stopped by hand is not a crash:
  it gets a result file written by hand, with a test accuracy of 0. The output of every
  run, restarted ones included, is kept in `results/replication_s<seed>.txt`.

It is the same task with new points: it says nothing about other tasks. Each run also saves
its networks in `results/networks/`.

### Results of the replication

**Met: 5 of 5**, against the ≥ 2 required. The five runs, on commit
[`f45187a0`](https://github.com/exdsgift/synalinks/commit/f45187a0), are the only ones: none
crashed, had a failed call or was started again. Test accuracy after each proposal:

| Seed | 1 | 2 | 3 to 6 | Hidden units | Expected accuracy | Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| s3 | 0.858 | 0.970 | 0.970 | 8 | 0.973 | 1.0974 |
| s4 | 0.627 | 0.979 | 0.979 | 64 | 0.977 | 1.2679 |
| s5 | 0.707 | 0.966 | 0.966 | 8 | 0.975 | 1.6736 |
| s6 | 0.977 | 0.977 | 0.977 | 64 | 0.976 | 1.4217 |
| s7 | 0.721 | 0.721 | 0.967 | 4 | 0.955 | 1.7581 |

The expected accuracy is that of the kept network over the whole distribution of the rings,
not only its 1,000 test points. The runs cost $7.22 together, above the $6.65 expected.
Only the count of 5 and its chance are the analysis fixed before the runs. The rest of this
section was added after them, and no script here writes it.

- **The LM solves the task where a search that adds units seldom does.** It averages 0.972 ±
  0.006. On 1,000 new draws the ES that adds units averages 0.839 and adding random units
  0.865. Even at 5.6%, the rate at which that ES passes 0.95, five in five would happen less
  than 0.1% of the time.
- **These five draws are not unusually easy.** On them, with 200 seeds each, the ES passes
  0.95 in 6.3% of the runs and adding random units in 2.9%, against 5.6% and 4.2% on the
  1,000 draws.
- **Five runs are few.** Five in five also fits an LM that solves only 55% of its runs (95%
  confidence, one-sided). The three earlier runs of this kind solved two in three.
- **A guess about the shape probably helps.** The recorded reasoning names circles, among
  other shapes, in the first proposal of all five runs, in one of them as "classic patterns
  like circles and moons". Each kept network is again a polygon, with 4, 8 or 64 sides.
  Rings are a textbook shape, so these runs say little about a border that is not one, and a
  search told to try polygons could do as well.
- **The agent never saw the data.** Five Claude sessions, one per run, read all 212 snippets.
  They found no access to rows, files or the code of the task, and no gradient or fit: the
  agent tries radii and thresholds by hand and scores them with `evaluate`.
- **The provider returned more than OpenAI did.** With each answer OpenRouter may send a
  summary of the reasoning, which Synalinks sends back in the next turns of the proposal.
  The model does not seem to have received it: without that text, the recorded input tokens
  leave 2,521 to 2,535 per call for the instructions, as in the three earlier runs of this
  kind (2,521 to 2,530), and with it 2,053 to 2,233.

## How the language model was used

- **Final runs:** the optimizer calls `openai/gpt-5.5` through litellm, for every LM run
  above. The five runs of the replication reach it through OpenRouter.
- **Pilot:** one run on `openrouter/anthropic/claude-haiku-5.5` measured the cost per
  run before the final set. It is not part of the results.
- **Inside the sandbox:** the agent writes Python snippets that run there, and calls
  `propose`, `evaluate` and `submit` as host tools.
- **No LM in the baselines:** random search, the evolution strategy and backprop call
  no language model.

On Apple silicon the sandbox runs in a microVM where the agent cannot import Keras. Its
snippets work with NumPy and call the host tools, which build and run the network on the
host. On Linux the sandbox needs FUSE: install `fuse3`, or run Docker with
`--privileged`.

## Rerun

From the repository root, with the optional `neural` extra (Keras, JAX and SciPy):

```bash
uv sync --extra neural
cd examples/weight_space_programming
```

The baselines need no key:

```bash
for b in 10 25; do for s in 0 1 2; do uv run python run_random_search.py --budget $b --seed $s; done; done
for s in 0 1 2; do uv run python run_backprop.py --seed $s; done
```

The extras add these runs:

```bash
for s in 0 1 2; do uv run python run_random_search.py --budget 50 --seed $s; done
for s in 0 1 2; do uv run python run_random_search.py --budget 25 --seed $s --hidden 1; done
for h in 1 2 3 4; do for s in 0 1 2; do uv run python run_backprop.py --seed $s --hidden $h; done; done
for h in 8 1; do for s in 0 1 2; do uv run python run_random_search.py --budget 25 --seed $s --hidden $h --proposals 6; done; done
for b in 10 25 50; do for s in 0 1 2; do uv run python run_random_search.py --strategy es --budget $b --seed $s; done; done
for s in 0 1 2; do uv run python run_random_search.py --strategy es --budget 25 --seed $s --hidden 1; done
for h in 8 1; do for s in 0 1 2; do uv run python run_random_search.py --strategy es --budget 25 --seed $s --hidden $h --proposals 6; done; done
```

The baselines on hundreds of seeds take about 1 minute on 10 cores:

```bash
uv run python many_seeds.py
```

The LM runs need `OPENAI_API_KEY`, and the replication, the last loop below,
`OPENROUTER_API_KEY`. `run_rlm.py` reads the key variable of the model's
provider: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `OPENROUTER_API_KEY`. Each run adds up
the money spent so far, as the cost paragraph above describes, and refuses to start if
one more run could pass the cap of 32.40 dollars. The committed results count as spent,
$25.59 with the $1.90 outside both folders, so pass your own cap with `--cap-usd` to run
the whole set again (it costs about $19). A run never overwrites a result file or a
trajectory, so to repeat a set, move the earlier LM files into `results/excluded/`, where
their cost still counts and `report.py` does not read them:

```bash
mkdir -p results/excluded && mv results/rlm_*.json results/trajectories results/networks results/excluded/
for b in 0 10 25 50; do for s in 0 1 2; do uv run python run_rlm.py --budget $b --seed $s --model openai/gpt-5.5 --projected-cost 1.00; done; done
for s in 0 1 2; do uv run python run_rlm.py --budget 25 --seed $s --hidden 1 --model openai/gpt-5.5 --projected-cost 1.00; done
for h in 8 1; do for s in 0 1 2; do uv run python run_rlm.py --budget 25 --seed $s --hidden $h --proposals 6 --model openai/gpt-5.5 --projected-cost 1.50; done; done
for s in 3 4 5 6 7; do uv run python run_rlm.py --budget 25 --seed $s --hidden 1 --proposals 6 --new-data --model openrouter/openai/gpt-5.5 --projected-cost 1.70 2>&1 | tee -a results/replication_s$s.txt; done
uv run python report.py
```

`report.py` writes `results/summary.md`, `results/accuracy.png`, `results/cost.png`,
`results/proposals.png` and `results/polygons.png`.

The baselines repeat their numbers exactly. The LM runs do not, because the model
samples at its default temperature: the first full set scored 0.661 ± 0.100 at budget 25
([`d13e58c2`](https://github.com/exdsgift/synalinks/commit/d13e58c2)), where the
committed set scores 0.717 ± 0.043. The random searches with 10 and 25 evaluations were
run again after the scripts began to record the size of the network they keep, and their
accuracies did not change.

A recorded run with 6 proposals can be replayed instead, with no key and no cost. The
messages of the agent stand in for the language model, the sandbox, the evaluations and
the `fit` run again. The script checks each proposal against the record (agent turns, size
of the network, validation reward, test accuracy) and the evaluations spent in all:

```bash
uv run python replay.py rlm_h1_k6_b25_s0
```

It takes about 2 minutes and writes the network kept after each proposal to
`results/networks/`. Five of the 6 runs replay as recorded, and so do the five of the
replication (`rlm_h1_k6_new_b25_s3` to `_s7`). `rlm_h1_k6_b25_s2` does not:
two of its snippets hit the time limit of the sandbox, and how far they had gone was not
saved.

The tests of these scripts run with `uv run pytest` from this folder.

Where `uv sync` does not work, for example on an Intel Mac, where `pylance` has no wheel,
the same commands run in a Linux container. The environment lives in a Docker volume
(`UV_PROJECT_ENVIRONMENT`): without it, `uv sync` would replace the `.venv` of the host
with Linux binaries. In the container, call `python` and `pytest` instead of
`uv run python` and `uv run pytest`: `uv run` would sync that environment again.

```bash
docker run --rm -it --privileged --env OPENAI_API_KEY -v "$PWD":/work -w /work -v wsp-venv:/opt/venv -e UV_PROJECT_ENVIRONMENT=/opt/venv python:3.13 bash -c 'apt-get update && apt-get install -y fuse3 && pip install uv && uv sync --extra neural && export PATH=/opt/venv/bin:$PATH && cd examples/weight_space_programming && exec bash'
```

Measured in that container on an Intel Mac: the install takes about 6 minutes, the tests
of this folder about 12, a baseline run 30 seconds to 2 minutes, all the baselines
about 30 minutes, and the 18 evolution strategy runs about 20 more. Importing Synalinks takes 15 to 35 seconds of each command.
