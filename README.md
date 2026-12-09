# Weight Space Programming Hackathon submission

This fork is a submission to the
[Synalinks Weight Space Programming Hackathon](https://github.com/SynaLinks/synalinks/issues/390).

**In short.** Accuracies are on held-out test rows, as means over 3 seeds, with the LM on
`openai/gpt-5.5`. Each success criterion was committed before its runs.
- **The evaluations help.** On a task whose fields mean nothing, 25 evaluations take the
  agent from 0.504, chance level, to 0.717. Random search with the same 25 stays at 0.537,
  but a (1+1)-ES that climbs reaches 0.687: on this start the LM's lead over a simple
  black-box search is within the spread of 3 seeds.
- **Several proposals grow a network until it solves the task.** With 6 proposals in one
  `fit`, the default start goes from 0.725 to 0.894, and 2 of 3 seeds end at 0.983 and
  0.976, above backprop's 0.970. From a start too small for the task, the agent grew the
  network in 3 of 3 seeds, to 0.897, where backprop stays at 0.617 and the (1+1)-ES,
  which cannot change the architecture, at 0.591.
- **The network it writes can be read.** The agent draws a polygon around the inner
  ring: each ReLU unit is one side, and growing the network adds sides.
- **A network can replace a `Decision`.** On a medical dataset, a network written from
  the descriptions of the fields and 64 labelled rows reaches 0.905, against 0.945 for
  one run of the `Decision`. Each prediction then costs nothing and takes milliseconds
  instead of 7.5 s, and with so few rows the network beats backprop.
- **The limits.** Backprop is still ahead on average on the default start, 2 of the 6
  runs with 6 proposals stalled, at 0.724 and 0.739, and on the medical dataset the
  evaluations did not help: the descriptions of the fields did the work.
- **Synalinks itself gained four fixes** found along the way, all merged upstream.

**The approach.** A language model writes the weights of a neural network by hand.
- `NeuralNetwork` is a Synalinks module that holds a Keras network as a trainable
  variable. Its architecture is checked against a fixed list of layers and a parameter
  limit before Keras ever sees it. Its inputs are numeric fields: a text task such as
  GSM8K would first need an adapter from text to features, one of the open problems of
  issue #390.
- `WeightSpaceProgrammer` is an optimizer that hands that variable to a
  `RecursiveLanguageModelAgent`. In a sandbox, the agent proposes whole networks,
  scores some of them with a limited budget of evaluations, and submits one. It never
  sees the training data.

Two experiments test it:
- **the rings experiment** asks whether those evaluations help, on a two-ring
  classification task whose fields mean nothing, and whether several proposals in a row
  grow a network until it solves the task;
- **the `Decision` experiment** asks whether a network the agent writes can replace an
  LM-driven `Decision` in a program, on a real dataset whose fields mean something.

**Try it without a language model.** The sandbox needs Linux with FUSE, and on an Intel
Mac `uv sync` fails because `pylance`, a dependency of Synalinks, has no wheel for it.
The simplest path is a container, from the repository root. The install takes about 6
minutes:

```bash
docker run --rm -it --privileged -v "$PWD":/work -w /work -v wsp-venv:/opt/venv -e UV_PROJECT_ENVIRONMENT=/opt/venv python:3.13 bash -c 'apt-get update && apt-get install -y fuse3 && pip install uv && uv sync --extra neural && export PATH=/opt/venv/bin:$PATH && exec bash'
```

In the container, these check the code and the committed results, with no key:

```bash
pytest synalinks/src/modules/neural_networks/ synalinks/src/optimizers/weight_space_programmer_test.py  # about 7 min
cd examples/weight_space_programming && pytest && python report.py  # about 12 min
```

`report.py` rebuilds `results/summary.md` and the figures from the committed results, and
`git status` on the host then shows no change. On Linux or Apple silicon, `uv sync --extra neural`
and `uv run` also work on the host. The `Rerun` section of each example README gives
every other command, the language model runs included.

**The rings results**, as test accuracy over 3 seeds, with the LM on `openai/gpt-5.5`:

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
| LM, 1-hidden-unit start, budget 25 (extra) | 3 | 0.656 ± 0.054 | s0 0.718, s1 0.626, s2 0.624 |
| Random search, 1-hidden-unit start, budget 25 (extra) | 3 | 0.583 ± 0.053 | s0 0.522, s1 0.610, s2 0.616 |
| Backprop, 1-hidden-unit start (extra) | 3 | 0.617 ± 0.002 | s0 0.618, s1 0.617, s2 0.615 |
| (1+1)-ES, budget 10 (extra) | 3 | 0.632 ± 0.106 | s0 0.631, s1 0.738, s2 0.526 |
| (1+1)-ES, budget 25 (extra) | 3 | 0.687 ± 0.056 | s0 0.680, s1 0.747, s2 0.635 |
| (1+1)-ES, budget 50 (extra) | 3 | 0.745 ± 0.106 | s0 0.825, s1 0.784, s2 0.625 |
| (1+1)-ES, 1-hidden-unit start, budget 25 (extra) | 3 | 0.575 ± 0.054 | s0 0.516, s1 0.589, s2 0.621 |

The success criterion was fixed before the runs, and it is **met**:
- budget 25 is +0.213 above budget 0, where at least +0.10 was required;
- budget 25 is +0.180 above random search with 25 evaluations.

The 9 LM runs of the registered set cost $1.47. The extras were added afterwards: budget 50
and random search 50, and a growth set on a start too small to solve the task, which has
its own criterion and does **not** meet it. The 6 extra LM runs cost $1.38. Last came a
(1+1)-ES, a search that climbs, with no LM and no threshold: it comes within 0.03 to 0.06
of the LM on the default start, and is ahead at budget 10.

**Several proposals per run.** Every run above makes one proposal. In a last set the
optimizer makes 6 in one `fit`, each from the best network so far, with 25 evaluations
each, on both starts. Its two criteria were committed before its runs, and both are
**met**:

| Start | After proposal 1 | After proposal 6 | Random search, 6 × 25 | (1+1)-ES, 6 × 25 (extra) | Backprop |
| --- | --- | --- | --- | --- | --- |
| Default, 8 hidden units | 0.725 | 0.894 | 0.737 | 0.833 | 0.970 |
| 1 hidden unit | 0.758 | 0.897 | 0.583 | 0.591 | 0.617 |

- From the default start, proposal 6 is +0.170 above proposal 1 and +0.158 above random
  search, where +0.10 was required for each. Backprop stays 0.076 ahead.
- From the 1-hidden-unit start, the network grew in 3 of 3 seeds, to 12, 82 and 162
  parameters, and ends +0.280 above backprop on that start.

The agent solves the rings by writing a polygon: each ReLU unit is one side, and growing
the network adds sides. The 6 runs cost $8.47.

The setup, the agent's exact instructions, the manual review of its code, the limits and
the commands to rerun every condition are in
[`examples/weight_space_programming/README.md`](examples/weight_space_programming/README.md).

**A network in place of a `Decision`.** The dataset is Breast Cancer Wisconsin
(Diagnostic): 10 measurements of a breast mass per row. A `Decision` answers "malignant or
benign" with one LM call per row. The agent writes a 10 → 8 → 2 network from the
descriptions of the fields, the same text the `Decision` reads, with N labelled rows.
`evaluate` scores on half of them. The other half is the validation batch, which chooses
nothing with one proposal per run. Backprop trains on the first half and picks its
learning rate on the second. Test accuracy on 200 fixed rows, over 3 seeds, with the LM
runs on `openai/gpt-5.5`:

| Condition | Seeds | Mean ± std |
| --- | --- | --- |
| `Decision`, zero-shot, one LM call per prediction | 1 | 0.945 |
| LM, budget 0, N = 64 | 3 | 0.922 ± 0.003 |
| LM, budget 25, N = 16 | 3 | 0.807 ± 0.158 |
| LM, budget 25, N = 64 | 3 | 0.905 ± 0.018 |
| LM, budget 25, N = 256 | 3 | 0.933 ± 0.010 |
| Backprop, N = 16 | 3 | 0.722 ± 0.138 |
| Backprop, N = 64 | 3 | 0.887 ± 0.029 |
| Backprop, N = 256 | 3 | 0.913 ± 0.028 |
| Backprop, N = 369, all labelled rows | 3 | 0.915 ± 0.015 |

Its success criterion was also fixed before the runs, and it is **met**:
- budget 25 is above backprop on the same rows, by +0.085 at N = 16 and +0.018 at N = 64;
- budget 25 at N = 64 is 0.040 below the `Decision`, within the 0.05 allowed.

A prediction of the `Decision` costs $0.014 and takes 7.5 s. A prediction of the network
costs nothing and takes 1.7 to 3.2 ms. A budget 25 run, done once, costs $0.06 to $0.36.
The experiment cost $5.14. What the results do not show:
- **The evaluations did not help here.** Budget 0 (0.922) scores above budget 25 (0.905)
  at N = 64: the descriptions of the fields do the work.
- **The prior is partly recall.** The description never names the dataset, yet 4 of the 12
  runs name it or write down its class means. The runs of the criterion, at N = 16 and
  N = 64, show no such trace, but the experiment cannot tell reading the descriptions from
  remembering the dataset.
- **The gaps to backprop are small**, and they rest partly on its rule for ties between
  learning rates. With the best rate on the test set they would be +0.072 and +0.005.
- **The sandbox imports any package the environment has.** One run loaded the dataset from
  scikit-learn, which mlflow installs, and scored rules on every row. It is excluded, its
  cost still counts, and it was redone in an environment without scikit-learn. "No
  labelled data in the sandbox" holds only when no installed package bundles the data. An
  allowlist of imports in the sandbox is future work.
- **The agent reads the descriptions of the fields through the network's `description`**,
  the field issue #390 gives for "what the inputs and outputs mean". The schema of the
  inputs that the agent sees carries names and types only.

Everything else, from the network the agent wrote to the commands to rerun every
condition, is in
[`examples/supplanting_decision/README.md`](examples/supplanting_decision/README.md).

**Spend.** The two `results/` folders record $16.47 of LM calls. With the $1.90 of the
pilot, the development runs and the first full set of the rings, the total is $18.37,
against the cap of €30 ($32.40) set for this work. Both experiments check that cap
before each LM run.

**Departures from issue #390.** Eight points of the issue are done differently, on
purpose. The reasons are in the design's
[deviations table](docs/designs/weight_space_programming.md#deviations-from-issue-390):

| Issue #390 | This work | Why |
| --- | --- | --- |
| No restriction to a known-good layer set | Allowlists of layers, containers, dtype policies, initializers and activations | Keras safe mode refuses only bytecode lambdas, Keras has open advisories on other layers, and the agent's configs are rebuilt on the host |
| `evaluate` returns the worst samples | It returns the mean reward and the mean reward per class | With binary labels, per-sample rewards would reveal the labels |
| Best and worst training predictions are loaded into the sandbox | No labelled data in the sandbox | Otherwise the agent could fit the data and bypass the evaluation budget |
| A missing weight path means "initialize this layer" | The weight paths must match the network exactly | Every weight is explicit: the agent initializes new layers itself, for example by Net2Net growth |
| Keras as a hard dependency | The optional extra `synalinks[neural]` | Changing the keras-tuner integration was outside this work |
| `KERAS_BACKEND` set when Synalinks is imported | Set just before the first Keras import, only if Keras is not loaded yet | Users who never build a network keep their own Keras backend |
| `architecture` as a dict, `weights` as nested lists keyed by path, and a `description` field | `architecture` as the Keras config in a JSON string with sorted keys, `weights` as records of `path`, `shape` and flat `values`, and the description of the variable itself | The program loader fails on a variable with a dict field, and records keep every path and shape visible to the agent |
| Keras is importable in the sandbox | Not on Apple silicon: the agent's snippets use NumPy, and the host tools build and run the network | The Apple-silicon sandbox is a microVM whose guest has a fixed list of packages without Keras |

**How language models were used.**
- **The LM the optimizer calls:** `openai/gpt-5.5` for the final runs, through litellm,
  and the same model for the `Decision` it is compared with. One pilot run on
  `openrouter/anthropic/claude-haiku-5.5` measured the cost.
- **AI assistance during development:** the author worked with Claude Code. Claude Opus
  5.5 drafted the design, split it into tickets, reviewed every change and ran the
  experiment. Claude Sonnet 5.5 and Claude Opus 5.5 sessions implemented the tickets.
  The author made the decisions. Commits carry a `Co-Authored-By` trailer.

**Prior work.** Synalinks itself is the prior open-source building block. This work adds:
- [exdsgift/synalinks#1](https://github.com/exdsgift/synalinks/pull/1): the design,
  `docs/designs/weight_space_programming.md`;
- [exdsgift/synalinks#2](https://github.com/exdsgift/synalinks/pull/2): operational
  metrics that count the compiled optimizer's language models. Upstream `main` now
  counts them too, and the merge of upstream kept its version;
- the branch `feat/neural-network`:
  - `synalinks/src/modules/neural_networks/`: `NeuralNetwork`, the Keras adapter and
    their tests;
  - `synalinks/src/optimizers/weight_space_programmer.py` and its test;
  - the API exports, the documentation pages under `docs/Synalinks API/`, `mkdocs.yml`,
    and the optional `neural` extra in `pyproject.toml` and `uv.lock`;
  - `examples/weight_space_programming/`: the rings experiment, its results and its
    README;
  - `examples/supplanting_decision/`: the `Decision` experiment, its data, its results
    and its README.
- four fixes to upstream code found while building this work, each opened from upstream
  `main` with a failing test and merged upstream, so the branch no longer carries them:
  - [SynaLinks/synalinks#496](https://github.com/SynaLinks/synalinks/pull/496): a custom
    `build` receives a single data model, not a one-element list;
  - [SynaLinks/synalinks#499](https://github.com/SynaLinks/synalinks/pull/499):
    `Module.get_build_config` keeps the input schema, so a saved `NeuralNetwork` loads
    with the schema it was built with;
  - [SynaLinks/synalinks#500](https://github.com/SynaLinks/synalinks/pull/500): OMEGA
    masks only the top level of a variable, so nested records such as a network's weights
    survive;
  - [SynaLinks/synalinks#501](https://github.com/SynaLinks/synalinks/pull/501): a
    `MirageSandbox` no longer moves the host process's working directory to `/`.

---

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/synalinks-dark.svg">
  <img height="200" alt="Synalinks" src="img/synalinks-light.svg">
</picture>
</div>

<div align="center">

<b>From idea to production in just few lines</b>

<em>The first neuro-symbolic Language Model (LM) framework leveraging the simplicity of Keras and the rigor of Deep Learning best practices.</em>

<b>Build [RAGs](https://synalinks.github.io/synalinks/guides/Knowledge%20Base/), [tool-using agents](https://synalinks.github.io/synalinks/guides/Agents/), multi-agents systems, [recursive agents](https://synalinks.github.io/synalinks/guides/Recursive%20Language%20Model%20Agent/) and more in just few lines</b>

[Deutsch](translations/README_de.md) | 
[English](README.md) | 
[Español](translations/README_es.md) | 
[Français](translations/README_fr.md) | 
[Italiano](translations/README_it.md) | 
[日本語](translations/README_ja.md) | 
[한국어](translations/README_ko.md) | 
[Português](translations/README_pt.md) | 
[Русский](translations/README_ru.md) | 
[中文](translations/README_zh.md)

<p align="center">
  <a href="https://synalinks.github.io/synalinks" target="_blank"><strong>Documentation</strong></a> ·
  <a href="https://synalinks.github.io/synalinks/FAQ/" target="_blank"><strong>FAQ</strong></a> ·
  <a href="https://discord.gg/82nt97uXcM" target="_blank"><strong>Discord</strong></a> ·
  <a href="https://github.com/SynaLinks/synalinks/tree/main/examples" target="_blank"><strong>Code Examples</strong></a> .
  <a href="https://github.com/SynaLinks/synalinks/tree/main/guides" target="_blank"><strong>Guides</strong></a>
</p>

</div>

<div align="center">

If you find Synalinks useful, please star the repo! Help us reach more AI/ML engineers and grow the community.

![Beta](https://img.shields.io/badge/Release-Beta-blue.svg)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
![Coverage Badge](https://raw.githubusercontent.com/SynaLinks/synalinks/refs/heads/main/coverage-badge.svg)
[![Downloads](https://static.pepy.tech/badge/synalinks)](https://pepy.tech/project/synalinks)
[![Discord](https://img.shields.io/discord/1118241178723291219)](https://discord.gg/82nt97uXcM)
[![Python package](https://github.com/SynaLinks/Synalinks/actions/workflows/tests.yml/badge.svg)](https://github.com/SynaLinks/SynaLinks/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/license/apache-2-0)

</div>

<div align="center">

Want to use Synalinks with your own coding agent (Claude Code, Cursor, Copilot, etc.)? Add the Synalinks-specific skills from [`synalinks-skills`](https://github.com/SynaLinks/synalinks-skills) on GitHub to your agent; they teach it the framework conventions and give it the context it needs to build Synalinks programs right away.

</div>

## What Is Synalinks?

Synalinks is an open-source neuro-symbolic framework that makes it simple to create, train, evaluate, and deploy advanced LM-based applications, including RAGs, autonomous agents, and self-evolving reasoning systems.

Think Keras for Language Models applications, a clean, declarative API where:

- You **compose** [`Module`s](https://synalinks.github.io/synalinks/guides/Modules/) like you would with deep learning `Layer`s.
- You **[train & optimize](https://synalinks.github.io/synalinks/guides/Training/)** with in-context reinforcement learning.
- You **deploy** as [REST APIs](https://synalinks.github.io/synalinks/guides/FastAPI%20Deployment/) or [MCP servers](https://synalinks.github.io/synalinks/guides/FastMCP%20Deployment/).

### Key Principles

- **Progressive complexity**: [Start simple and grow advanced naturally](https://synalinks.github.io/synalinks/guides/Getting%20Started/).
- **Neuro-symbolic learning**: Combine [logic, structure](https://synalinks.github.io/synalinks/guides/Data%20Models/), and [language models](https://synalinks.github.io/synalinks/guides/Getting%20Started/).
- **In-context optimization**: [Improve model reasoning without retraining weights](https://synalinks.github.io/synalinks/guides/Trainable%20Variables/).

## Who Is It For?

<div align="center">

| Role                      | Why Synalinks Helps                                         |
| ------------------------- | ----------------------------------------------------------- |
| **AI Developers**      | Build complex production grade LM apps without boilerplate. |
| **AI Researchers**     | Prototype neuro-symbolic and RL-in-context systems fast.    |
| **Data Scientists**    | Integrate LM workflows with APIs & databases.               |
| **Students/Hobbyists** | Learn AI composition in a clean, intuitive framework.       |

</div>

## Why Synalinks?

Many frameworks exist today; here is what Synalinks does differently:

- **Embedded, container-free sandbox** : agents run untrusted code and tools in a [safe, isolated runtime](https://synalinks.github.io/synalinks/guides/Agents/) that needs **no Docker or external sandbox service**. The whole stack is pure-Python and embeddable, so it is great for scripting, research, serverless/cloud deployment (S3, Lambda, notebooks, etc.) or even for creating CLI harnesses!
- **Embedded database support** : build [graph-based RAG and agentic memories](https://synalinks.github.io/synalinks/guides/Knowledge%20Base/) with **constrained Knowledge Graph extraction** and **automatic semantic deduplication**, on top of an embedded graph database, with no separate graph server to run. Additionally, a fast embedded **SQL knowledge base** is available to store relational data and build vector/SQL RAGs.
- **In-Context RL to optimize your prompts (and anything else)** : [train and optimize](https://synalinks.github.io/synalinks/guides/Training/) prompts, few-shot examples, and [any trainable variable](https://synalinks.github.io/synalinks/guides/Trainable%20Variables/) per module **without touching model weights**, using the familiar `.compile()` / `.fit()` / `.evaluate()` / `.predict()` API.
- **Effortless model switching** : set a default once with `synalinks.set_default_language_model(...)` or pass a string identifier, and swap between Ollama, vLLM, SGLang, OpenAI, Azure, Anthropic, Mistral, Groq, Gemini, xAI, Cohere, DeepSeek, Together AI, Nebius, OpenRouter, AWS Bedrock, Doubleword and Mirai via [LiteLLM](https://docs.litellm.ai/docs/), including [multi-objective model selection](https://synalinks.github.io/synalinks/guides/Multi-Objective%20LM%20Selection/) to pick the best model for cost/quality.
- **Scaffold in one command, bring your own coding agent** : bootstrap a production-ready project with `synalinks init` (batteries-included templates for scripts, agents, and training), then drop in the official [Synalinks skills](https://github.com/SynaLinks/synalinks-skills) so Claude Code, Cursor, Copilot and friends write idiomatic Synalinks code from the start.

Plus everything you'd expect from a production-grade framework:

- **NEW**: [Decision models](https://synalinks.github.io/synalinks/guides/Decision%20Models/) for the steps that only decide (routing, classification, guards, grading): they answer typed questions with calibrated probabilities, always pick one of your options, and are much faster and cheaper than a language model.
- **NEW**: The [Recursive Language Model agent](https://synalinks.github.io/synalinks/guides/Recursive%20Language%20Model%20Agent/) is now multimodal: the plots and images its code displays (`plt.show()`, `display(image)`) are shown to the model with the output.
- All agents support [Agent Skills](https://agentskills.io/home), `AGENTS.md` and sub-agents.
- **[Constrained structured outputs](https://synalinks.github.io/synalinks/guides/Data%20Models/)** (JSON) for correctness
- **Chat Completions-compatible message API**: messages mirror the OpenAI Chat Completions format key-for-key + litellm-extended with `reasoning_content` and `thinking_blocks` so provider reasoning survives multi-turn round-trips. Also handles **[multimodal inputs](https://synalinks.github.io/synalinks/guides/Multimodal%20Inputs/)** (images & audio as standard content parts)
- **Versionable**, JSON-serializable [pipelines](https://synalinks.github.io/synalinks/guides/Programs/)
- **Automatic [async & parallel execution](https://synalinks.github.io/synalinks/guides/Programs/)** by default
- **[Metrics](https://synalinks.github.io/synalinks/guides/Metrics/), [rewards](https://synalinks.github.io/synalinks/guides/Rewards/) & [datasets](https://synalinks.github.io/synalinks/guides/Datasets/)** built-in
- **API-ready**: Deploy with [FastAPI](https://synalinks.github.io/synalinks/guides/FastAPI%20Deployment/) or [FastMCP](https://synalinks.github.io/synalinks/guides/FastMCP%20Deployment/)
- **[KerasTuner compatibility](https://synalinks.github.io/synalinks/guides/Hyperparameter%20Search/)** for hyperparameter search
- **Built-in [callbacks](https://synalinks.github.io/synalinks/guides/Callbacks/) and hooks** for [observability](https://synalinks.github.io/synalinks/guides/Observability/) (including an MLflow `Monitor` callback)

# Requirements

Python 3.12 or newer, plus the code sandbox's system dependency for your OS.

**Linux**: install `fuse3`, which brings the libfuse of your distribution:

```shell
sudo apt install fuse3      # Debian / Ubuntu
sudo dnf install fuse3      # Fedora / RHEL
sudo pacman -S fuse3        # Arch
sudo zypper install fuse3   # openSUSE
# Ubuntu 23.10+ only: allow the unprivileged user namespaces the sandbox needs
sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
```

**macOS** (Apple silicon):

```shell
xcode-select --install
brew tap slp/krun
brew trust --formula slp/krun/libkrun slp/krun/libkrunfw slp/krun/virglrenderer-krun  # recent Homebrew only
brew install slp/krun/libkrun
```

**Windows:** install [WSL2](https://learn.microsoft.com/windows/wsl/install)
(`wsl --install`), then run the Linux commands inside it.

The sandbox always uses the strongest isolation your machine supports and
refuses to run code it cannot confine (on Macs without libkrun, such as Intel
Macs, it falls back to a weaker macOS sandbox).

## Quickstart in 3s with `uv` (recommended)

If you don't know `uv`, install it [here](https://docs.astral.sh/uv/getting-started/installation/).

Follow the instructions to start a new synalinks project in 3s:

```shell
uvx synalinks init
```

---

You can also install the library in a new project with:

```shell
uv add synalinks
```

To transform your coding agent into an AI engineer, install the Synalinks skill:

```shell
# Claude Code (in a session)
/plugin install synalinks --marketplace SynaLinks/synalinks-skills
# Codex
codex plugin marketplace add SynaLinks/synalinks-skills
codex plugin add synalinks@synalinks-skills
# OpenCode
opencode plugin github:SynaLinks/synalinks-skills
# Any other agent (Cursor, Gemini CLI, Copilot, ...), at the root of your project
npx skills add SynaLinks/synalinks-skills --skill synalinks
```

## Example

Synalinks agents can now read your project's [`AGENTS.md`](https://agents.md)
conventions and use [Agent Skills](https://agentskills.io/home). The example
below wires the official [Synalinks skills](https://github.com/SynaLinks/synalinks-skills)
into a [`DeepAgent`](https://synalinks.github.io/synalinks/guides/Agents/), a
sandboxed coding agent, and asks it to design the input/output data models for a
task, writing them into a `workspace/` folder.

First set up the workspace. Install the official Synalinks skill with the
[`skills`](https://skills.sh) CLI and add an `AGENTS.md`. The skill lands under
the workdir, so the sandboxed agent can read its body on demand:

```shell
mkdir -p workspace && cd workspace
# Installs the `synalinks` skill into ./.agents/skills/ and writes skills-lock.json.
npx skills add SynaLinks/synalinks-skills --skill synalinks
```

This gives the layout below: `.agents/skills` is the skills *root* (one
sub-folder per skill, each holding a `SKILL.md`):

```text
workspace/
├── AGENTS.md                     # injected as the agent's conventions
├── skills-lock.json              # pins the skill to a source repo + content hash
└── .agents/
    └── skills/                   # the skills root
        └── synalinks/
            └── SKILL.md          # name + description surfaced; body read on demand
```

`main.py`:

```python
import synalinks
import asyncio

# Set the default once; modules pick it up automatically.
synalinks.set_default_language_model("gemini/gemini-3.1-flash-lite-preview")


# The agent's structured final answer.
class Deliverable(synalinks.DataModel):
    summary: str = synalinks.Field(
        description="What was created and where",
    )
    files: list[str] = synalinks.Field(
        description="Paths of the files written into the workspace",
    )


async def main():
    # A DeepAgent converses in ChatMessages (it is a coding agent).
    inputs = synalinks.Input(data_model=synalinks.ChatMessages)

    agent = synalinks.DeepAgent(
        data_model=Deliverable,
        # The sandbox is seeded from this directory (host-safe: the agent's
        # writes land in the sandbox copy, never on your disk). Its `AGENTS.md` is
        # injected so the agent follows your conventions.
        workdir="workspace",
        # The skills root (installed by `skills add`). Listed to the agent as
        # `<available_skills>`; it reads each `SKILL.md` on demand from the
        # sandbox, which is why the skills live under `workdir`.
        skills=["workspace/.agents/skills"],
    )
    outputs = await agent(inputs)

    program = synalinks.Program(
        inputs=inputs,
        outputs=outputs,
        name="datamodel_designer",
        description="Designs Synalinks data models for a given task",
    )

    task = (
        "Define the input and output Synalinks DataModels for a support-ticket "
        "triage task: the input is a raw customer message; the output is the "
        "predicted category, a priority, and a short suggested reply. Write them "
        "to `models.py` using idiomatic Synalinks; consult the skills first."
    )
    result = await program(
        synalinks.ChatMessages(
            messages=[synalinks.ChatMessage(role="user", content=task)],
        )
    )
    print(result.prettify_json())


if __name__ == "__main__":
    asyncio.run(main())
```

## Data Model Operators

Synalinks provides Python operators for combining and manipulating data models, enabling sophisticated control flow. See the [Control Flow guide](https://synalinks.github.io/synalinks/guides/Control%20Flow/) for the routing, fan-out, and merge patterns these operators enable:

<div align="center">

| Operator | Name | Description | Use Case |
| :---: | --- | --- | --- |
| `+` | Concatenation | Combines fields from both data models. Raises exception if either is `None`. | Merging outputs from parallel branches |
| `&` | Logical And | Safe concatenation that returns `None` if either input is `None`. | Combining with potentially null branch outputs |
| `\|` | Logical Or | Returns the non-`None` data model. If both are non-`None`, merges them. | Gathering outputs from conditional branches |
| `^` | Logical Xor | Returns data if exactly one input is non-`None`, otherwise `None`. | Exclusive branch selection |
| `~` | Logical Not | Always returns `None` (cancels a path); symbolically keeps the input schema. | Inverting branch conditions |
| `in` | Contains | Checks if a string key exists in the schema properties, or if another data model's schema is contained. Returns `True` or `False`. | Conditional field checking, schema validation |

</div>

```python
# Parallel branches with concatenation
x1 = await generator1(inputs)
x2 = await generator2(inputs)
# combined = x1 *and* x2
combined = x1 & x2  # Merge both outputs (add _{i} suffix if key collision)
# [...]
# Conditional branches with logical or
(easy, hard) = await synalinks.Branch(
    question="Is this query complex?",
    labels=["easy", "hard"],
    branches=[simple_generator, complex_generator],
)(inputs)
# result = easy *or* hard
result = easy | hard  # Get whichever branch was selected
```

## Getting a summary of your program

To print a tabular summary of your program:

```python
program.summary()
```

Or a plot (Useful to document your system):

```python
synalinks.utils.plot_program(
    program,
    show_module_names=True,
    show_trainable=True,
    show_schemas=True,
)
```

<div align="center">
<img src="docs/assets/examples/datamodel_designer.png" alt="Data Model Designer Program" width="600">

<em>The data model designer program visualized with plot_program: Input → DeepAgent. Trainable modules are marked in green.</em>
</div>

## Running your program

To run your program use the following:

```python
result = await program(
    Query(
        query=(
            "A bookstore receives a shipment of 135 new books."
            "They place the books evenly onto 9 shelves."
            "Later, they decide to move 3 books from each shelf to a display table"
            " at the front of the store. "
            "How many books are left on the shelves after the books are moved?"
        )
    ),
)
```

## Training your program/agent

```python
# Setting the default language/embedding models allows you
# to use the string identifier (Keras-like) to configure your pipeline/training.
# You can still instantiate the classes if you want fine-grained control.
synalinks.set_default_language_model("gemini/gemini-3.1-flash-lite-preview")
synalinks.set_default_embedding_model("gemini/text-embedding-004")


async def main():

    # ... your program definition

    (x_train, y_train), (x_test, y_test) = synalinks.datasets.gsm8k.load_data()

    program.compile(
        reward=synalinks.rewards.ExactMatch(in_mask=["answer"]),
        optimizer="omega",
    )

    batch_size = 1
    epochs = 10

    history = await program.fit(
        x_train,
        y_train,
        validation_split=0.2,
        batch_size=batch_size,
        epochs=epochs,
    )


if __name__ == "__main__":
    asyncio.run(main())
```

## Saving & Loading

To save the entire architecture and variables (the program's state) into a JSON file, do:

```python
program.save("my_program.json")
```

In order to load it, do:

```python
loaded_program = synalinks.Program.load("my_program.json")
```

To save only the state your program (the variables) into JSON:

```python
program.save_variables("my_program.variables.json")
```

To load its variables (needs a program with the same architecture), do:

```python
program.load_variables("my_program.variables.json")
```

## Logging

To enable logging, use the following at the beginning of your script:

```python
synalinks.enable_logging()
```

## Observability

Synalinks provides built-in observability through MLflow for tracing and monitoring your programs.

> **Important**: Call `enable_observability()` **before** creating any modules.

```python
import synalinks

# Enable observability first
synalinks.enable_observability(
    tracking_uri="http://localhost:5000",  # Optional: MLflow server URI
    experiment_name="my_experiment",  # Optional: defaults to "synalinks_traces"
)

# Then create your modules - they will be automatically traced
inputs = synalinks.Input(data_model=Query)
outputs = await synalinks.Generator(...)(inputs)
```

For training metrics and artifacts, use the `Monitor` callback:

```python
monitor = synalinks.callbacks.Monitor(
    tracking_uri="http://localhost:5000",
    experiment_name="training_runs",
)

await program.fit(x=train_x, y=train_y, callbacks=[monitor])
```

See the [Observability guide](https://synalinks.github.io/synalinks/guides/Observability/) for advanced configuration.

### Learn more

You can learn more by reading our [documentation](https://synalinks.github.io/synalinks/). If you have questions, the [FAQ](https://synalinks.github.io/synalinks/FAQ/) might help you.

### Contributions

Contributions are welcome, either for the implementation of additional modules, metrics, or optimizers.
For more information, or help for implementing your ideas (or ones from a paper), please join our discord.

Beware that every additional metric/module/optimizer should be approved by the core team, we want to keep the library minimal and clean as possible to avoid an uncontrolled growth leading to bad software practices like in most current leading LM frameworks.

If you have specific feedbacks or features request we invite you to open an [issue](https://github.com/SynaLinks/synalinks/issues).

### Contributors

Your contributions, feedback, and support are what make this project thrive.

From small bug fixes to major features, thank you for believing in open collaboration and the future of neuro-symbolic AI.

<a href="https://github.com/SynaLinks/synalinks/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=SynaLinks/synalinks"/>
</a>

### Community

Join our community to learn more about neuro-symbolic systems and the future of AI. We welcome the participation of people from very different backgrounds or education levels.

### Citing our work

This work have been done under the supervision of François Chollet, the author of Keras. If this work is useful for your research please use the following bibtex entry:

```bibtex
@misc{sallami2025synalinks,
  title={Synalinks},
  author={Sallami, Yoan and Chollet, Fran\c{c}ois},
  year={2025},
  howpublished={\url{https://github.com/SynaLinks/Synalinks}},
}
```

### Credit

Synalinks would not be possible without the great work of the following open-source projects:

- [Keras](https://keras.io/) for the graph-based computation backbone, API and overall code, design and philosophy.
- [DSPy](https://dspy.ai/) for the modules/optimizers inspiration.
- [Pydantic](https://docs.pydantic.dev/latest/) for the backend data layer.
- [LiteLLM](https://docs.litellm.ai/docs/) for the LMs integrations.
- [DuckDB](https://duckdb.org/), [Ladybug](https://ladybugdb.com/), [LanceDB](https://www.lancedb.com/), [Relate](https://github.com/relatedb/relate) for their amazing embedded databases.
- [MirageAI](https://www.strukto.ai/mirage) for their amazing sandbox!
