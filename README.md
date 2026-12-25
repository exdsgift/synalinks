# Weight Space Programming Hackathon submission

This fork is a submission to the
[Synalinks Weight Space Programming Hackathon](https://github.com/SynaLinks/synalinks/issues/390).
A language model (LM) writes the weights and the architecture of a small neural network
by hand, with no gradient, inside a normal Synalinks `fit()`.

![Test accuracy after each of 6 proposals: from 8 hidden units the LM climbs from 0.73 to 0.89 and backprop is at 0.97; from 1 hidden unit the LM grows the network and reaches 0.90, a search that adds random units reaches 0.85, while random search, the evolution strategy and backprop stay near 0.6](examples/weight_space_programming/results/proposals.png)

*Two noisy rings to tell apart, 25 evaluations per proposal. The LM and backprop are means
over 3 seeds, the searches over 300, and the thin lines are the LM runs. On the right, the
start is too small for the task: only the LM and the dark grey search can add units.*

**In short.** Accuracies are on held-out test rows, with `openai/gpt-5.5`: means over 3
seeds for the LM, and over 300 for the baselines that cost nothing.
- **The evaluations help.** On the rings, whose fields mean nothing, 25 evaluations take
  the agent from chance level, 0.504, to 0.717, and 6 rounds of them to 0.894. Random
  search with the same evaluations reaches 0.576 and 0.724: three of its seeds, drawn at
  random, average as much as the LM less than 1% of the time.
- **It grows a network that is too small.** From 1 hidden unit it added units in 3 of 3
  seeds and reached 0.897, where the searches that keep the architecture stay near 0.6. A
  [replication on new data](examples/weight_space_programming/README.md#replication-of-the-growth-on-new-data),
  with its criterion committed first, passed 0.95 in 5 runs of 5. The best search that can
  add units does so in 6% of its seeds.
- **The network can be read.** The nine runs of 6 proposals that pass 0.95, five of them in
  the replication, all draw a polygon around the inner ring,
  with one side per ReLU unit, so growing the network adds sides (figure below).
- **A network can replace a `Decision`.** On a medical dataset, a network written from the
  descriptions of the fields and 64 labelled rows scores 0.905, and one written without
  scoring any candidate 0.922, against 0.945 for one run of the `Decision`. A prediction then
  costs nothing and takes milliseconds, not $0.014 and 7.5 s.
- **Synalinks gained four fixes** found along the way, all merged upstream.

![The border that three networks of one run draw between the rings: a square with 4 hidden units, an octagon with 8, a 32-sided polygon close to a circle with 32](examples/weight_space_programming/results/polygons.png)

*One run that starts from 1 hidden unit. The LM wrote every weight of these networks.*

**What it does not show.**
- **It does not replace backprop where there are gradients.** On the rings, backprop
  reaches 0.970 from 8 hidden units, and 0.935 from 3, chosen by hand. The best that any
  classifier can expect there is 0.977.
- **It is not clearly better than a simple search that climbs.** From 8 hidden units a
  (1+1)-ES is ahead with 10 evaluations (0.596 against 0.523). With 25 it averages 0.659:
  three of its seeds, drawn at random, average as much as the LM (0.717) 11% of the time.
- **Growing alone does not need an LM.** A search that adds random units goes from 1 hidden
  unit to 0.852, and three of its seeds do as well as the first three LM runs 19% of the
  time. What the LM probably adds is a guess about the shape: in all five runs of the
  replication, its reasoning names circles, among other shapes, in the first proposal. Rings
  are a textbook shape, so this says little about a border that is not one.
- **With labels, it has no clear lead over logistic regression.** On the same rows of the
  medical dataset, the agent scores 0.807 with 16 labels, 0.905 with 64 and 0.933 with 256,
  and logistic regression 0.778, 0.920 and 0.935. Over 300 draws of 16 rows, logistic
  regression averages 0.858.
- **The medical result may be partly recall.** The dataset is public, and 4 of the 12 LM
  runs on it name it or write down its class means.

The case for this method is narrow: a network that has to be readable, or fields whose
meaning is known and no labels to train on.

## The approach

- [`NeuralNetwork`](synalinks/src/modules/neural_networks/neural_network.py) is a module
  that holds a Keras network as a trainable variable. Its architecture is checked against
  a fixed list of layers and a parameter limit before Keras ever sees it. Its inputs are
  numeric fields: a text task such as GSM8K would first need an adapter from text to
  features, one of the open problems of issue #390.
- [`WeightSpaceProgrammer`](synalinks/src/optimizers/weight_space_programmer.py) is an
  optimizer that hands that variable to a `RecursiveLanguageModelAgent`. In a sandbox,
  the agent proposes whole networks, scores some of them with a limited budget of
  evaluations, and submits one. It never sees the training data.

The [design](docs/designs/weight_space_programming.md) gives the reasons, and
[eight departures from issue #390](docs/designs/weight_space_programming.md#deviations-from-issue-390).
The two that matter most:
- **Layers come from an allowlist**, where the issue wants no restriction. The agent's
  configs are rebuilt on the host, Keras safe mode refuses only bytecode lambdas, and
  other layers have open advisories.
- **Keras is an optional extra**, `synalinks[neural]`, where the issue wants a hard
  dependency. Users who never build a network keep their install and their backend.

## Results

**[The rings experiment](examples/weight_space_programming/README.md)** asks whether the
evaluations help, and whether several proposals in a row can grow a network. Test
accuracy from the two starts, over 3 seeds for the LM and backprop and 300 for the searches:

| Condition | 8 hidden units | 1 hidden unit |
| --- | --- | --- |
| LM, no evaluation | 0.504 ± 0.006 | not run |
| LM, 25 evaluations | 0.717 ± 0.043 | 0.656 ± 0.054 |
| **LM, 6 proposals of 25** | **0.894 ± 0.148** | **0.897 ± 0.137** |
| Random search, 25 evaluations | 0.576 ± 0.052 | 0.535 ± 0.045 |
| Random search, 6 proposals of 25 | 0.724 ± 0.094 | 0.574 ± 0.059 |
| (1+1)-ES, 25 evaluations | 0.659 ± 0.078 | 0.593 ± 0.049 |
| (1+1)-ES, 6 proposals of 25 | 0.790 ± 0.107 | 0.624 ± 0.025 |
| Adding random units, 25 evaluations | not run | 0.646 ± 0.081 |
| Adding random units, 6 proposals of 25 | 0.854 ± 0.083 | 0.852 ± 0.085 |
| Backprop, same architecture | 0.970 ± 0.002 | 0.617 ± 0.002 |

Each of these four criteria was committed before the LM runs it judges, and compares with
3 seeds of random search, committed with them. Three are **met**: the evaluations beat no evaluation (+0.213) and random search (+0.180), 6 proposals beat one
(+0.170), and 6 proposals grow the small start past backprop on that start (+0.280). One
is **not met**: growing it within a single proposal. Two of the 6 runs with 6 proposals
stalled, at 0.724 and 0.739.

The replication, 5 more runs from 1 hidden unit with 6 proposals, each on its own draw of
the rings, has a criterion of its own, and is **met**: 5 runs reach 0.95, where 2 were
needed. They average 0.972 ± 0.006, against 0.865 ± 0.074 for adding random units over
1,000 draws.

**[The `Decision` experiment](examples/supplanting_decision/README.md)** asks whether a
network can do the job of an LM call. The dataset is Breast Cancer Wisconsin (Diagnostic),
10 measurements per row. Test accuracy on 200 rows, with N labelled rows:

| Condition | N = 16 | N = 64 | N = 256 |
| --- | --- | --- | --- |
| `Decision`, one LM call per row, no labels (1 run) | 0.945 | 0.945 | 0.945 |
| LM, no evaluation | not run | 0.922 ± 0.003 | not run |
| LM, 25 evaluations | 0.807 ± 0.158 | 0.905 ± 0.018 | 0.933 ± 0.010 |
| Backprop, raw inputs | 0.722 ± 0.138 | 0.887 ± 0.029 | 0.913 ± 0.028 |
| Backprop, scaled inputs (extra) | 0.730 ± 0.130 | 0.915 ± 0.015 | 0.940 ± 0.013 |
| Logistic regression, same rows (extra) | 0.778 ± 0.142 | 0.920 ± 0.035 | 0.935 ± 0.013 |
| Logistic regression, 300 draws (extra) | 0.858 ± 0.081 | 0.920 ± 0.022 | 0.938 ± 0.011 |

- **Its criterion is met as registered**, against backprop on the raw inputs: +0.085 at
  N = 16, +0.018 at N = 64, and at most 0.05 below the `Decision`. Scaled inputs, a
  stronger baseline added after the runs, would fail it at N = 64 by 0.010, and logistic
  regression by 0.015.
- **The three draws at N = 16 are hard on average.** Over 300 draws every baseline gains
  0.08 to 0.11, so the lead there does not show a domain prior.
- **The runs without evaluations saw no row**, only the score of the random starting network
  on 32 of them.
- **The descriptions of the fields do the work**, not the evaluations, and part of it is
  recall: 4 of the 12 runs name this public dataset or write down its class means.
- **One run is excluded.** The agent loaded the dataset from scikit-learn, which the
  sandbox could import. It was redone without that package, and its cost still counts.

## Try it without a language model

The sandbox needs Linux with FUSE, and on an Intel Mac `uv sync` fails because `pylance`,
a dependency of Synalinks, has no wheel for it. The simplest path is a container, from the
repository root. The install takes about 6 minutes:

```bash
docker run --rm -it --privileged -v "$PWD":/work -w /work -v wsp-venv:/opt/venv -e UV_PROJECT_ENVIRONMENT=/opt/venv python:3.13 bash -c 'apt-get update && apt-get install -y fuse3 && pip install uv && uv sync --extra neural && export PATH=/opt/venv/bin:$PATH && exec bash'
```

In the container, these check the code and the committed results, with no key:

```bash
pytest synalinks/src/modules/neural_networks/ synalinks/src/optimizers/weight_space_programmer_test.py  # about 7 min
cd examples/weight_space_programming && pytest && python report.py  # about 12 min
python replay.py rlm_h1_k6_b25_s0  # about 2 min
```

`report.py` rebuilds `results/summary.md` and the figures from the committed results, and
`git status` on the host then shows no change. `many_seeds.py` there, and `many_draws.py`
in `examples/supplanting_decision`, run the free baselines on hundreds of seeds again. `replay.py` runs the LM run of the figure
above again, with the recorded messages of the agent in place of the language model, and
checks every proposal against the record. On Linux or Apple silicon, `uv sync --extra neural`
and `uv run` also work on the host. The `Rerun` section of each example README gives
every other command, the language model runs included.

## Related work

The idea comes from [the post that introduced weight space
programming](https://rikiyat.github.io/blog/weight-space-programming/). The papers read for
this work, most of them preprints of the last weeks, point the same way as the results
above:
- **Feedback helps, moderately.** Up to ten evaluations raise the mean test score on 64 and
  60 of 74 biomedical tasks, for two models ([BioWSP](https://arxiv.org/abs/2612.10537)).
- **Simple baselines are strong.** With 1,401 evaluations of a 25-parameter network, 7, 2
  and 9 of 11 numerical methods end ahead of the LM on the three targets, though the LM
  leads most of them early ([2612.22787](https://arxiv.org/abs/2612.22787)). On X-rays, the
  networks of the LM's best setup beat 100 matched random searches, but a fixed bank of
  filters, with a rule chosen on labelled images, scores 0.893 AUROC against their 0.847
  and 0.859 ([2612.08165](https://arxiv.org/abs/2612.08165)).
- **The LM itself stays ahead of the network it writes**: +0.043 AUC, on 9 of 9 tables of
  data recorded after its training cutoff. The same paper finds +0.046 from the meaning of the fields
  ([2612.26234](https://arxiv.org/abs/2612.26234)).
- **Public datasets are remembered.** GPT-3.5 completes the header of the medical dataset
  used here without an error ([AutoElicit](https://arxiv.org/abs/2411.17284)).
- **Growing from a small network is an old idea** in evolutionary search
  ([NEAT](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf)) and in training
  ([Net2Net](https://arxiv.org/abs/1511.05641)).

In the works read, we did not find growth from a start that is too small tested against a
search without an LM, nor the method inside a general machine learning framework, as a
trainable variable of a normal `fit()`.

## How language models were used

- **In the experiments:** `openai/gpt-5.5` for every reported run, through litellm, and
  the same model for the `Decision`. The five runs of the replication reach it through
  OpenRouter, the others at OpenAI. The rules speak of open-weights models: the organizer
  confirmed on Discord, on 7 December 2026, that closed models may be used too. One pilot
  run on `openrouter/anthropic/claude-haiku-5.5` measured the cost.
- **Spend:** $25.59 of LM calls, under the cap of €30 ($32.40) set for this work, which
  both experiments check before each LM run. The two `results/` folders record $23.69,
  and the pilot, the development runs and the first full set of the rings cost $1.90.
- **During development:** the author worked with Claude Code. Claude Opus 5.5 drafted the
  design, split it into tickets, reviewed every change and ran the experiments, and Claude
  Sonnet 5.5 and Claude Opus 5.5 sessions implemented the tickets. Claude Opus 5.6 audited
  the result, fixed what it found, and added the scaled baseline, the replay and the
  baselines on hundreds of seeds. The author made the decisions. Commits carry a
  `Co-Authored-By` trailer.

## Prior work and what this adds

Synalinks itself is the prior open-source building block. The branch
`feat/neural-network` adds:
- the module, the optimizer, their tests and their documentation pages, with the optional
  `neural` extra;
- the two experiments, with their data, results and READMEs;
- the design ([exdsgift/synalinks#1](https://github.com/exdsgift/synalinks/pull/1)) and
  operational metrics that count the optimizer's language models
  ([exdsgift/synalinks#2](https://github.com/exdsgift/synalinks/pull/2)), which upstream
  now counts too, in its own version;
- a fix to `Optimizer.measure`, which lost the tokens and the cost that the first training
  step had spent. It is in this branch only, for now.

Four other fixes to upstream code were opened from upstream `main` with a failing test and
merged there:
- [SynaLinks/synalinks#496](https://github.com/SynaLinks/synalinks/pull/496): a custom
  `build` receives a single data model, not a one-element list;
- [SynaLinks/synalinks#499](https://github.com/SynaLinks/synalinks/pull/499):
  `Module.get_build_config` keeps the input schema, so a saved `NeuralNetwork` loads with
  the schema it was built with;
- [SynaLinks/synalinks#500](https://github.com/SynaLinks/synalinks/pull/500): OMEGA masks
  only the top level of a variable, so nested records such as a network's weights survive;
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
