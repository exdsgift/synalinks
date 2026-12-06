# Weight-space programming: what the papers actually did

Research for ticket `01-paper-research` (wsp-hackathon). Compiled 2026-12-06.

**How to read this note.** Every claim links to its source. Statements marked **[logs]** come from the
authors' released experiment logs, which I read directly through the GitHub API. Statements marked **[blog]** or
**[paper]** come from the HTML pages, read through a fetch tool that summarises them. Their numbers are probably
right, but check the source before quoting one in public. "Unverified" means I could not reach a primary source.

## 1. The original work (Takehi, Teoh, Zhang, Khattab)

- **What it is.** A blog post, not a paper: *Sparks of Weight-Space Programming: LLMs can natively read & write
  neural network weights*, MIT CSAIL, 2 Nov 2026. A "Response to Comments" section was added on 12 Nov.
  [blog](https://rikiyat.github.io/blog/weight-space-programming/). I found no arXiv version. The authors call
  weight-space programming "a concept", not a method, and present the experiments as evidence of an emerging
  capability ([blog, Response to Comments](https://rikiyat.github.io/blog/weight-space-programming/)).
- **Code and logs.** All prompts, replies, sandbox code and outputs, evaluations and networks are released for the
  runs the post reports. Trial runs of earlier prompts are left out
  ([logs README](https://github.com/RikiyaT/lm_understand-logs/blob/main/README.md)). The released harness is
  limited to `harness/sandbox.py`, `harness/codex_config.toml` and `harness/instructions.md`. Experiment 8's
  agent harness (prompts server, forward-pass server) is **not** released
  ([exp8 README, "Not included"](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md)).
  The edited Qwen checkpoint is on Hugging Face:
  [RikiyaT/Qwen3.5-0.8B-weight-space-programming](https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming).
- **Not an RLM.** The post never mentions Recursive Language Models
  ([blog](https://rikiyat.github.io/blog/weight-space-programming/)), although Zhang and Khattab also wrote
  [Recursive Language Models (arXiv 2512.24601)](https://arxiv.org/abs/2512.24601). Our RLM optimizer is therefore
  an extension, not a reproduction.

### 1.1 Agent scaffold [logs]

From the [logs README](https://github.com/RikiyaT/lm_understand-logs/blob/main/README.md):

- **Model.** A single LLM, `gpt-6-astra`, called through the Codex CLI (`codex exec` / `codex exec resume`), with
  the prompt on stdin.
- **Effort.** `high` for experiments 1, 2 and 4, `xhigh` for 3, 5, 6 and 7, `max` for 8.
- **No native tools.** Every built-in Codex tool (shell, file edits, web, sub-agents) is switched off. The system
  instructions are one neutral line. All 1,125 turns were audited as tool-free (`audit.tool_free`).
- **Text protocol for code.** Where code was allowed (experiments 3, 6, 7, 8), the model writes **one fenced
  `python` block per turn**. The harness runs it in its own sandbox and sends the printed output back as the next
  message. Budgeted forward passes use separate fenced blocks: ```` ```games ````, ```` ```positions ```` (Go) and
  ```` ```forward ```` (Qwen)
  ([exp6 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/README.md),
  [exp8 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md)).
- **Sandbox** ([harness/sandbox.py](https://github.com/RikiyaT/lm_understand-logs/blob/main/harness/sandbox.py)):
  - bubblewrap with `--unshare-all`, so no network;
  - a clean environment, a read-only venv and a persistent `/work` bind;
  - 900 s timeout, 96 GB memory limit, output cut at 20,000 characters;
  - a prelude defining `SHAPES`, `NAMES`, `load(name)` (zeros at start), `save(name, array)` (asserts the name,
    the exact shape and finite values), `saved()`, and task helpers such as `inp(row, col, plane)` and
    `mv(row, col)`.
- **How weights are shown.**
  - *No tools (experiments 1, 2, 4).* Every weight is printed in the prompt as text, rounded to 3 decimals, one
    matrix row per line, after the exact forward-pass formula and the input-index layout
    ([exp1 prompt](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp1_which_game/runs/breakout/prompt.txt)).
  - *Larger networks (experiments 3, 6, 8).* Weights stay out of the prompt. The model reaches them only through
    `load()`/`save()` in the sandbox, or through `save_edit(name, tensor)` in experiment 8's kernel
    ([exp6 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/README.md),
    [exp8 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md)).
- **From-scratch writing with no tools** (experiment 5). The reply ends with an ```` ```edits ```` block in a
  small assignment language, for example `W1[12, 0] = 2.5`, `W1[3:600:60, 0] = [...]` or `W3[:, 2] *= 2`. Only
  the last block is read, and unreadable statements are skipped
  ([exp5 prompt](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp5_write_from_scratch/runs/breakout/message.txt)).
  The authors' own reader first rejected `[ [` spacing and was fixed after the fact
  ([exp5 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp5_write_from_scratch/README.md)).

### 1.2 Budgets and rules [logs]

- **Go** (experiment 6;
  [README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/README.md),
  [prompt](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/runs/budget_10/message.txt)):
  - Up to **120 Python runs**, plus a separate **pass budget of 0, 10, 25 or 50**.
  - A *games pass* plays up to 128 games against practice opponents and returns a summary and every move.
  - A *positions pass* runs the network on up to 256 chosen positions, returning logits and, optionally, all
    hidden activations.
  - A failed request costs no pass. The session continues until every pass is used, and a final answer with
    passes left gets a reminder.
  - **Forbidden:** gradient descent or *any fitting of weights to data* (no regression or least squares on
    examples), search (MCTS, rollouts), and **running the network in the sandbox outside the pass tools**.
  - **Allowed:** writing weights by code from the model's own design, and rule code that does not run the network.
- **Qwen math** (experiment 8;
  [README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md)):
  - A persistent CPU kernel limited to 300 code runs.
  - Practice problems from GSM8K train (7,469) and MATH train (7,275), none from the test sets.
  - A forward-pass budget of **10, 25 or 50**. One pass is either up to 512 generations (or 256 paired
    original-versus-edited) or a teacher-forced read of up to 1,024 texts returning log-probs, hidden states, MLP
    activations and attention.
  - `save_edit` refuses edits to the final norm and the embedding/output layer, and whole-tensor scalings.
  - After 40 turns, the harness starts a fresh conversation with a "handoff" message: the task, the model's
    notebook and the current edit.
  - Partway through each run, the harness began requiring "EXPLAIN EVERY STEP" before each code block.
  - Benchmarks were never shown to the model.
- **Wall time and turns.**
  - Go: 2 turns and 22 min at budget 0, up to 90 turns and about 1.5 h of active time at budget 50.
  - Qwen: 74 to 158 turns and 8.5 to 20.3 h per run, including forward passes of up to about 30 min each.
  - Sources: [exp6 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/README.md),
    [exp8 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md).
- **Runs.** One run per budget condition in every sandbox experiment
  ([exp6 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/README.md),
  [exp8 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md)).

### 1.3 Tasks, sizes and results

| Exp | Task | Network | Tools / budget | Result | Source |
|---|---|---|---|---|---|
| 1 | Name the game from PPO weights | MLP 500→32→32→5, 17,253 weights | none | 4/4 correct; input channels were semantically labelled | [blog], [exp1 prompt](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp1_which_game/runs/breakout/prompt.txt) |
| 2 | Name the shape a DDPM generates | MLP 160→64→64→144, 23,824 weights | none | 3/3, drawn as outlines | [blog] |
| 3 | Training language and copying heads, middle blocks only | 4-layer char transformer, 7.16M weights | Python, no forward pass | correct language in all runs; heads match ground truth | [blog] |
| 4 | Repair a Kinetix PPO policy that never succeeds | 171,664 weights | none, one reply | 0% → 100% of 1,024 episodes, 3.5% of weights edited | [blog] |
| 5 | Write MinAtar policies from zero | 600→32→32→6 tanh, 20,486 weights | none, one reply | Breakout 517.4 vs PPO-500M 25.3; Seaquest 53.1 vs 88.9; Asterix 53.2 vs 55.2. Only 637–815 weights nonzero | [logs](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp5_write_from_scratch/README.md) |
| 6 | Write a 9x9 Go policy from zero | 243→512×6→82, 1,480,274 weights | Python plus 0/10/25/50 passes | Against hidden small PPO: 54/55% at budget 0, 84.0/80.8% at budget 50. Against the same-size tuned PPO (20.5M games): **26–43% (loses) at budget 0**, 70–78.5% at budget 50 | [logs](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/README.md) |
| 7 | Find the sycophantic Gemma 3 270M fine-tune | 270M weights | Python, plus an attention tool | weights only: failed 4/4; with attention patterns: 3/3 | [blog] |
| 8 | Make Qwen3.5-0.8B better at math | 0.8B weights | kernel plus 10/25/50 passes | MATH-500: 7.9 base, 12.3 / 14.1 / **48.1** at 10 / 25 / 50 passes. The 50-pass edit removes a "loop" direction from 64 columns of the layer-15 and layer-19 MLPs (131,072 weights) | [logs](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md) |
| 8b | Same, on Gemma 3 270M (no looping) | 270M weights | kernel plus passes | MATH-500 6.8 → 7.0–7.7: no real gain | [blog] |

[blog]: https://rikiyat.github.io/blog/weight-space-programming/

**Baselines as the authors defend them.** Each baseline tests only that experiment's narrow claim. For MinAtar,
the question is how far zero experience gets, and PPO shows the cost in experience. For Qwen, the question is
whether the looping weights can be found and fixed with thinking on
([blog, Response to Comments](https://rikiyat.github.io/blog/weight-space-programming/)).

**Note on "equal-sized".** The blog's setup lists a small PPO network, which reads as inconsistent with the
claim that Astra beat an equal-sized one. The logs settle it: a separate same-size baseline (512×6, learning
rate tuned over three values, three seeds) exists. Astra beats it only at 50 passes. Against untuned same-size
PPO (lr 3e-4) it wins 92–98%
([exp6 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/README.md)). The
baseline choice moves the headline a lot.

### 1.4 Failure modes the authors report

- **Weights alone were not enough** to find the sycophant (experiment 7). The model needed attention activations
  ([blog](https://rikiyat.github.io/blog/weight-space-programming/)).
- **Editing removes an obstacle but cannot add a missing ability.** Gemma did not improve
  ([blog](https://rikiyat.github.io/blog/weight-space-programming/)).
- **Small budgets barely helped Qwen.** 10 and 25 passes left it looping (87.2% and 86.4% of answers still hit
  the token limit). The 25-pass run picked a different edit, switching off one attention head
  ([exp8 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md)). With one run
  per budget, the jump at 50 passes cannot be told apart from run-to-run variance.
- **Harness problems happened**: a content-filter refusal (exp 8, turn 6), multi-hour resume failures, and the
  parser bug in experiment 5 ([exp8 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md),
  [exp6 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/README.md),
  [exp5 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp5_write_from_scratch/README.md)).
- **Context length and harness design** are named as the current limits
  ([blog, What Comes Next](https://rikiyat.github.io/blog/weight-space-programming/)).

## 2. The critique: arXiv 2611.08070 (Ahmed, BRAC University)

[Abstract](https://arxiv.org/abs/2611.08070), [HTML](https://arxiv.org/html/2611.08070v1) [paper].

- **Setup.**
  - Claude Opus 5.5 at xhigh effort, through Claude Code, with no tools, no forward passes and no code.
  - It reads all weights of about 125k-parameter CNNs as text, rounded to 3 decimals.
  - Five datasets: CIFAR-10, KMNIST, Cats vs Dogs, a fast-food set and SAT-6.
  - Dataset names, class names and normalization constants are withheld.
  - Mostly single runs.
- **Findings.**
  - Local arithmetic works. The model inferred about 3 optimizer steps from batch-norm statistics, and the
    output-layer sign pattern recovers CIFAR-10's vehicle/animal split.
  - Semantic judgments follow dataset priors. KMNIST was called MNIST. Fast food was called CIFAR-10. A 99.57%
    SAT-6 network was called CIFAR-10 animals, with 0/6 classes correct.
  - Under **label permutation**, the model found the split at the new indices but got every class pair wrong.
  - With **shuffled weights**, confidence dropped (45%), but the model still described natural images.
  - By the model's own account, it read the first and last layers closely and only sampled the middle layers.
    Several claims built on that partial tracing failed verification.
- **Main objections to WSP claims.**
  - Reading may be driven by priors rather than by weight analysis.
  - Some original experiments gave semantic anchors, such as labelled input channels, or tools and forward
    passes.
  - Editing gains may come from **search** rather than understanding.
  - The paper explicitly says it does not refute the original claims, and it did not test editing.
- **Audit protocol it proposes.**
  - label permutation;
  - withheld names;
  - shuffled-weight control;
  - non-standard architectures;
  - datasets varied by familiarity;
  - scoring rules fixed in advance;
  - a forward-pass flow test with exact logits;
  - a tool-use condition;
  - blind editing;
  - repeats across seeds and models;
  - preregistration and a second rater.
- **Does the original respond?** I could not confirm that the blog's "Response to Comments" engages with this
  paper. The fetched page does not cite it, and the objections it answers are unnamed
  ([blog](https://rikiyat.github.io/blog/weight-space-programming/)).

## 3. Follow-ups

### 3.1 Medical imaging: arXiv 2611.12066 (Charité and others)

[Abstract](https://arxiv.org/abs/2611.12066), [HTML](https://arxiv.org/html/2611.12066v1),
[code](https://github.com/MaximilianLindholz/weight-space-programming-medical) [paper].

- **Setup.**
  - Claude Opus 5.5 and GPT-6 Astra, at high effort, with a 128k-token output limit.
  - **One reply, no tools, no images.** The model writes a prose design, then an `edits` block (the same idea as
    the original's experiment 5).
  - Three independent calls per model.
- **Network.** "ProgNet": one 3×3 conv layer with 10 filters, average pooling, and a linear read-out on 28×28
  input. That is 591 to 6,974 parameters, small because of the single-reply output limit.
- **Results** (mean test AUC over 6 MedMNIST tasks):
  - Opus 0.719, Astra 0.711.
  - Zero-shot MedSigLIP 0.588. The LLMs beat it on 5 of 6 tasks.
  - **Adam on the same network with 256 labels: 0.828**, better on every task.
  - On SynthUterus (public only since Feb 2026, so unlikely to be in training data): Opus 0.764, but **Astra
    0.136**. Astra assumed a wrong image layout, which inverted its features. The prompt did not describe the
    layout.
- **Other observations.**
  - Opus's weights were 22–94% exact zeros, with 8–145 distinct values.
  - The LLMs set output biases from class priors that the prompt never stated, a sign of dataset memory.
- **Conclusion.** LLMs "do not yet replace training data".

### 3.2 EEG and ECG: arXiv 2611.13758 (EPFL)

[Abstract](https://arxiv.org/abs/2611.13758), [HTML](https://arxiv.org/html/2611.13758v1),
[site](https://daravaram.github.io/BioWSP) [paper]. This is the closest to our design: the most careful controls
and a host-side budget.

- **Scaffold.**
  - Three models: Opus 5.5, GLM-5.3 and DeepSeek-V4.1-Flash.
  - A persistent Python session holding the weight tensors, with fixed limits on turns, code runs and tokens.
  - Two kinds of feedback:
    - *Evaluate calls*: balanced accuracy on a **fresh random batch of 128 practice trials**, noisy by about ±4
      points.
    - *Passes*: scores, per-class results, activations, and paired comparisons. A probe pass runs the network on
      signals the model writes itself.
  - A Landlock sandbox blocks reads of the data, model and test files.
  - Gradients, optimizers and iterative fitting are forbidden.
- **Data.** Disjoint subject splits. The LLM sees only 5 practice subjects (EEG) or one patient-wise fold (ECG).
- **Networks.** TinyEEGNet, 2,730 weights. ECGResNet, 941,189 weights.
- **Results.**
  - (1) **Reading the task from the weights failed** for every model.
  - (2) **No model improved an already healthy network**, whether given 0 or 30 evaluate calls.
  - (3) **Visible planted faults** were repaired and named (Opus and DeepSeek recovered 0.94–1.00, against 0.54
    for the best gradient fix). **Invisible faults** (swapped outputs, mirrored electrodes) were named in at most
    17% of runs, and fixes came from feedback-guided edits rather than diagnosis.
  - (4) ECG shortcut artifacts were named. No model beat the best standard fix.
  - (5) **From zero, with 100 passes and 5 subjects**, Opus reached 0.834 on 65 test subjects. Gradient descent
    on 30 subjects reached 0.806, on 5 subjects 0.704. This is the "6x fewer subjects" claim. Hand-crafted
    pipelines on task A: alpha power 0.746, CSP+LDA 0.779.
  - Cost per network: about $8.50–9.08 and 38–39 min, against 2–5 s of GPU training.
- **Controls worth copying.**
  - random-init and shuffled-label networks;
  - a clean network, where no change is the right answer;
  - **placebo edits of matched size**;
  - standard fixes as baselines: bias recalibration, fine-tuning, last-layer retraining;
  - success rules fixed before the runs;
  - a separate LLM grader with a pre-written rubric.
- **Limitations stated by the authors.**
  - single runs for several experiments;
  - one grader model, with no manual check of its grades;
  - public datasets that may be in the models' training data.

### 3.3 Policies with model checking: arXiv 2611.11604 (Gross)

[Abstract](https://arxiv.org/abs/2611.11604), [HTML](https://arxiv.org/html/2611.11604v1) [paper]. No code linked.

- **Setup.**
  - DeepSeek-V4-Pro and Kimi-K3.1-Pro, at temperature 0, with 3 seeds.
  - The LLM writes all weights of a ReLU policy (16 or 2×32 hidden units) as **JSON**, with three fields: weights,
    notes, and "checks". The checks are 5–20 states with the action the network should pick there.
  - Before evaluation, the network is self-checked on those states.
- **Repair loop.**
  - *Dataset repair*: up to 200 misclassified states shown per round, at most 5 rounds.
  - *Model-checking repair*: the Storm model checker computes the exact PCTL probability, at most 5 rounds.
  - At most 30 LLM calls per run.
- **Results.**
  - All 18 runs reached the optimal probability straight after creation.
  - In one run, dataset repair raised accuracy from 37.9% to 98.4% but **broke the safety property** (probability
    0). One model-checking round restored it. A proxy metric can hide what the reward should measure.
  - Networks at 39% accuracy were still optimal.
- **Failure mode: wrong matrix shapes.** 40 shape errors in 95 answers, 38 of them hidden matrices with 30–34
  rows instead of 32.

## 4. Blogs (secondary)

- **DataCamp** ([blog](https://www.datacamp.com/blog/weight-space-programming)): a summary of the original. It
  agrees with the logs on the headline numbers and adds a cost estimate: one tool-free replay used about 73.7k
  input tokens and cost under $1. It attributes the 51.0% MATH-500 re-run of the edited checkpoint to Hugging
  Face's Ahsen Khaliq. **Unverified**: I did not check the demo Space
  ([akhaliq/weight-space-programming-demo](https://huggingface.co/spaces/akhaliq/weight-space-programming-demo)).
- **Snowflake** ([blog](https://www.snowflake.com/en/developers/blog/editing-neural-network-weights-with-an-llm/)):
  **unverified**. The site returned HTTP 403 to WebFetch and a Cloudflare block to curl. A search snippet says the
  post is titled "Flakes of Weight-Space Programming", is by Josh Reini (Cortex AI), and shows an LLM editing a
  small network's weights on Snowflake. I could not read its setup or results.
- **Other replications.** The blog cites replications by
  [MatinKhajavi](https://github.com/MatinKhajavi/Weight-Space-Programming) and
  [statsleelab](https://github.com/statsleelab/weight_space_programming), and the benchmark
  [IWIBench (arXiv 2611.08647)](https://arxiv.org/abs/2611.08647). I did not read these.
- **iWSP** ([arXiv 2611.18114](https://arxiv.org/abs/2611.18114),
  [code](https://github.com/csinva/weight-space-programming-autoresearch)): Microsoft Research and others. An
  agent writes weights in code, sees only a single validation score per iteration, and keeps the best revisions.
  This is the closest analogue to Synalinks' propose / score / keep-best loop. I read only its README.

## 5. Answer to the ticket's question, in brief

- **Scaffold.** One LLM writes one Python block per turn into a bubblewrap sandbox with a persistent folder and
  `load`/`save` helpers that check shapes. Forward passes go through **separate, host-counted tools**. Running
  the network in the sandbox is forbidden, and so is fitting weights to data. Small networks are shown as text in
  the prompt; larger ones live only in the sandbox.
- **Budgets.** 0, 10, 25 or 50 passes. A pass is a large batch (up to 128 games or 512 problems). There are also
  caps on code runs (120 to 300).
- **Sizes.** From 17k-weight MLPs (text, one reply) up to a 1.5M-weight Go network and an edit to a 0.8B model
  (sandbox).
- **From scratch.** Either an `edits` assignment block in one reply, from rules, source code and I/O layout, or
  Python design scripts that compute weights from formulas. All weights start at zero.
- **Results.** Strong on structured RL tasks and on fault removal (Kinetix, Qwen loops, visible EEG faults).
  Weaker or negative against tuned or longer-trained baselines, or a few hundred labels (Seaquest, Asterix,
  medical, Go at budget 0). No gain on healthy networks (Gemma, EEG experiment 2).
- **Main criticisms.**
  - Priors and memorization drive the "reading" results.
  - Semantic anchors in prompts.
  - Search versus understanding.
  - Single runs.
  - Baselines picked per claim.

## 6. Implications for our design

### What to copy

1. **Keep the evaluation budget on the host and separate from free code.** The paper's budget only means
   something because the model **cannot run the network in the sandbox**. Passes are the only way to execute it
   ([Go prompt, rule (c)](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp6_go_from_scratch/runs/budget_10/message.txt)).
   **This conflicts with issue #390's settled decision that Keras is importable in the sandbox "so the agent can
   run the real model while probing".** If the sandbox also holds training rows (the issue loads best/worst
   predictions), the agent can hill-climb or run finite-difference search against those rows for free, and
   `max_evaluations` stops measuring anything. Choose one, and say which in the experiment:
   - (a) the sandbox holds no labelled data, so running the model only shows activations on inputs the agent
     makes up (like the Go positions pass, which counts as a pass, or the EEG probe pass); or
   - (b) running the model in the sandbox is allowed and the condition is labelled "search allowed", with the
     number of sandbox forward passes logged.

   Also adopt the rule against fitting weights to data with least squares or regression on examples, or the
   result is just closed-form training.
2. **Copy the helper shape of `load`/`save`**: assert the name and the exact shape, refuse NaN or inf, and
   provide a persistent work folder, a per-run timeout and output truncation (20k characters)
   ([sandbox.py](https://github.com/RikiyaT/lm_understand-logs/blob/main/harness/sandbox.py)). Shape errors are
   the most common LLM failure ([2611.11604](https://arxiv.org/html/2611.11604v1)). Our plan to validate
   candidates before charging an evaluation matches the paper: a failed pass request is not counted.
3. **Sweep budgets 0, 10, 25 and 50**, which matches the issue's `max_evaluations=0` setting. Run **several
   seeds per budget**. The original's one run per budget cannot separate its 25-to-50 jump from noise.
4. **Make each evaluation informative**: per-sample results, worst cases and paired comparisons of parent versus
   child on the same rows ([exp8 passes](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md),
   [2611.13758](https://arxiv.org/html/2611.13758v1)). Also offer an activations or probe view; experiment 7
   failed without one.
5. **Hold out what is scored.** The model sees only practice data. Scoring is hidden and done once at the end.
   This matches the issue's rule that `evaluate` sees only the training batch while validation decides survival.
   Keep a test split that neither the agent nor the optimizer's keep-best step ever touches. Selection on
   validation is itself an optimization.
6. **Log everything**: code, outputs, evaluation requests and results, token usage, wall time and cost. Consider
   requiring a short explanation before each code block (the exp 8 "EXPLAIN EVERY STEP" rule). This makes runs
   auditable and answers the "search, not understanding" objection with evidence.
7. **For a zero-feedback condition with weights in the prompt, use a path-addressed edit format**, the `edits`
   block written against our weight paths. Make its parser tolerant, and test it before the runs (exp 5's parser
   bug).

### What to avoid

- **Only reporting baselines that flatter WSP.** Report backprop on the **same architecture and the same data**,
  with a tuned learning rate, next to the untuned one. Report a few-label backprop baseline (Adam with 256 labels
  beat every written network in [2611.12066](https://arxiv.org/html/2611.12066v1)). Include OMEGA, and a
  hand-crafted or classical baseline (EEG: alpha power, CSP+LDA).
- **Expecting gains on healthy networks.** Both Gemma and EEG experiment 2 showed none. Use tasks with a
  removable fault, or from-scratch writing, and include a healthy-network control where the correct output is "no
  change".
- **Leaking semantic anchors by accident.** Feature and label names in the `description` field, or in data
  model field names, let the LLM use dataset memory: unstated class priors in medical, CIFAR guesses in the
  critique. Astra's wrong layout guess in medical shows the other side: too little description inverts results.
- **Using famous public datasets as the only task.** Use a synthetic or freshly generated task where memorization
  is impossible.
- **Proxy rewards.** Accuracy rose while the safety property collapsed in
  [2611.11604](https://arxiv.org/html/2611.11604v1). Score with the reward we actually care about.
- **Single runs, and success criteria picked after the fact.**

### What the experiment must include to answer the critique

1. **A prior-free task.** A synthetic tabular task with a planted rule, or a freshly generated dataset, so
   success cannot come from dataset memory.
2. **An anchor ablation.** Run the same task with meaningful feature and label names versus anonymised ones
   (`x0..xn`, `class_a/b`), and with **permuted label order**
   ([2611.08070](https://arxiv.org/html/2611.08070v1)).
3. **Planted faults, visible and invisible.** A visible fault is a hot unit or a shifted bias. An invisible
   fault is swapped outputs or permuted inputs. Add a clean control. Score both repair and whether the agent
   **names the mechanism** ([2611.13758](https://arxiv.org/html/2611.13758v1)).
4. **Search-versus-understanding controls.**
   - A **random-search or OMEGA baseline with the same evaluation budget**. If the LLM agent does no better than
     budget-matched blind mutation, the "understanding" claim fails.
   - **Placebo edits of matched size.**
   - A shuffled-weights control for any reading claim.
5. **A budget sweep (0/10/25/50) with at least 3 seeds per cell**, reporting mean and spread, plus backprop on
   the same architecture at matched and at full data.
6. **Success criteria written before the runs**, a held-out test split, and reported cost and wall time against
   backprop's seconds. EEG reported $8.50 and 38 min per network.
7. **A written statement of what the sandbox may do**: can it run the model, does it hold labelled data, is
   closed-form fitting allowed. Then audit the logs for violations, as the original audited every turn for tool
   use.

## Unverified or open

- The Snowflake post is unread (blocked).
- The Hugging Face re-run (51.0%) is unread.
- Experiments 1–4 and 7: I checked them only through the blog page and the experiment 1 prompt, not against
  their eval files.
- Experiment 8's agent harness code is not public.
- The papers' numbers come from tool-summarised HTML. Check them against the PDFs before quoting them in public.
