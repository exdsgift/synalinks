# Weight-space programming: what the papers actually did

Type: research
Status: resolved
Blocked by:

## Question

What did the MIT CSAIL paper (Takehi, Teoh, Zhang, Khattab, Nov 2026) and its follow-ups/critique (arXiv 2611.08070, 2611.12066, 2611.13758, 2611.11604; blogs on DataCamp and Snowflake) actually do? Specifically: the agent scaffold (tools, prompts, how weights are shown to the LM), evaluation budgets, tasks and network sizes, how "from scratch" networks were written, results vs baselines, failure modes and the critique's main objections. Which of these choices should our optimizer and experiment copy, and which pitfalls must the experiment design avoid?

## Context pointer
Findings: branch `research/wsp-papers`, file `research/wsp-papers.md` (commit 45a356c, in worktree `.claude/worktrees/agent-a97e44f0328efb29f`).
- The original is a blog post with full logs (github.com/RikiyaT/lm_understand-logs), not a paper, and it does not use an RLM. One LLM (gpt-6-astra) writes one Python block per turn into a bubblewrap sandbox. Forward passes go through separate, host-counted tools (0/10/25/50), and running the network in the sandbox or fitting weights to data was forbidden. There is one run per budget.
- Strong results on fault removal and on structured from-scratch policies. Weak or negative results against tuned baselines, a few hundred labels, or healthy networks (Gemma, EEG experiment 2).
- The critique (2611.08070) finds that reading is driven by priors and memorization (it fails under label permutation and on unfamiliar datasets) and calls editing gains possibly just search. EEG (2611.13758) gives the best control set: planted visible and invisible faults, placebo edits, a clean control.
- Design conflict: issue #390 lets Keras run the model in the sandbox. Combined with training rows in the REPL, that makes `max_evaluations` meaningless. Either withhold labelled data, count sandbox passes, or label the condition "search allowed".
- The experiment needs a prior-free task, a named-versus-anonymised/permuted-label ablation, visible and invisible faults plus a clean control, a random-search/OMEGA baseline with the same budget, a 0/10/25/50 sweep with 3 or more seeds, same-architecture backprop baselines (tuned and few-label), pre-registered criteria, and reported cost.

## Answer

The source is the blog post "Sparks of Weight-Space Programming" (not an RLM): one LLM writes Python per turn in a locked sandbox, forward passes only via host-counted tools (budget 0/10/25/50), no fitting to data. Copy: host-counted budget, weight helpers, no-fitting rule. Avoid: letting the agent run the model on labelled data inside the sandbox (makes the budget meaningless). The experiment must answer the critique with a prior-free task, ablations, controls, an equal-budget search baseline, a budget sweep with ≥3 seeds and backprop baselines. Full detail on branch `research/wsp-papers`.
