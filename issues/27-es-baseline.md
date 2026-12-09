# 27: An LM-free evolution strategy baseline

Type: task (AFK). Status: done, merged as exdsgift/synalinks#12 on 2026-12-09 (protocol fixed the same day, before any run).

## Question

Random search perturbs the starting weights and never climbs, so beating it says
little. Does the LM still beat a black-box search that climbs, at the same evaluation
budget?

## Answer (protocol, fixed before the runs)

- **Algorithm:** a (1+1)-ES with the one-fifth success rule (Rechenberg 1973). Each
  child is the current best network of the proposal plus Gaussian noise of std σ on
  every weight. It replaces the current best when its training reward is at least as
  high. After each evaluation, σ ← σ · exp((success − 1/5) / √(n + 1)), where n is the
  number of weights (42 or 7). σ starts at 0.1, the std of random search, and carries
  over from one proposal to the next. The architecture never changes.
- **Why not CMA-ES:** at n = 42 its default population is 15 children, so 25 evaluations
  are under two generations and the covariance never adapts. The (1+1)-ES is the usual
  choice for such small budgets, and it needs no new dependency.
- **Where:** `run_random_search.py --strategy es`, files `es_<variant>_b<budget>_s<seed>.json`.
  Same `fit`, same `evaluate`, same seeds 0, 1, 2 as random search.
- **Conditions:** the six of random search: budgets 10, 25, 50; 1 hidden unit at 25;
  6 proposals of 25 from both starts. 18 runs, no LM, no cost.
- **Reporting:** a declared extra. The registered criteria stay against random search
  and do not change. `report.py` adds the ES rows to the tables and plots, and a section
  with LM minus ES for each pair, with no threshold.
- **What would change the claim:** if the ES mean at budget 25 (or with 6 proposals) is
  at least the LM's, the READMEs say that the LM does not beat a simple black-box search
  at equal budget, and the "In short" summary drops any claim to the contrary.

## Outcome (2026-12-09)

Ran on `dd18e7fe` in Docker, 18 runs, about 20 minutes; results and READMEs in
`c753ae6a`, exdsgift/synalinks#12. Mean test accuracy, LM against ES: budget 10 0.523
vs 0.632; 25 0.717 vs 0.687; 50 0.805 vs 0.745; 1 hidden unit 25 0.656 vs 0.575;
6 proposals 0.894 vs 0.833; 1 hidden unit, 6 proposals 0.897 vs 0.591. The clause
"ES at least the LM" did not trigger at 25 or with 6 proposals, but the gaps on the
default start are within the spread of 3 seeds, and the ES is ahead at 10: the READMEs
say so. The LM's clear lead is on the 1-hidden-unit start, where the ES cannot grow the
network. A rerun of `es_b25_s0` is identical apart from timings.
