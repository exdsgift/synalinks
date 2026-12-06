# 23: Full experiment runs (HITL)

**What to build:** the committed results that answer the success criterion.

**Lands in:** PR 4 · Must · spec Verification Plan, "Experiment"; item 24

**Blocked by:** 20 (Pilot run with a real LM), 22 (Report script)

**Status:** ready-for-human

- [ ] LM runs at budgets 0 and 25 for seeds 0, 1 and 2, each passing the cap check, on the model chosen in ticket 20
- [ ] Random search at 25 evaluations for the same seeds; backprop for the same seeds if ticket 21 is done
- [ ] Budget 10, with random search at 10, only if the cap minus the spend so far covers 3 more LM runs
- [ ] `report.py` has run; each flagged snippet is reviewed by hand and the outcome noted
- [ ] Result files, trajectories, summary and plots are committed
