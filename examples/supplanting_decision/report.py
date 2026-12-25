"""Turn every result file into `results/summary.md` and the crossover plot.

    python report.py

`summary.md` holds the test accuracy per condition, what a prediction and the training
cost, the verdict on the success criterion and the code snippets of the trajectories
flagged for manual review. `crossover.png` plots the accuracy against the number of
labelled rows. A condition without a result file is left out; the verdict needs LM
budget 25 and backprop at N = 16 and N = 64, and the `Decision`. Two sections read
`many_draws.json`, which `many_draws.py` writes: the methods without a language model on
hundreds of draws of the labelled rows, and the networks written without any row.
"""

import json
import re
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")  # no display: the script also runs in a container
import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent / "results"
# The conditions in table order, by the file name without its `_s<seed>.json`. Any
# other file counts in no condition: `rlm_pilot_*.json` counts in the cap only.
CONDITIONS = {
    "decision": "Decision, zero-shot",
    "rlm_b0_n64": "LM, budget 0, N = 64",
    **{f"rlm_b25_n{n}": f"LM, budget 25, N = {n}" for n in (16, 64, 256)},
    **{f"backprop_n{n}": f"Backprop, N = {n}" for n in (16, 64, 256, 369)},
    **{
        f"backprop_scaled_n{n}": f"Backprop, scaled inputs, N = {n}"
        for n in (16, 64, 256, 369)
    },
}
METHODS = {  # of `many_draws.json`
    "backprop": "Backprop",
    "backprop_scaled": "Backprop, scaled inputs",
    "logistic": "Logistic regression",
}
COLORS = {
    "rlm_b25": "#257de0",
    "backprop": "#00b894",
    "backprop_scaled": "#00614e",
    "decision": "#f47230",
}
MAJORITY = 125 / 200  # the accuracy of always answering "benign" on the test set
SEEDS = 3  # per condition of the criterion, except the single `Decision` pass
MARGIN = 0.05  # accuracy points that budget 25 at N = 64 may lose to the `Decision`
CRITERION = (
    "mean test accuracy of budget 25 ≥ backprop at N = 16 and at N = 64, and at N = 64 "
    f"≥ the `Decision` − {MARGIN:.2f}, {SEEDS} seeds each"
)
# In a snippet, any case: fitting a network, or loading the data. scikit-learn bundles
# the dataset, and the sandbox imports what the environment has installed.
FLAGGED = ("grad", "lstsq", "optimize", "fit(", "epoch", "sklearn", "datasets", "csv")


def load_runs(results):
    """The result files of each condition of `CONDITIONS` that has one, by seed."""
    runs = {key: [] for key in CONDITIONS}
    for path in results.glob("*.json"):
        key = re.sub(r"_s\d+$", "", path.stem)
        if key in runs:
            runs[key].append(json.loads(path.read_text()))
    return {
        key: sorted(r, key=lambda r: r.get("seed", 0)) for key, r in runs.items() if r
    }


def table(header, rows):
    return "\n".join(
        f"| {' | '.join(row)} |" for row in [header, ["---"] * len(header), *rows]
    )


def mean_std(values):
    """The mean and the sample standard deviation (ddof = 1) of `values`."""
    std = f"{stdev(values):.3f}" if len(values) > 1 else "n/a"
    return f"{mean(values):.3f} ± {std}"


def average(group, name):
    """The mean of `name` over the runs of a condition, `None` if they do not hold it."""
    return mean(r[name] for r in group) if name in group[0] else None


def accuracy_table(runs):
    rows = []
    for key, group in runs.items():
        # The `Decision` has no seed: it ran once.
        per_seed = ", ".join(
            f"{'s' + str(r['seed']) + ' ' if 'seed' in r else ''}{r['test_accuracy']:.3f}"
            for r in group
        )
        rows.append(
            [
                CONDITIONS[key],
                str(len(group)),
                mean_std([r["test_accuracy"] for r in group]),
                mean_std([r["test_balanced_accuracy"] for r in group]),
                per_seed,
            ]
        )
    header = ["Condition", "Seeds", "Accuracy", "Balanced accuracy", "Per seed"]
    return table(header, rows)


def cost_table(runs):
    """What a prediction costs, and what the training costs once.

    Only the `Decision` pays per prediction. A network is not asked to price its own
    predictions: `n/a` where a script did not time them (backprop).
    """
    rows = []
    for key, group in runs.items():
        decision = key == "decision"
        latency = average(group, "seconds_per_prediction")
        rows.append(
            [
                CONDITIONS[key],
                f"{average(group, 'cost_per_1000') or 0:.2f}",
                "n/a" if latency is None else f"{latency * 1000:,.1f}",
                "none" if decision else f"{average(group, 'cost') or 0:.4f}",
                "n/a" if decision else f"{average(group, 'wall_seconds'):.0f}",
            ]
        )
    header = [
        "Condition",
        "Cost per 1,000 predictions (USD)",
        "Latency per prediction (ms)",
        "Training cost per run (USD)",
        "Training wall time (s)",
    ]
    return table(header, rows)


def rates_table(runs):
    """The validation and test accuracy of every learning rate of each backprop run.

    The best validation accuracy chooses the rate and a tie goes to the lowest, so a
    run where several rates tie rests on a tie-break: the table shows what the other
    rates would have scored. Runs written without the per-rate numbers are left out.
    """
    rows = []
    for key, group in runs.items():
        for run in group if key.startswith("backprop") else []:
            if "test_scores" not in run:
                continue
            validation = run["validation_accuracy"]
            tied = [
                rate for rate, v in validation.items() if v == max(validation.values())
            ]
            rows.append(
                [
                    CONDITIONS[key],
                    str(run["seed"]),
                    f"{run['learning_rate']:g}",
                    " / ".join(f"{v:.3f}" for v in validation.values()),
                    " / ".join(
                        f"{run['test_scores'][rate]['test_accuracy']:.3f}"
                        for rate in validation
                    ),
                    (
                        f"tie between {', '.join(f'{float(r):g}' for r in tied)}"
                        if len(tied) > 1
                        else "no"
                    ),
                ]
            )
    header = [
        "Condition",
        "Seed",
        "Chosen rate",
        "Validation accuracy at 0.001 / 0.003 / 0.01",
        "Test accuracy at 0.001 / 0.003 / 0.01",
        "Tie on validation",
    ]
    return table(header, rows) if rows else ""


def verdict(runs):
    """The text of the verdict on the success criterion."""
    needed = ("rlm_b25_n16", "backprop_n16", "rlm_b25_n64", "backprop_n64", "decision")
    short = [
        f"{CONDITIONS[key]} has {len(runs.get(key, []))}"
        for key in needed
        if len(runs.get(key, [])) != (1 if key == "decision" else SEEDS)
    ]
    if short:
        return (
            f"**Not decidable**: every condition needs {SEEDS} seeds, and the `Decision` "
            f"one pass, but {'; '.join(short)}."
        )
    lm16, bp16, lm64, bp64, decision = (
        mean(r["test_accuracy"] for r in runs[key]) for key in needed
    )
    gaps = (lm16 - bp16, lm64 - bp64, lm64 - decision)
    # Rounded, so that a gap of exactly 0 or `-MARGIN` is not lost to floating point:
    # two true gaps differ by at least 1e-3 / 3.
    met = (
        round(gaps[0], 6) >= 0
        and round(gaps[1], 6) >= 0
        and round(gaps[2] + MARGIN, 6) >= 0
    )
    outcome = (
        "**Met.**"
        if met
        else "**Not met**: negative or inconclusive, read the per-seed results."
    )
    # Added after the runs, so it stands beside the criterion and not in it.
    scaled = "".join(
        f"\n- Budget 25 minus backprop on scaled inputs at N = {n}: "
        f"{lm - mean(r['test_accuracy'] for r in runs[key]):+.3f} (not in the criterion)"
        for n, lm in ((16, lm16), (64, lm64))
        if (key := f"backprop_scaled_n{n}") in runs
    )
    return (
        f"{outcome}\n\n"
        f"- Budget 25 minus backprop at N = 16: {gaps[0]:+.3f} (needs ≥ +0)\n"
        f"- Budget 25 minus backprop at N = 64: {gaps[1]:+.3f} (needs ≥ +0)\n"
        f"- Budget 25 at N = 64 minus the `Decision`: {gaps[2]:+.3f} "
        f"(needs ≥ -{MARGIN:.2f}){scaled}"
    )


def many_draws_section(runs, many):
    """The methods without a language model on hundreds of draws, or nothing."""
    rows = [
        [
            str(n),
            f"{average(runs[f'rlm_b25_n{n}'], 'test_accuracy'):.3f}",
            label,
            f"{mean(many[key][:SEEDS]):.3f}",
            mean_std(many[key]),
        ]
        for n in (16, 64, 256)
        for method, label in METHODS.items()
        if (key := f"{method}_n{n}") in many and f"rlm_b25_n{n}" in runs
    ]
    if not rows:
        return ""
    header = ["N", "LM, budget 25", "Method", "Same 3 draws", "300 draws, mean ± std"]
    return f"""## Against hundreds of draws

Test accuracy of the methods without a language model, each trained on the N / 2 training
rows. A declared extra, added after every language model run. The LM ran on 3 draws of the
labelled rows: compare it with the column of the same 3 draws, not with the mean of 300.

{table(header, rows)}

"""


def no_row_section(many):
    """The networks written without any row, beside rules without LM, or nothing."""
    rows = [
        [
            f"Written by the LM, {name.rsplit('_', 1)[1]}",
            f"{on_test:.3f}",
            f"{on_all:.3f}",
        ]
        for name, (on_test, on_all) in many.get("written_without_rows", {}).items()
    ] + [
        [f"Equal weights, cut at {cut}", "n/a", f"{accuracy:.3f}"]
        for cut, accuracy in many.get("equal_weights", {}).items()
    ]
    if not rows:
        return ""
    return f"""## Networks written without any row

The networks of budget 0 on the 200 test rows and on all 569, none of which their agent
saw, beside a rule without language model: the mean of the ten fields, each mapped to 0..1
by its documented range, is malignant above a cut.

{table(["Network or rule", "200 test rows", "All 569 rows"], rows)}

"""


def snippets(trajectory):
    """The code of each `run_python_code` call in the messages of a trajectory."""
    for message in trajectory:
        for call in message.get("tool_calls") or []:
            function = call["function"]
            if function["name"] != "run_python_code":
                continue
            try:
                yield json.loads(function["arguments"])["code"]
            except (ValueError, TypeError, KeyError):
                yield function["arguments"]  # malformed: still worth a look


def review_section(trajectories):
    """The snippets containing a word of `FLAGGED`, for each trajectory file."""
    parts = []
    for path in sorted(trajectories):
        codes = list(snippets(json.loads(path.read_text())))
        found = [(code, [w for w in FLAGGED if w in code.lower()]) for code in codes]
        flagged = [(n, code, words) for n, (code, words) in enumerate(found, 1) if words]
        parts.append(
            f"### {path.stem}\n\nSnippets run: {len(codes)}. Flagged: {len(flagged)}."
        )
        for n, code, words in flagged:
            matches = ", ".join(f"`{word}`" for word in words)
            parts.append(f"Snippet {n} contains {matches}:\n\n```python\n{code}\n```")
    return "\n\n".join(parts) or "No trajectory."


def summary(runs, trajectories, many):
    flagged = ", ".join(f"`{word}`" for word in FLAGGED)
    rates = rates_table(runs)
    rates = (
        f"## Backprop learning rates\n\nThe best validation accuracy chooses the rate, "
        f"and a tie goes to the lowest rate.\n\n{rates}\n\n"
        if rates
        else ""
    )
    return f"""# Supplanting a Decision results

## Test accuracy

{accuracy_table(runs)}

The standard deviation is the sample one (ddof = 1). The `Decision` ran once.

![Test accuracy against the number of labelled rows](crossover.png)

## Cost and latency

{cost_table(runs)}

{rates}## Verdict

Criterion: {CRITERION}.

{verdict(runs)}

{many_draws_section(runs, many)}{no_row_section(many)}## Snippets flagged for manual review

Snippets that contain {flagged}, in any case.

{review_section(trajectories)}
"""


def plot_crossover(runs, path):
    """Accuracy against N: the mean of each condition as a line, each seed as a point,
    and the `Decision`, which does not depend on N, as a horizontal line."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.set(
        title="Test accuracy against the number of labelled rows",
        xlabel="Labelled rows N",
        ylabel="Test accuracy",
    )
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for prefix, label in (
        ("rlm_b25", "LM, budget 25"),
        ("backprop", "Backprop"),
        ("backprop_scaled", "Backprop, scaled inputs"),
    ):
        keys = [key for key in runs if key.startswith(f"{prefix}_n")]
        sizes = [runs[key][0]["n"] for key in keys]
        color = COLORS[prefix]
        ax.plot(
            sizes,
            [mean(r["test_accuracy"] for r in runs[key]) for key in keys],
            color=color,
            label=label,
        )
        for key, n in zip(keys, sizes):
            seeds = [r["test_accuracy"] for r in runs[key]]
            ax.scatter([n] * len(seeds), seeds, s=30, color=color, alpha=0.5, zorder=3)
    if "rlm_b0_n64" in runs:
        zero = runs["rlm_b0_n64"]
        ax.scatter(
            [64] * len(zero),
            [r["test_accuracy"] for r in zero],
            marker="x",
            color=COLORS["rlm_b25"],
            label="LM, budget 0",
            zorder=3,
        )
    ax.axhline(MAJORITY, color="#999999", linestyle=":", label='Always "benign"')
    if "decision" in runs:
        ax.axhline(
            runs["decision"][0]["test_accuracy"],
            color=COLORS["decision"],
            linestyle="--",
            label="Decision, zero-shot",
        )
    sizes = sorted({r["n"] for group in runs.values() for r in group if "n" in r})
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.minorticks_off()
    ax.set_ylim(0.3, 1)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(results=RESULTS):
    runs = load_runs(results)
    if not runs:
        raise SystemExit(f"No result file in {results}.")
    plot_crossover(runs, results / "crossover.png")
    many = results / "many_draws.json"
    many = json.loads(many.read_text()) if many.exists() else {}
    path = results / "summary.md"
    path.write_text(summary(runs, (results / "trajectories").glob("*.json"), many))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
