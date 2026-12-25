"""Turn every result file into `results/summary.md` and four plots.

    python report.py

`summary.md` holds the test accuracy per condition, the cost per LM run, the verdict on
the registered success criterion, the size of the networks the LM runs kept, the verdict
on the growth criterion, the runs with several proposals and the verdicts on their two
criteria, and the code snippets of the trajectories flagged for manual review.
A section compares each LM condition with the (1+1)-ES of the same evaluations and
start, with no threshold. `accuracy.png`, `cost.png` and `proposals.png` are written next
to it, and `polygons.png` when `replay.py` has saved the networks of `GROWING`. A condition
without a result file is left out; the registered verdict needs LM budgets 0 and 25 and
random search 25, and the growth verdict needs the LM at budget 25, random search 25 and
backprop on the 1-hidden-unit start. Criterion A of the proposals needs the LM and random
search with 6 proposals on the default start, and criterion B the same on the
1-hidden-unit start, with backprop there.

Two sections read `many_seeds.json`, which `many_seeds.py` writes: the LM next to hundreds
of seeds of each baseline, and the replication of the growth on new data, which needs its
five LM runs.
"""

import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")  # no display: the script also runs in a container
import matplotlib.pyplot as plt
import numpy as np
import task
from many_seeds import STRATEGIES

RESULTS = Path(__file__).parent / "results"
# The conditions in table order, by the file name without its `_s<seed>.json`. Any
# other file counts in no condition: `rlm_pilot_*.json` counts in the cap only.
CONDITIONS = {
    "rlm_b0": "LM, budget 0",
    "rlm_b10": "LM, budget 10",
    "rlm_b25": "LM, budget 25",
    "rlm_b50": "LM, budget 50",  # declared extra: the criterion ignores it
    "random_b10": "Random search, budget 10",
    "random_b25": "Random search, budget 25",
    "random_b50": "Random search, budget 50",
    "backprop": "Backprop",
    # The start is too small to solve the task: the agent has to grow the network.
    "rlm_h1_b25": "LM, 1 hidden unit, budget 25",
    "random_h1_b25": "Random search, 1 hidden unit, budget 25",
    "backprop_h1": "Backprop, 1 hidden unit",
    # Several proposals in one `fit`, each from the best network so far.
    "rlm_k6_b25": "LM, budget 25, 6 proposals",
    "random_k6_b25": "Random search, budget 25, 6 proposals",
    "rlm_h1_k6_b25": "LM, 1 hidden unit, budget 25, 6 proposals",
    "random_h1_k6_b25": "Random search, 1 hidden unit, budget 25, 6 proposals",
    # The capacity of the start: backprop at the widths between it and the default.
    "backprop_h2": "Backprop, 2 hidden units",
    "backprop_h3": "Backprop, 3 hidden units",
    "backprop_h4": "Backprop, 4 hidden units",
    # A declared extra, added after every criterion: a search that climbs, without LM.
    "es_b10": "(1+1)-ES, budget 10",
    "es_b25": "(1+1)-ES, budget 25",
    "es_b50": "(1+1)-ES, budget 50",
    "es_h1_b25": "(1+1)-ES, 1 hidden unit, budget 25",
    "es_k6_b25": "(1+1)-ES, budget 25, 6 proposals",
    "es_h1_k6_b25": "(1+1)-ES, 1 hidden unit, budget 25, 6 proposals",
    # The replication: every run draws its own rings.
    "rlm_h1_k6_new_b25": "LM, 1 hidden unit, budget 25, 6 proposals, new data",
}
# By family.
COLORS = {
    "rlm": "#257de0",
    "random": "#f47230",
    "es": "#8e44ad",
    "add": "#4a4a4a",
    "backprop": "#00b894",
}
SEEDS = 3  # per condition of the criterion
MARGIN = 0.10  # accuracy points that budget 25 must gain over budget 0
CRITERION = (
    f"mean test accuracy of budget 25 ≥ budget 0 + {MARGIN:.2f} and "
    f"> random search 25, {SEEDS} seeds each"
)
GREW = 2  # seeds of the growth criterion whose kept network has more parameters
GROWTH_CRITERION = (
    f"on the 1-hidden-unit start, the kept network of budget 25 has more parameters than "
    f"the start in at least {GREW} of {SEEDS} seeds, and its mean test accuracy is "
    f"≥ the mean of backprop + {MARGIN:.2f} and > random search 25, {SEEDS} seeds each"
)
PROPOSALS = 6  # per run of the criteria below
SOLVED = 0.90  # accuracy that criterion B reports on, with no verdict on it
# Criterion A: iterating improves the network of the default start. Criterion B: the
# proposals grow a start too small to solve the task, until it solves it.
ITERATING_CRITERION = (
    f"on the default start, the mean test accuracy after proposal {PROPOSALS} is ≥ the "
    f"mean after proposal 1 of the same runs + {MARGIN:.2f} and ≥ random search "
    f"({PROPOSALS} proposals of 25) + {MARGIN:.2f}, {SEEDS} seeds each"
)
SOLVING_CRITERION = (
    f"on the 1-hidden-unit start, the kept network after proposal {PROPOSALS} has more "
    f"parameters than the start in at least {GREW} of {SEEDS} seeds, and its mean test "
    f"accuracy is ≥ the mean of backprop + {MARGIN:.2f} and > random search "
    f"({PROPOSALS} proposals of 25), {SEEDS} seeds each"
)
# The replication of the growth, fixed before its runs: the searches of criterion B cannot
# add a unit, so it says nothing against one that can.
REPLICATION = "rlm_h1_k6_new_b25"
REPLICATION_SEEDS = (3, 4, 5, 6, 7)
REPLICATION_SOLVED = 0.95  # above a triangle (0.892), below the best possible (0.977)
REPLICATION_NEEDED = 2
REPLICATION_CRITERION = (
    f"in {len(REPLICATION_SEEDS)} new LM runs from the 1-hidden-unit start, with "
    f"{PROPOSALS} proposals of 25 and each on its own draw of the rings, at least "
    f"{REPLICATION_NEEDED} end at a test accuracy ≥ {REPLICATION_SOLVED:.2f}"
)
# Per start: the LM, random search, the (1+1)-ES, a search that adds units, backprop.
STARTS = {
    "8 hidden units": (
        "rlm_k6_b25",
        "random_k6_b25",
        "es_k6_b25",
        "add_k6_b25",
        "backprop",
    ),
    "1 hidden unit": (
        "rlm_h1_k6_b25",
        "random_h1_k6_b25",
        "es_h1_k6_b25",
        "add_h1_k6_b25",
        "backprop_h1",
    ),
}
GROWING = "rlm_h1_k6_b25_s0"  # the run `polygons.png` draws: 1 unit, then 4, 8 and 32
FLAGGED = ("grad", "lstsq", "optimize", "fit(", "epoch")  # in a snippet, any case


def load_runs(results):
    """The result files of each condition of `CONDITIONS` that has one, by seed."""
    runs = {key: [] for key in CONDITIONS}
    for path in results.glob("*.json"):
        key = path.stem.rsplit("_s", 1)[0]
        if key in runs:
            runs[key].append(json.loads(path.read_text()))
    return {key: sorted(r, key=lambda r: r["seed"]) for key, r in runs.items() if r}


def table(header, rows):
    return "\n".join(
        f"| {' | '.join(row)} |" for row in [header, ["---"] * len(header), *rows]
    )


def mean_std(values):
    """The mean and the sample standard deviation (ddof = 1) of `values`."""
    std = f"{stdev(values):.3f}" if len(values) > 1 else "n/a"
    return f"{mean(values):.3f} ± {std}"


def accuracy_table(runs):
    rows = []
    for key, group in runs.items():
        values = [r["test_accuracy"] for r in group]
        per_seed = ", ".join(f"s{r['seed']} {r['test_accuracy']:.3f}" for r in group)
        rows.append([CONDITIONS[key], str(len(group)), mean_std(values), per_seed])
    return table(["Condition", "Seeds", "Mean ± std", "Per seed"], rows)


def cost_table(runs):
    rows = [
        [
            CONDITIONS[key],
            f"s{r['seed']}",
            f"{r['cost']:.4f}",
            f"{r['total_tokens']:,}",
            f"{r['wall_seconds']:.0f}",
        ]
        for key, group in runs.items()
        if key.startswith("rlm")
        for r in group
    ]
    header = ["Condition", "Seed", "Cost (USD)", "Total tokens", "Wall (s)"]
    return table(header, rows) if rows else "No LM run."


def undecided(runs, needed):
    """The verdict of a criterion whose `needed` conditions lack seeds, else `None`."""
    short = [
        f"{CONDITIONS[key]} has {len(runs.get(key, []))}"
        for key in needed
        if len(runs.get(key, [])) != SEEDS
    ]
    if short:
        return (
            f"**Not decidable**: every condition needs {SEEDS} seeds, "
            f"but {'; '.join(short)}."
        )


def outcome(met):
    if met:
        return "**Met.**"
    return "**Not met**: negative or inconclusive, read the per-seed results."


def verdict(runs):
    """The text of the verdict on the success criterion."""
    needed = ("rlm_b25", "rlm_b0", "random_b25")
    if (text := undecided(runs, needed)) is not None:
        return text
    lm, zero, random = (mean(r["test_accuracy"] for r in runs[key]) for key in needed)
    # `evaluate` returns the accuracy in float32 (error about 1e-8), so a gap of exactly
    # 0.10 is only within 1e-6 of it; two true gaps differ by at least 1e-3 / 3.
    met = round(lm - zero, 6) >= MARGIN and round(lm - random, 6) > 0
    return (
        f"{outcome(met)}\n\n"
        f"- Budget 25 minus budget 0: {lm - zero:+.3f} (needs ≥ +{MARGIN:.2f})\n"
        f"- Budget 25 minus random search 25: {lm - random:+.3f} (needs > 0)"
    )


def size_table(runs):
    """The layer widths and parameters, start and kept, of each run that records them."""
    rows = [
        [
            CONDITIONS[key],
            f"s{r['seed']}",
            ", ".join(map(str, r["layer_widths"])),
            f"{r['start_parameters']} → {r['parameters']}",
        ]
        for key, group in runs.items()
        for r in group
        if "parameters" in r
    ]
    header = ["Condition", "Seed", "Layer widths", "Parameters (start → kept)"]
    return table(header, rows) if rows else None


def growth_verdict(
    runs,
    keys=("rlm_h1_b25", "random_h1_b25"),
    labels=("Budget 25", "random search 25"),
):
    """The text of the verdict on a growth criterion: the LM and random search `keys`,
    backprop on the 1-hidden-unit start."""
    needed = (*keys, "backprop_h1")
    if (text := undecided(runs, needed)) is not None:
        return text
    lm, random, backprop = (mean(r["test_accuracy"] for r in runs[key]) for key in needed)
    grew = sum(r["parameters"] > r["start_parameters"] for r in runs[keys[0]])
    met = grew >= GREW and round(lm - backprop, 6) >= MARGIN and round(lm - random, 6) > 0
    return (
        f"{outcome(met)}\n\n"
        f"- Grew in {grew} of {SEEDS} seeds (needs ≥ {GREW})\n"
        f"- {labels[0]} minus backprop: {lm - backprop:+.3f} (needs ≥ +{MARGIN:.2f})\n"
        f"- {labels[0]} minus {labels[1]}: {lm - random:+.3f} (needs > 0)"
    )


def growth_sections(runs):
    """The sections of the growth runs, or nothing when there are none."""
    sections = []
    if (sizes := size_table(runs)) is not None:
        sections.append(f"## Network size\n\n{sizes}")
    if any("_h1" in key for key in runs):
        criterion = f"Criterion: {GROWTH_CRITERION}."
        sections.append(f"## Growth verdict\n\n{criterion}\n\n{growth_verdict(runs)}")
    return "".join(f"{section}\n\n" for section in sections)


def proposal_means(group):
    """The mean test accuracy after each proposal, over the runs of a condition."""
    return [
        mean(r["proposals"][i]["test_accuracy"] for r in group) for i in range(PROPOSALS)
    ]


def iterating_verdict(runs):
    """The text of the verdict on criterion A."""
    needed = ("rlm_k6_b25", "random_k6_b25")
    if (text := undecided(runs, needed)) is not None:
        return text
    group = runs["rlm_k6_b25"]
    first = mean(r["proposals"][0]["test_accuracy"] for r in group)
    last, random = (mean(r["test_accuracy"] for r in runs[key]) for key in needed)
    met = round(last - first, 6) >= MARGIN and round(last - random, 6) >= MARGIN
    lines = [
        f"- Proposal {PROPOSALS} minus proposal 1: {last - first:+.3f} "
        f"(needs ≥ +{MARGIN:.2f})",
        f"- Proposal {PROPOSALS} minus random search: {last - random:+.3f} "
        f"(needs ≥ +{MARGIN:.2f})",
    ]
    if undecided(runs, ("backprop",)) is None:
        backprop = mean(r["test_accuracy"] for r in runs["backprop"])
        lines.append(
            f"- Backprop minus proposal {PROPOSALS}: {backprop - last:+.3f} "
            "(reported, no threshold)"
        )
    return f"{outcome(met)}\n\n" + "\n".join(lines)


def solving_verdict(runs):
    """The text of the verdict on criterion B, and whether its mean reaches `SOLVED`."""
    key = "rlm_h1_k6_b25"
    text = growth_verdict(
        runs, (key, "random_h1_k6_b25"), (f"Proposal {PROPOSALS}", "random search")
    )
    if undecided(runs, (key,)) is not None:
        return text
    lm = mean(r["test_accuracy"] for r in runs[key])
    reach = "at least" if round(lm, 6) >= SOLVED else "below"
    return (
        f"{text}\n\n"
        f"Reported apart, with no verdict: the mean is {lm:.3f}, {reach} {SOLVED:.2f}."
    )


def proposal_sections(runs):
    """The section of the runs with several proposals, or nothing when there are none."""
    if not any(key in runs for keys in STARTS.values() for key in keys[:-1]):
        return ""
    rows = [
        [CONDITIONS[key], *(f"{m:.3f}" for m in proposal_means(runs[key]))]
        for keys in STARTS.values()
        for key in keys[:-1]
        if key in runs
    ]
    header = ["Condition", *(str(n) for n in range(1, PROPOSALS + 1))]
    return f"""## Proposals

Mean test accuracy after each proposal, over the seeds of the condition.

{table(header, rows)}

![Test accuracy by number of proposals](proposals.png)

### Criterion A: iterating, from the default start

Criterion: {ITERATING_CRITERION}.

{iterating_verdict(runs)}

### Criterion B: growing, from the 1-hidden-unit start

Criterion: {SOLVING_CRITERION}.

{solving_verdict(runs)}

"""


def es_section(runs):
    """The LM minus the (1+1)-ES of the same evaluations and start, or nothing."""
    rows = []
    for key in runs:
        es = "es" + key.removeprefix("rlm")
        if key.startswith("rlm") and es in runs:
            lm, other = (mean(r["test_accuracy"] for r in runs[k]) for k in (key, es))
            tag = CONDITIONS[key].removeprefix("LM, ")
            rows.append([tag, f"{lm:.3f}", f"{other:.3f}", f"{lm - other:+.3f}"])
    if not rows:
        return ""
    header = ["Condition", "LM", "(1+1)-ES", "LM minus ES"]
    return f"""## Against the (1+1)-ES

A declared extra, added after every criterion was fixed, with no threshold: the mean test
accuracy of each LM condition next to the (1+1)-ES with the same evaluations and start.

{table(header, rows)}

"""


def chance(lm, seeds):
    """How often as many draws from `seeds` as there are LM runs average at least as much."""
    draws = np.random.default_rng(0).choice(seeds, (100_000, len(lm))).mean(axis=1)
    return float((draws >= mean(lm) - 1e-6).mean())


def many_seeds_section(runs, many):
    """Each LM condition next to hundreds of seeds of the baselines, or nothing."""
    rows = []
    for key, group in runs.items():
        tag = key.removeprefix("rlm")
        for strategy, label in STRATEGIES.items() if key.startswith("rlm") else ():
            if (curves := many.get("fixed", {}).get(f"{strategy}{tag}")) is None:
                continue
            lm = [r["test_accuracy"] for r in group]
            seeds = [curve[-1] for curve in curves]
            low, high = np.percentile(seeds, [10, 90])
            solved = np.mean(np.array(seeds) >= REPLICATION_SOLVED)
            rows.append(
                [
                    CONDITIONS[key].removeprefix("LM, "),
                    f"{mean(lm):.3f}",
                    label,
                    mean_std(seeds),
                    f"{low:.3f} to {high:.3f}",
                    f"{solved:.0%}",
                    "< 1%" if (luck := chance(lm, seeds)) < 0.01 else f"{luck:.0%}",
                ]
            )
    if not rows:
        return ""
    header = ["Condition", "LM", "Baseline", "Mean ± std", "10% to 90% of the seeds"]
    header += [f"Reach {REPLICATION_SOLVED:.2f}", "As good as the LM by luck"]
    return f"""## Against hundreds of seeds

`many_seeds.py` runs the baselines again on 300 seeds each, on the same data, and adds
some stronger ones. A declared extra, added after every LM run above: the verdicts still
compare with the 3 committed seeds. The last column is how often as many seeds of the
baseline as there are LM runs, drawn at random, average at least as much as the LM.

{table(header, rows)}

"""


def replication_verdict(runs, many):
    """The text of the verdict on the replication, on new data."""
    group = runs.get(REPLICATION, [])
    if tuple(r["seed"] for r in group) != REPLICATION_SEEDS:
        needed = ", ".join(map(str, REPLICATION_SEEDS))
        return f"**Not decidable**: it needs the seeds {needed}, and has {len(group)}."
    # The run of a provider that broke says nothing about the method.
    if broken := [str(r["seed"]) for r in group if r["failed_calls"]]:
        return (
            f"**Not decidable**: language model calls failed for good in seed "
            f"{', '.join(broken)}, to exclude and start again."
        )
    solved = sum(round(r["test_accuracy"], 6) >= REPLICATION_SOLVED for r in group)
    rates = {
        key: np.mean([curve[-1] >= REPLICATION_SOLVED for curve in curves])
        for key, curves in many["new_data"].items()
    }
    key = max(rates, key=rates.get)
    rate, count = rates[key], len(group)
    luck = sum(
        math.comb(count, k) * rate**k * (1 - rate) ** (count - k)
        for k in range(solved, count + 1)
    )
    share = "less than 0.1%" if luck < 0.001 else f"{luck:.1%}"
    return (
        f"{outcome(solved >= REPLICATION_NEEDED)}\n\n"
        f"- Solved: {solved} of {count} (needs ≥ {REPLICATION_NEEDED})\n"
        f"- {STRATEGIES[key.split('_')[0]]}, the search without LM that does it most "
        f"often, solves {rate:.1%} of {len(many['new_data'][key])} seeds. At that rate it "
        f"would solve {count} runs at least as often in {share} of the cases."
    )


def replication_section(runs, many):
    if not many.get("new_data"):
        return ""
    return f"""## Replication of the growth, on new data

Criterion: {REPLICATION_CRITERION}.

{replication_verdict(runs, many)}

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
    """The snippets containing a word of `FLAGGED`, for each trajectory, or for each
    proposal of a file that holds one trajectory per proposal."""
    parts = []
    for path in sorted(trajectories):
        loaded = json.loads(path.read_text())
        if loaded and isinstance(loaded[0], list):
            named = [(f"{path.stem}, proposal {n}", t) for n, t in enumerate(loaded, 1)]
        else:
            named = [(path.stem, loaded)]
        for title, trajectory in named:
            codes = list(snippets(trajectory))
            found = [(code, [w for w in FLAGGED if w in code.lower()]) for code in codes]
            flagged = [
                (n, code, words) for n, (code, words) in enumerate(found, 1) if words
            ]
            parts.append(
                f"### {title}\n\nSnippets run: {len(codes)}. Flagged: {len(flagged)}."
            )
            for n, code, words in flagged:
                matches = ", ".join(f"`{word}`" for word in words)
                parts.append(f"Snippet {n} contains {matches}:\n\n```text\n{code}\n```")
    return "\n\n".join(parts) or "No trajectory."


def summary(runs, trajectories, many):
    flagged = ", ".join(f"`{word}`" for word in FLAGGED)
    return f"""# Weight space programming results

## Test accuracy

{accuracy_table(runs)}

The standard deviation is the sample one (ddof = 1).

![Test accuracy by condition](accuracy.png)

## Cost per LM run

{cost_table(runs)}

![Cost per LM run](cost.png)

## Verdict

Criterion: {CRITERION}.

{verdict(runs)}

{growth_sections(runs)}{proposal_sections(runs)}{es_section(runs)}{
        many_seeds_section(runs, many)
    }{replication_section(runs, many)}## Snippets flagged for manual review

Snippets that contain {flagged}, in any case.

{review_section(trajectories)}
"""


def new_axes(title, ylabel, width):
    """Axes `width` inches wide, so that the tick labels of many bars do not overlap."""
    fig, ax = plt.subplots(figsize=(max(10, width), 4.5))
    ax.set(title=title, ylabel=ylabel)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy(runs, path):
    """The mean of each condition as a bar, and each seed as a point."""
    fig, ax = new_axes("Test accuracy by condition", "Test accuracy", 1.5 * len(runs))
    for x, (key, group) in enumerate(runs.items()):
        color = COLORS[key.split("_")[0]]
        values = [r["test_accuracy"] for r in group]
        ax.bar(x, mean(values), width=0.5, color=color, alpha=0.35)
        spread = [x + 0.12 * (i - (len(values) - 1) / 2) for i in range(len(values))]
        ax.scatter(spread, values, s=60, color=color, edgecolor="white", zorder=3)
    ax.set_xticks(
        range(len(runs)),
        [
            CONDITIONS[key].replace(", ", "\n").replace("search", "\nsearch")
            for key in runs
        ],
    )
    ax.set_ylim(0, 1)
    save(fig, path)


def plot_cost(runs, path):
    lm_runs = [
        (CONDITIONS[key].removeprefix("LM, "), r)
        for key, group in runs.items()
        if key.startswith("rlm")
        for r in group
    ]
    fig, ax = new_axes("Cost per LM run", "Cost (USD)", 0.8 * len(lm_runs))
    ax.bar(
        range(len(lm_runs)),
        [r["cost"] for _, r in lm_runs],
        width=0.5,
        color=COLORS["rlm"],
    )
    labels = [f"{tag} s{r['seed']}" for tag, r in lm_runs]
    ax.set_xticks(range(len(lm_runs)), labels, rotation=45, ha="right")
    ax.set_ylim(bottom=0)
    save(fig, path)


def plot_proposals(runs, path, many):
    """The test accuracy after each proposal, one panel per start: the mean of the LM and
    of each search as lines, each run of the LM faint, and backprop as a flat line. The
    searches are the means of the many seeds, where there are any."""
    fig, axes = plt.subplots(1, len(STARTS), figsize=(10, 4.5), sharey=True)
    steps = range(1, PROPOSALS + 1)
    for ax, (start, keys) in zip(axes, STARTS.items()):
        ax.set(title=f"{start} at the start", xlabel="Proposals")
        ax.grid(color="#e5e5e5")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for key in keys[:-1]:
            color = COLORS[key.split("_")[0]]
            if key in many.get("fixed", {}):
                means = np.mean(many["fixed"][key], axis=0)
            elif key in runs:
                means = proposal_means(runs[key])
                for run in runs[key]:
                    seed = [p["test_accuracy"] for p in run["proposals"]]
                    ax.plot(steps, seed, color=color, alpha=0.25)
            else:
                continue
            ax.plot(steps, means, color=color, marker="o", linewidth=2)
        if keys[-1] in runs:
            level = mean(r["test_accuracy"] for r in runs[keys[-1]])
            ax.axhline(level, color=COLORS["backprop"], linestyle="--", linewidth=2)
        ax.set_xticks(steps)
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_ylim(0, 1)
    labels = {
        "rlm": "LM",
        "random": "Random search",
        "es": "(1+1)-ES",
        "add": STRATEGIES["add"],
        "backprop": "Backprop",
    }
    handles = [
        plt.Line2D([], [], color=COLORS[family], linewidth=2, label=label)
        for family, label in labels.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, path)


def answer_gap(network, points):
    """The logit of "b" minus the logit of "a" at each point, for a network with one
    hidden layer of ReLU units: it answers "b" where the gap is positive."""
    kernel, bias, out_kernel, out_bias = (
        np.reshape(record["values"], record["shape"]) for record in network["weights"]
    )
    logits = np.maximum(points @ kernel + bias, 0) @ out_kernel + out_bias
    return logits[:, 1] - logits[:, 0]


def points_by_ring():
    """The test points, and whether each one is of ring "b"."""
    x, y = task.make_data()[2]
    points = np.array([[p.x0, p.x1] for p in x])
    return points, np.array([p.label == "b" for p in y])


def plot_polygons(run, networks, path):
    """The border between the two answers of each new network of a run, on the test points."""
    kept = [
        (number, network)
        for number, network in enumerate(networks, 1)
        if number == 1 or network != networks[number - 2]
    ]
    points, is_b = points_by_ring()
    axis = np.linspace(-3, 3, 601)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    fig, axes = plt.subplots(1, len(kept), figsize=(10, 4), sharey=True)
    for ax, (number, network) in zip(axes, kept):
        gap = answer_gap(network, grid).reshape(len(axis), -1)
        color = COLORS["rlm"]
        ax.contourf(axis, axis, gap, levels=[-np.inf, 0], colors=[color], alpha=0.12)
        ax.scatter(*points[~is_b].T, s=7, color="#333333", linewidth=0)
        ax.scatter(*points[is_b].T, s=7, color="#8c8c8c", linewidth=0)
        ax.contour(axis, axis, gap, levels=[0], colors=[color], linewidths=2)
        proposal = run["proposals"][number - 1]
        ax.set_title(
            f"Proposal {number}: {proposal['layer_widths'][0]} hidden units\n"
            f"test accuracy {proposal['test_accuracy']:.3f}"
        )
        ax.set(aspect="equal", xticks=range(-2, 3, 2), yticks=range(-2, 3, 2))
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    handles = [
        plt.Line2D([], [], color=COLORS["rlm"], linewidth=2, label="Border the LM wrote"),
        plt.Line2D([], [], color="#333333", marker="o", linestyle="", label='Ring "a"'),
        plt.Line2D([], [], color="#8c8c8c", marker="o", linestyle="", label='Ring "b"'),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, path)


def main(results=RESULTS):
    runs = load_runs(results)
    if not runs:
        raise SystemExit(f"No result file in {results}.")
    many = results / "many_seeds.json"
    many = json.loads(many.read_text()) if many.exists() else {}
    plot_accuracy(runs, results / "accuracy.png")
    plot_cost(runs, results / "cost.png")
    if any(key in runs for keys in STARTS.values() for key in keys[:-1]):
        plot_proposals(runs, results / "proposals.png", many)
    networks = results / "networks" / f"{GROWING}.json"
    if networks.exists():
        run = json.loads((results / f"{GROWING}.json").read_text())
        plot_polygons(run, json.loads(networks.read_text()), results / "polygons.png")
    path = results / "summary.md"
    path.write_text(summary(runs, (results / "trajectories").glob("*.json"), many))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
