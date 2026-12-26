"""Make the result figures and the matched-fidelity table.

Run after experiments/run_experiment.py:

    python3 experiments/plot_results.py

Reads   results/summary.csv and results/raw.csv
Writes  docs/figures/tradeoff_mean_wait.png
        docs/figures/tradeoff_p95_wait.png
        docs/results_matched.md

The figures show the trade-off between result quality (mean fidelity, up is
better) and waiting time (left is better) for both weighted rules. Each dot
on a curve is one value of w, averaged over all seeds.

The matched-fidelity table answers: "if both rules reach the same mean
fidelity, how long do jobs wait?" For each seed, the waiting time at a target
fidelity is read off each rule's curve by linear interpolation between the
two neighbouring values of w, then averaged over seeds.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Colours: categorical slots 1 and 2 of a colourblind-checked palette,
# grey for the two reference policies. Identity never relies on colour alone:
# the rules also differ in marker shape and are named in the legend.
PAPER = dict(color="#257de0", marker="o", label="Paper rule (job share)")
WAIT = dict(color="#f47230", marker="s", label="Wait-aware rule (this project)")
GREY = "#666666"
TEXT = "#191919"


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def curve(rows: list[dict], family: str, rate: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    pts = sorted(
        (float(r["w"]), float(r[f"{metric}_mean"]), float(r["mean_fidelity_mean"]))
        for r in rows if r["family"] == family and r["rate"] == rate
    )
    return np.array([p[1] for p in pts]), np.array([p[2] for p in pts])


def point(rows: list[dict], family: str, rate: str, metric: str) -> tuple[float, float]:
    r = next(r for r in rows if r["family"] == family and r["rate"] == rate)
    return float(r[f"{metric}_mean"]), float(r["mean_fidelity_mean"])


def style_axes(ax) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT, labelsize=9)


def tradeoff_figure(summary: list[dict], metric: str, xlabel: str, path: Path,
                    note: str = "5 random workloads of 500 circuits") -> None:
    rates = sorted({r["rate"] for r in summary}, key=float)
    fig, axes = plt.subplots(1, len(rates), figsize=(4.2 * len(rates), 4.2), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, rate in zip(axes, rates):
        for family, spec in (("paper", PAPER), ("wait_aware", WAIT)):
            x, y = curve(summary, family, rate, metric)
            ax.plot(x, y, color=spec["color"], linewidth=2, marker=spec["marker"],
                    markersize=6, markeredgecolor="white", markeredgewidth=1.2,
                    label=spec["label"], zorder=3)

        x, y = point(summary, "round_robin", rate, metric)
        ax.scatter([x], [y], marker="D", s=50, color=GREY, edgecolor="white", linewidth=1.2, zorder=4)
        ax.annotate("Round-robin", (x, y), xytext=(6, -12), textcoords="offset points",
                    fontsize=8.5, color=TEXT)
        x, y = point(summary, "best_fidelity", rate, metric)
        ax.scatter([x], [y], marker="^", s=60, color=GREY, edgecolor="white", linewidth=1.2, zorder=4)
        ax.annotate("Best fidelity", (x, y), xytext=(-8, 8), textcoords="offset points",
                    fontsize=8.5, color=TEXT, ha="right")

        style_axes(ax)
        ax.set_title(f"{float(rate):g} jobs per second", fontsize=10.5, color=TEXT)
        ax.set_xlabel(xlabel, fontsize=9.5, color=TEXT)

    axes[0].set_ylabel("Mean expected fidelity", fontsize=9.5, color=TEXT)
    axes[0].text(0.03, 0.97, "better: up and left", transform=axes[0].transAxes,
                 fontsize=8.5, color="#666666", va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.02,
             f"Each marker is one weight w (0 to 1), averaged over {note}. "
             "Simulated with invented devices.",
             ha="center", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def matched_table(raw: list[dict], targets: list[float]) -> list[dict]:
    """Waiting time of both rules at the same fidelity, per rate and target."""
    by_run: dict[tuple, list[dict]] = defaultdict(list)
    for r in raw:
        if r["family"] in ("paper", "wait_aware"):
            by_run[(r["rate"], r["seed"], r["family"])].append(r)

    rates = sorted({r["rate"] for r in raw}, key=float)
    seeds = sorted({r["seed"] for r in raw}, key=int)
    table = []
    for rate in rates:
        for target in targets:
            values = {"paper": [], "wait_aware": []}
            for seed in seeds:
                found = {}
                for family in values:
                    pts = sorted((float(r["mean_fidelity"]), float(r["mean_wait"]), float(r["p95_wait"]))
                                 for r in by_run[(rate, seed, family)])
                    fid = [p[0] for p in pts]
                    if fid[0] <= target <= fid[-1]:
                        found[family] = (np.interp(target, fid, [p[1] for p in pts]),
                                         np.interp(target, fid, [p[2] for p in pts]))
                if len(found) == 2:  # only compare seeds where both rules reach the target
                    for family in values:
                        values[family].append(found[family])
            if not values["paper"]:
                continue
            n = len(values["paper"])
            lower = sum(w[0] < p[0] for p, w in zip(values["paper"], values["wait_aware"]))
            table.append({
                "rate": float(rate), "fidelity": target, "seeds": n,
                "paper_mean": np.mean([v[0] for v in values["paper"]]),
                "paper_p95": np.mean([v[1] for v in values["paper"]]),
                "wait_mean": np.mean([v[0] for v in values["wait_aware"]]),
                "wait_p95": np.mean([v[1] for v in values["wait_aware"]]),
                "lower_in": lower,
            })
    return table


def write_table(table: list[dict], path: Path) -> None:
    lines = [
        "# Waiting time at matched fidelity",
        "",
        "Generated by `experiments/plot_results.py`. For each random workload, the waiting time",
        "at the target fidelity is interpolated on each rule's curve, then averaged over the",
        "workloads where both rules reach that fidelity.",
        "",
        "| Rate (jobs/s) | Fidelity | Paper: mean wait | Paper: 95% wait | Wait-aware: mean wait "
        "| Wait-aware: 95% wait | Wait-aware lower in |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in table:
        lines.append(
            f"| {t['rate']:g} | {t['fidelity']:.2f} | {t['paper_mean']:.2f} s | {t['paper_p95']:.2f} s "
            f"| {t['wait_mean']:.2f} s | {t['wait_p95']:.2f} s | {t['lower_in']} of {t['seeds']} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--docs", default=str(ROOT / "docs"))
    p.add_argument("--targets", type=float, nargs="+", default=[0.36, 0.37, 0.38, 0.39, 0.40])
    p.add_argument("--tag", default="", help="suffix for output names, e.g. 'benchmark'")
    p.add_argument("--note", default="5 random workloads of 500 circuits",
                   help="workload description for the figure footnote")
    args = p.parse_args()

    results, docs = Path(args.results), Path(args.docs)
    summary = read_csv(results / "summary.csv")
    raw = read_csv(results / "raw.csv")

    tag = f"_{args.tag}" if args.tag else ""
    tradeoff_figure(summary, "mean_wait", "Mean waiting time (s, log scale)",
                    docs / "figures" / f"tradeoff_mean_wait{tag}.png", args.note)
    tradeoff_figure(summary, "p95_wait", "95th-percentile waiting time (s, log scale)",
                    docs / "figures" / f"tradeoff_p95_wait{tag}.png", args.note)
    table = matched_table(raw, args.targets)
    write_table(table, docs / f"results_matched{tag}.md")

    print(f"figures written to {docs / 'figures'}/")
    print(f"table written to {docs / f'results_matched{tag}.md'}")


if __name__ == "__main__":
    main()
