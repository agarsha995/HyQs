"""Experiment 2: run each circuit on a QPU or simulate it on a GPU?

    python3 experiments/run_hybrid.py

Needs Qiskit and the CPU calibration (experiments/calibrate_simulator.py).

System: configs/hybrid_system.yaml (QPUs with 20, 26, 27 and 54 qubits and
one GPU node that can simulate up to 33 qubits).
Workload: Qiskit benchmark circuits with 4 to 50 qubits, transpiled per QPU.
Above 33 qubits only shallow families (GHZ, VQE, QAOA) are used.

Policies: qpu_first, simulator_first, adaptive(w) for several w, and one
adaptive variant with an energy term.
Because the GPU speed is partly an assumption, every setting is repeated
for several assumed GPU speed-ups (default 10x, 20x, 50x).

Writes
    results_hybrid/raw.csv, summary.csv, settings.json
    docs/figures/hybrid_tradeoff.png       fidelity vs waiting time
    docs/figures/hybrid_placement.png      where the adaptive rule sends circuits, by size
    docs/results_hybrid.md                 summary table
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

from hyqs.config import load_system  # noqa: E402
from hyqs.engine import Engine  # noqa: E402
from hyqs.experiment import aggregate, write_csv  # noqa: E402
from hyqs.metrics import summarize  # noqa: E402
from hyqs.models import load_cpu_calibration  # noqa: E402
from hyqs.quantum.benchmarks import (  # noqa: E402
    BenchmarkWorkloadConfig, CompileCache, generate_benchmark_jobs,
)
from hyqs.resources import GPUNode, ResourceKind  # noqa: E402
from hyqs.runtimes import default_fidelity, make_runtime_fn  # noqa: E402
from hyqs.schedulers import HybridDispatch  # noqa: E402

METRICS = ["mean_fidelity", "mean_wait", "p95_wait", "makespan", "energy_kwh"]
ORANGE, BLUE, GREY, TEXT = "#f47230", "#257de0", "#666666", "#191919"


def build_policies(cpu, weights, energy_weight):
    policies = [("qpu_first", None, HybridDispatch("qpu_first", cpu)),
                ("simulator_first", None, HybridDispatch("simulator_first", cpu))]
    policies += [("adaptive", w, HybridDispatch("adaptive", cpu, w=w)) for w in weights]
    policies.append(("adaptive_energy", 0.5, HybridDispatch("adaptive", cpu, w=0.5, energy_weight=energy_weight)))
    return policies


def with_speedup(resources, speedup):
    return [replace(r, sim_speedup=speedup) if isinstance(r, GPUNode) else r for r in resources]


def run(args):
    cpu = load_cpu_calibration(args.calibration)
    base = list(load_system(args.config))
    qpus = [r for r in base if r.kind is ResourceKind.QPU]
    cache = CompileCache(qpus)
    workload = BenchmarkWorkloadConfig(num_jobs=args.jobs, sizes=tuple(range(4, args.max_qubits + 1, 2)))
    rows, placements = [], defaultdict(lambda: defaultdict(int))
    for speedup in args.speedups:
        resources = with_speedup(base, speedup)
        runtime_fn = make_runtime_fn(cpu)
        for rate in args.rates:
            for seed in range(args.seeds):
                jobs = generate_benchmark_jobs(replace(workload, arrival_rate=rate), qpus, seed=seed, cache=cache)
                size_of = {j.job_id: j.circuit.num_qubits for j in jobs}
                for family, w, policy in build_policies(cpu, args.weights, args.energy_weight):
                    result = Engine(resources, policy, runtime_fn, default_fidelity).run(jobs)
                    s = summarize(result)
                    row = {"family": family, "w": w, "speedup": speedup, "rate": rate, "seed": seed}
                    row.update({m: s[m] for m in METRICS})
                    for name, share in s["job_share"].items():
                        row[f"share_{name}"] = share
                    rows.append(row)
                    if family == "adaptive" and w == 0.5 and speedup == 20.0 and rate == args.rates[0]:
                        for rec in result.records:
                            placements[size_of[rec.job_id]][rec.qpu] += 1
            print(f"  speedup={speedup:g}x rate={rate} done")
    return rows, placements, [r.name for r in base]


def aggregate_hybrid(rows):
    """Average over seeds per (family, w, speedup, rate)."""
    regrouped = [dict(r, rate=f"{r['rate']}|{r['speedup']}") for r in rows]
    out = []
    for a in aggregate([{k: v for k, v in r.items() if k != "speedup"} for r in regrouped]):
        rate, speedup = a["rate"].split("|")
        a["rate"], a["speedup"] = float(rate), float(speedup)
        out.append(a)
    return out


def plot_tradeoff(summary, rate, path):
    speedups = sorted({s["speedup"] for s in summary})
    fig, axes = plt.subplots(1, len(speedups), figsize=(4.3 * len(speedups), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sp in zip(axes, speedups):
        sel = [s for s in summary if s["speedup"] == sp and s["rate"] == rate]
        # w = 1 ignores waiting completely and makes the same choices as
        # simulator-first, so it is shown as that point, not as part of the curve.
        curve = sorted((s["w"], s["mean_wait_mean"], s["mean_fidelity_mean"])
                       for s in sel if s["family"] == "adaptive" and s["w"] < 1.0)
        ax.plot([c[1] for c in curve], [c[2] for c in curve], "-s", color=ORANGE, linewidth=2, markersize=6,
                markeredgecolor="white", label="Adaptive rule (one marker per w)", zorder=3)
        for c in curve:
            if c[0] in (0.0, 0.5, 0.9):
                ax.annotate(f"w={c[0]:g}", (c[1], c[2]), xytext=(6, -3), textcoords="offset points",
                            fontsize=8, color=TEXT)
        for fam, marker, label in (("qpu_first", "o", "QPU-first"),
                                   ("simulator_first", "^", "Simulator-first (= adaptive w=1)"),
                                   ("adaptive_energy", "D", "Adaptive + energy (w=0.5)")):
            p = next(s for s in sel if s["family"] == fam)
            ax.scatter([p["mean_wait_mean"]], [p["mean_fidelity_mean"]], marker=marker, s=55,
                       color=BLUE if fam == "adaptive_energy" else GREY, edgecolor="white", linewidth=1.2, zorder=4)
            right = fam == "simulator_first"
            ax.annotate(label, (p["mean_wait_mean"], p["mean_fidelity_mean"]),
                        xytext=(-6, -14) if right else (6, 6), textcoords="offset points",
                        fontsize=8.5, color=TEXT, ha="right" if right else "left")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(True, color="#e6e6e6")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"GPU {sp:g}x faster than measured CPU", fontsize=10.5, color=TEXT)
        ax.set_xlabel("Mean waiting time (s, log scale)", color=TEXT)
    axes[0].set_ylabel("Mean result fidelity (simulation = 1)", color=TEXT)
    axes[0].text(0.03, 0.97, "better: up and left", transform=axes[0].transAxes, fontsize=8.5, color=GREY, va="top")
    fig.text(0.5, -0.03, f"{rate:g} circuits per second, 4 to 50 qubits, averaged over 5 workloads. "
             "QPUs invented; CPU speed measured with Qiskit Aer, GPU speed-up assumed.",
             ha="center", fontsize=8, color=GREY)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_placement(placements, names, path):
    sizes = sorted(placements)
    colors = {"gpu_node": ORANGE, "precise_20": "#257de0", "fast_26": "#8fc3f5",
              "balanced_27": "#1f4e8a", "large_54": "#999999"}
    labels = {"gpu_node": "GPU simulation"}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bottom = np.zeros(len(sizes))
    for name in ["gpu_node"] + [n for n in names if n != "gpu_node"]:
        counts = np.array([placements[s].get(name, 0) for s in sizes], dtype=float)
        totals = np.array([sum(placements[s].values()) for s in sizes], dtype=float)
        share = counts / np.maximum(totals, 1)
        ax.bar(sizes, share, bottom=bottom, width=1.6, color=colors.get(name, GREY),
               edgecolor="white", linewidth=1, label=labels.get(name, name))
        bottom += share
    ax.axvline(33.5, color=TEXT, linewidth=1, linestyle="--")
    ax.text(33.8, 1.02, "GPU memory limit (33 qubits)", fontsize=8.5, color=TEXT)
    ax.set_xlabel("Circuit size (qubits)", color=TEXT)
    ax.set_ylabel("Share of circuits", color=TEXT)
    ax.set_ylim(0, 1.08)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, ncol=6, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_title("Where the adaptive rule (w = 0.5, GPU 20x) sends circuits", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_table(summary, path):
    lines = ["# Experiment 2: QPU or GPU simulation", "",
             "Generated by `experiments/run_hybrid.py`. Means over 5 workloads.", "",
             "| GPU speed-up | Rate | Policy | Mean fidelity | Mean wait | 95% wait | Share simulated | Energy (kWh) |",
             "|---|---|---|---|---|---|---|---|"]
    order = {"qpu_first": 0, "simulator_first": 1, "adaptive": 2, "adaptive_energy": 3}
    for s in sorted(summary, key=lambda s: (s["speedup"], s["rate"], order[s["family"]], s["w"] or 0)):
        if s["family"] == "adaptive" and s["w"] not in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0):
            continue
        name = s["family"] if s["w"] is None else f"{s['family']} w={s['w']:g}"
        lines.append(f"| {s['speedup']:g}x | {s['rate']:g} | {name} | {s['mean_fidelity_mean']:.3f} "
                     f"| {s['mean_wait_mean']:.1f} s | {s['p95_wait_mean']:.1f} s "
                     f"| {s.get('share_gpu_node_mean', 0):.0%} | {s['energy_kwh_mean']:.1f} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs" / "hybrid_system.yaml"))
    p.add_argument("--calibration", default=str(ROOT / "configs" / "simulator_cpu_calibration.yaml"))
    p.add_argument("--jobs", type=int, default=500)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--rates", type=float, nargs="+", default=[3.0, 4.0])
    p.add_argument("--speedups", type=float, nargs="+", default=[10.0, 20.0, 50.0])
    p.add_argument("--weights", type=float, nargs="+", default=[round(0.1 * i, 1) for i in range(11)])
    p.add_argument("--energy-weight", type=float, default=1.0)
    p.add_argument("--max-qubits", type=int, default=50)
    p.add_argument("--output", default=str(ROOT / "results_hybrid"))
    p.add_argument("--docs", default=str(ROOT / "docs"))
    args = p.parse_args()

    start = time.perf_counter()
    rows, placements, names = run(args)
    summary = aggregate_hybrid(rows)
    out, docs = Path(args.output), Path(args.docs)
    write_csv(rows, out / "raw.csv")
    write_csv(summary, out / "summary.csv")
    (out / "settings.json").write_text(json.dumps(vars(args), indent=2))
    plot_tradeoff(summary, args.rates[0], docs / "figures" / "hybrid_tradeoff.png")
    plot_placement(placements, names, docs / "figures" / "hybrid_placement.png")
    write_table(summary, docs / "results_hybrid.md")
    print(f"done in {time.perf_counter() - start:.0f} s; results in {out}/, figures in {docs / 'figures'}/")


if __name__ == "__main__":
    main()
