"""Run many simulations and collect the results.

An experiment is a grid:

    arrival rates  x  seeds  x  policies (with their weights w)

For every combination we generate the workload (same seed -> same jobs for
every policy), simulate it, and store one row of metrics. Repeating each
setting with several seeds shows whether a difference between policies is
real or just luck of one random workload.

`aggregate` then averages the rows over the seeds and adds the standard
deviation, so results can be reported as mean +- std.
"""

from __future__ import annotations

import csv
import statistics
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from hyqs.metrics import summarize
from hyqs.resources import QPU
from hyqs.schedulers import BestFidelity, PaperWeighted, Policy, RoundRobin, WaitAware
from hyqs.simulator import simulate
from hyqs.workload import WorkloadConfig, generate_quantum_jobs

# Metrics that are averaged over seeds
NUMERIC_METRICS = [
    "mean_fidelity", "mean_wait", "p95_wait", "max_wait",
    "mean_turnaround", "makespan", "load_cv", "energy_kwh",
]


def build_policies(
    qpu_names: list[str], weights: list[float], time_scale: float
) -> list[tuple[str, float | None, Policy]]:
    """All policies of the experiment as (family, w, policy)."""
    policies: list[tuple[str, float | None, Policy]] = [
        ("round_robin", None, RoundRobin(qpu_names)),
        ("best_fidelity", None, BestFidelity()),
    ]
    for w in weights:
        policies.append(("paper", w, PaperWeighted(w)))
    for w in weights:
        policies.append(("wait_aware", w, WaitAware(w, time_scale=time_scale)))
    return policies


def run_grid(
    qpus: list[QPU],
    base_workload: WorkloadConfig,
    rates: list[float],
    seeds: list[int],
    weights: list[float],
    time_scale: float = 5.0,
    progress: bool = False,
    make_jobs: Callable[[float, int], list] | None = None,
) -> list[dict]:
    """Simulate every (rate, seed, policy) combination. Returns one row per run.

    make_jobs(rate, seed): optional, builds the workload. By default the
    random generator is used with `base_workload` at the given rate.
    """
    names = [q.name for q in qpus]
    rows = []
    if make_jobs is None:
        def make_jobs(rate: float, seed: int) -> list:
            return generate_quantum_jobs(replace(base_workload, arrival_rate=rate), seed=seed)
    for rate in rates:
        for seed in seeds:
            jobs = make_jobs(rate, seed)
            for family, w, policy in build_policies(names, weights, time_scale):
                s = summarize(simulate(jobs, qpus, policy))
                row = {"family": family, "w": w, "rate": rate, "seed": seed}
                row.update({m: s[m] for m in NUMERIC_METRICS})
                for name in names:
                    row[f"share_{name}"] = s["job_share"][name]
                    row[f"util_{name}"] = s["utilisation"][name]
                rows.append(row)
            if progress:
                print(f"  rate={rate} seed={seed} done")
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    """Average rows over seeds: one row per (family, w, rate) with mean and std."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["family"], r["w"], r["rate"]), []).append(r)

    value_keys = [k for k in rows[0] if k not in ("family", "w", "rate", "seed")] if rows else []
    out = []
    for (family, w, rate), group in groups.items():
        agg = {"family": family, "w": w, "rate": rate, "seeds": len(group)}
        for k in value_keys:
            values = [g[k] for g in group]
            agg[f"{k}_mean"] = statistics.mean(values)
            agg[f"{k}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        out.append(agg)
    return out


def write_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("nothing to write")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})
