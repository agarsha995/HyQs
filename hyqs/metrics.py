"""Summary numbers for one simulation run.

* mean_fidelity        average expected fidelity over all jobs
* mean_wait, p95_wait, max_wait   waiting time before a job starts (seconds)
* mean_turnaround      waiting + running (seconds)
* makespan             time from 0 until the last job finishes (seconds)
* job_share            fraction of jobs per QPU
* load_cv              coefficient of variation of jobs per QPU
                       (standard deviation / mean). 0 means perfectly even.
                       The paper uses the same measure for load balance.
* utilisation          fraction of the makespan each QPU was busy
* energy_kwh           busy energy + idle energy of all QPUs over the makespan
"""

from __future__ import annotations

import statistics

from hyqs.simulator import SimulationResult


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    low = int(k)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def summarize(result: SimulationResult) -> dict:
    records = result.records
    if not records:
        raise ValueError("no jobs were simulated")

    waits = [r.wait_time for r in records]
    makespan = max(r.end_time for r in records)

    counts = {q.name: 0 for q in result.qpus}
    for r in records:
        counts[r.qpu] += 1
    n = len(records)
    count_values = list(counts.values())
    mean_count = statistics.mean(count_values)
    load_cv = statistics.pstdev(count_values) / mean_count if mean_count > 0 else 0.0

    energy_j = 0.0
    for q in result.qpus:
        idle = max(0.0, makespan - q.busy_time)
        energy_j += q.power_busy_w * q.busy_time + q.power_idle_w * idle

    return {
        "policy": result.policy,
        "jobs": n,
        "mean_fidelity": statistics.mean(r.fidelity for r in records),
        "mean_wait": statistics.mean(waits),
        "p95_wait": _percentile(waits, 0.95),
        "max_wait": max(waits),
        "mean_turnaround": statistics.mean(r.turnaround_time for r in records),
        "makespan": makespan,
        "job_share": {name: c / n for name, c in counts.items()},
        "load_cv": load_cv,
        "utilisation": {q.name: q.busy_time / makespan for q in result.qpus},
        "energy_kwh": energy_j / 3.6e6,
    }
