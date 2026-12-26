"""Run the multi-QPU scheduling experiment and save the results as CSV.

Example (the default settings):

    python3 experiments/run_experiment.py

Smaller, quicker run:

    python3 experiments/run_experiment.py --jobs 200 --seeds 3 --rates 3.0

With real benchmark circuits built and transpiled by Qiskit (needs qiskit):

    python3 experiments/run_experiment.py --workload benchmark --output results_benchmark

Outputs (in --output, default results/):
    raw.csv        one row per (rate, seed, policy)
    summary.csv    averaged over seeds: mean and std per (policy, w, rate)
    settings.json  the exact settings, so the run can be repeated
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # lets the script run even without `pip install -e .`

from hyqs.config import load_system  # noqa: E402
from hyqs.experiment import aggregate, run_grid, write_csv  # noqa: E402
from hyqs.resources import ResourceKind  # noqa: E402
from hyqs.workload import WorkloadConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs" / "three_qpus.yaml"))
    p.add_argument("--jobs", type=int, default=500, help="jobs per workload")
    p.add_argument("--rates", type=float, nargs="+", default=[2.5, 3.0, 3.5],
                   help="arrival rates in jobs per second")
    p.add_argument("--seeds", type=int, default=5, help="number of random workloads per rate")
    p.add_argument("--weights", type=float, nargs="+",
                   default=[round(0.1 * i, 1) for i in range(10)] + [0.95, 0.97, 0.99, 1.0],
                   help="values of w for the weighted policies (finer near 1, where the "
                        "trade-off changes fastest)")
    p.add_argument("--time-scale", type=float, default=5.0,
                   help="seconds of delay that weigh as much as fidelity 1.0 (wait-aware rule)")
    p.add_argument("--workload", choices=["random", "benchmark"], default="random",
                   help="random gate counts, or Qiskit benchmark circuits transpiled per QPU")
    p.add_argument("--output", default=str(ROOT / "results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    qpus = load_system(args.config).of_kind(ResourceKind.QPU)
    workload = WorkloadConfig(num_jobs=args.jobs)
    seeds = list(range(args.seeds))

    n_policies = 2 + 2 * len(args.weights)
    print(f"QPUs: {[q.name for q in qpus]}")
    print(f"{len(args.rates)} rates x {len(seeds)} seeds x {n_policies} policies "
          f"= {len(args.rates) * len(seeds) * n_policies} simulations of {args.jobs} jobs")

    make_jobs = None
    if args.workload == "benchmark":
        from hyqs.quantum.benchmarks import (BenchmarkWorkloadConfig, CompileCache,
                                             generate_benchmark_jobs)
        cache = CompileCache(qpus)  # each circuit is transpiled once per QPU and reused

        def make_jobs(rate: float, seed: int) -> list:
            config = BenchmarkWorkloadConfig(num_jobs=args.jobs, arrival_rate=rate)
            return generate_benchmark_jobs(config, qpus, seed=seed, cache=cache)

    start = time.perf_counter()
    rows = run_grid(qpus, workload, args.rates, seeds, args.weights,
                    time_scale=args.time_scale, progress=True, make_jobs=make_jobs)
    summary = aggregate(rows)

    out = Path(args.output)
    write_csv(rows, out / "raw.csv")
    write_csv(summary, out / "summary.csv")
    settings = vars(args) | {"seed_values": seeds, "workload": workload.__dict__}
    (out / "settings.json").write_text(json.dumps(settings, indent=2, default=str))

    print(f"done in {time.perf_counter() - start:.1f} s")
    print(f"results written to {out}/")


if __name__ == "__main__":
    main()
