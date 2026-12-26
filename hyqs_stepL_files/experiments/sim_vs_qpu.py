"""When is simulating a circuit on a GPU better than running it on a QPU?

    python3 experiments/sim_vs_qpu.py

Needs Qiskit (benchmark circuits) and the CPU calibration from
experiments/calibrate_simulator.py.

For QAOA and QFT circuits of growing size, it compares:
  * GPU simulation: runtime from the simulator model (measured CPU speed,
    assumed GPU speed-up), always exact (fidelity 1.0), only up to the
    largest statevector that fits in GPU memory
  * QPU: runtime and fidelity on the QPU with the best fidelity for that
    circuit, after transpiling for its layout, 1000 shots

Writes docs/figures/sim_vs_qpu.png and prints a table.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from hyqs.config import load_system  # noqa: E402
from hyqs.models import (  # noqa: E402
    can_simulate, estimate_fidelity, estimate_gpu_runtime, estimate_qpu_runtime, load_cpu_calibration,
)
from hyqs.quantum.benchmarks import build  # noqa: E402
from hyqs.quantum.qiskit_bridge import logical_spec, transpile_for  # noqa: E402
from hyqs.resources import ResourceKind  # noqa: E402

GPU_COLOR, QPU_COLOR, TEXT = "#f47230", "#257de0", "#191919"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs" / "hybrid_system.yaml"))
    p.add_argument("--calibration", default=str(ROOT / "configs" / "simulator_cpu_calibration.yaml"))
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--figure", default=str(ROOT / "docs" / "figures" / "sim_vs_qpu.png"))
    args = p.parse_args()

    pool = load_system(args.config)
    qpus = pool.of_kind(ResourceKind.QPU)
    gpu = pool.of_kind(ResourceKind.GPU)[0]
    cpu = load_cpu_calibration(args.calibration)
    largest_qpu = max(q.num_qubits for q in qpus)

    rows = []
    for family in ("qaoa", "qft"):
        for n in range(4, 33, 2):
            qc = build(family, n)
            logical = replace(logical_spec(qc), shots=args.shots)
            gpu_t = estimate_gpu_runtime(logical, gpu, cpu) if can_simulate(logical, gpu) else None
            qpu_t = qpu_f = qpu_name = None
            if n <= largest_qpu:
                best = None
                for q in qpus:
                    if q.can_run(n):
                        spec = replace(transpile_for(qc, q), shots=args.shots)
                        f = estimate_fidelity(spec, q)
                        if best is None or f > best[0]:
                            best = (f, estimate_qpu_runtime(spec, q), q.name)
                qpu_f, qpu_t, qpu_name = best
            rows.append((family, n, gpu_t, qpu_t, qpu_f, qpu_name))

    print(f"{'circuit':8s} {'qubits':>6s} {'GPU sim (s)':>12s} {'QPU (s)':>9s} {'QPU fidelity':>13s}  best QPU")
    for family, n, gpu_t, qpu_t, qpu_f, name in rows:
        g = f"{gpu_t:12.3f}" if gpu_t is not None else f"{'too large':>12s}"
        q = f"{qpu_t:9.3f} {qpu_f:13.3f}  {name}" if qpu_t is not None else f"{'-':>9s} {'-':>13s}  too large"
        print(f"{family:8s} {n:6d} {g} {q}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, family in zip(axes, ("qaoa", "qft")):
        data = [r for r in rows if r[0] == family]
        gx = [r[1] for r in data if r[2] is not None]
        ax.plot(gx, [r[2] for r in data if r[2] is not None], "-s", color=GPU_COLOR, linewidth=2,
                markersize=5, markeredgecolor="white", label="GPU simulation (exact)")
        qx = [r[1] for r in data if r[3] is not None]
        ax.plot(qx, [r[3] for r in data if r[3] is not None], "-o", color=QPU_COLOR, linewidth=2,
                markersize=5, markeredgecolor="white", label=f"Best-fidelity QPU ({args.shots} shots)")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, color="#e6e6e6")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title({"qaoa": "QAOA (ring)", "qft": "QFT"}[family], fontsize=10.5, color=TEXT)
        ax.set_xlabel("Qubits", color=TEXT)
    axes[0].set_ylabel("Runtime per job (s, log scale)", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.03,
             f"GPU speed: CPU measured with Qiskit Aer, assumed {gpu.sim_speedup:g}x speed-up and "
             f"{gpu.sim_overhead_s:g} s extra overhead; memory limit {gpu.max_simulable_qubits()} qubits. "
             "QPUs invented.",
             ha="center", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"figure written to {args.figure}")


if __name__ == "__main__":
    main()
