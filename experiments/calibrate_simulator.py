"""Measure Qiskit Aer statevector simulation times on this machine.

    python3 experiments/calibrate_simulator.py

Quicker test run:

    python3 experiments/calibrate_simulator.py --max-qubits 16 --repeats 1

Writes:
    configs/simulator_cpu_calibration.yaml   fitted c0, c1 and all measurements
    docs/figures/aer_calibration.png         measured times and the fitted model

The model is   time = c0 + c1 * gates * 2**n   (see hyqs/quantum/aer_timing.py).
Results depend on the machine, so run this on the computer whose numbers you
want to use. The file records CPU and versions.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import qiskit  # noqa: E402
import qiskit_aer  # noqa: E402
import yaml  # noqa: E402

from hyqs.quantum.aer_timing import fit_model, measure, predict  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-qubits", type=int, default=4)
    p.add_argument("--max-qubits", type=int, default=24,
                   help="largest circuit; memory needed is 16 * 2**n bytes (24 qubits = 268 MB)")
    p.add_argument("--gates", type=int, default=200)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=0, help="0 = all cores")
    p.add_argument("--output", default=str(ROOT / "configs" / "simulator_cpu_calibration.yaml"))
    p.add_argument("--figure", default=str(ROOT / "docs" / "figures" / "aer_calibration.png"))
    args = p.parse_args()

    print(f"Measuring Aer statevector times, {args.min_qubits}-{args.max_qubits} qubits, {args.gates} gates")
    points = measure(range(args.min_qubits, args.max_qubits + 1), args.gates,
                     repeats=args.repeats, threads=args.threads, progress=True)
    c0, c1 = fit_model(points)
    print(f"fit: time = {c0:.3e} s + {c1:.3e} s * gates * 2^n")

    data = {
        "model": "time_s = c0 + c1 * num_gates * 2**num_qubits",
        "c0_s": c0,
        "c1_s": c1,
        "method": "qiskit-aer statevector, 1 shot, fastest of repeats",
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "threads": args.threads or "all",
        },
        "versions": {"qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__,
                     "python": platform.python_version()},
        "date": date.today().isoformat(),
        "points": [{"num_qubits": pt.num_qubits, "num_gates": pt.num_gates, "seconds": pt.seconds}
                   for pt in points],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"calibration written to {out}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ns = [pt.num_qubits for pt in points]
    ax.plot(ns, [pt.seconds for pt in points], "o", color="#257de0", markersize=6,
            markeredgecolor="white", label="Measured (Qiskit Aer)")
    ax.plot(ns, [predict(c0, c1, n, args.gates) for n in ns], "-", color="#f47230",
            linewidth=2, label="Fitted model")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Qubits")
    ax.set_ylabel(f"Simulation time for {args.gates} gates (s, log scale)")
    ax.grid(True, color="#e6e6e6")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title(f"Statevector simulation on {os.cpu_count()} CPU cores", fontsize=10)
    fig.tight_layout()
    Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=160, facecolor="white")
    print(f"figure written to {args.figure}")


if __name__ == "__main__":
    main()
