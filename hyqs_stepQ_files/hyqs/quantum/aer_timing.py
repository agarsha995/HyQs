"""Measure how long Qiskit Aer needs to simulate a circuit, and fit a model.

Why
---
Step L adds a GPU (and CPU) simulator as an execution target. The scheduler
then needs to know how long a simulation takes. A statevector simulator
stores 2**n amplitudes and updates all of them for every gate, so the time
grows roughly like

    time  ~=  c0  +  c1 * gates * 2**n

c0 is fixed overhead (setting up the simulation), c1 is the time per gate
per amplitude. Instead of guessing c0 and c1, we measure real Aer runs on
this machine and fit them.

How
---
* random circuits with exactly `num_gates` gates: two thirds single-qubit
  rotations, one third CNOTs, on random qubits (seeded)
* AerSimulator(method="statevector"), 1 shot, timed with a wall clock
* each size is run `repeats` times and the fastest run is kept, which
  filters out noise from other programs
* the fit minimises the *relative* error, so small and large circuits
  count equally (otherwise the largest circuits dominate)

The numbers depend on the machine (CPU, cores), so the calibration file
records which machine produced it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


@dataclass(frozen=True)
class TimingPoint:
    num_qubits: int
    num_gates: int
    seconds: float


def random_gate_circuit(n: int, num_gates: int, seed: int = 0) -> QuantumCircuit:
    """Circuit with exactly `num_gates` gates (2/3 rotations, 1/3 CNOTs)."""
    if n < 2:
        raise ValueError("need at least 2 qubits")
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for g in range(num_gates):
        if g % 3 == 2:
            a, b = rng.choice(n, size=2, replace=False)
            qc.cx(int(a), int(b))
        else:
            q = int(rng.integers(n))
            angle = float(rng.uniform(0, 2 * np.pi))
            (qc.rx, qc.ry, qc.rz)[g % 3 if g % 3 < 2 else 0](angle, q)
    qc.measure_all()
    return qc


def time_statevector(n: int, num_gates: int, repeats: int = 3, seed: int = 0,
                     threads: int = 0) -> float:
    """Fastest of `repeats` Aer statevector runs, in seconds.

    threads: 0 lets Aer use all cores (its default).
    """
    sim = AerSimulator(method="statevector", max_parallel_threads=threads)
    qc = transpile(random_gate_circuit(n, num_gates, seed), sim, optimization_level=0)
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        sim.run(qc, shots=1).result()
        best = min(best, time.perf_counter() - start)
    return best


def measure(qubit_range: range, num_gates: int, repeats: int = 3, seed: int = 0,
            threads: int = 0, progress: bool = False) -> list[TimingPoint]:
    points = []
    for n in qubit_range:
        t = time_statevector(n, num_gates, repeats=repeats, seed=seed, threads=threads)
        points.append(TimingPoint(n, num_gates, t))
        if progress:
            print(f"  {n:2d} qubits, {num_gates} gates: {t * 1000:9.2f} ms")
    return points


def fit_model(points: list[TimingPoint]) -> tuple[float, float]:
    """Fit time = c0 + c1 * gates * 2**n, minimising relative error.

    Returns (c0, c1), both clipped at 0.
    """
    if len(points) < 2:
        raise ValueError("need at least 2 points to fit")
    t = np.array([p.seconds for p in points])
    x = np.array([p.num_gates * 2.0 ** p.num_qubits for p in points])
    design = np.column_stack([np.ones_like(x), x]) / t[:, None]  # divide by t: relative error
    (c0, c1), *_ = np.linalg.lstsq(design, np.ones_like(t), rcond=None)
    return max(0.0, float(c0)), max(0.0, float(c1))


def predict(c0: float, c1: float, num_qubits: int, num_gates: int) -> float:
    return c0 + c1 * num_gates * 2.0 ** num_qubits
