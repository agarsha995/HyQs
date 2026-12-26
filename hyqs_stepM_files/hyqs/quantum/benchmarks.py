"""Benchmark circuits built with Qiskit, and a workload made of them.

Families (all measure every qubit at the end):

    ghz     GHZ state: H on qubit 0, then a chain of CNOTs. Shallow.
    qft     Quantum Fourier Transform (Qiskit's synth_qft_full).
            Two-qubit gates between all pairs: needs many SWAPs on a grid.
    qaoa    QAOA for MaxCut on a ring graph, p layers, random angles.
            Neighbouring interactions only: routes well on a grid.
    vqe     Hardware-efficient ansatz (Qiskit's efficient_su2), random
            parameters. Typical variational circuit.
    random  Qiskit's random_circuit with one- and two-qubit gates.

These are standard families, similar to those in MQT Bench, which the paper
used. Angles and parameters are random but seeded, so a workload is
reproducible.

`generate_benchmark_jobs` builds a workload like `generate_quantum_jobs`
(Poisson arrivals), but every job is one of these circuits, compiled
separately for every QPU it fits on. Compiling is the slow part, so each
(family, size) is compiled once per QPU and reused.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import efficient_su2
from qiskit.circuit.random import random_circuit
from qiskit.synthesis.qft import synth_qft_full

from hyqs.jobs import QuantumJob
from hyqs.quantum.qiskit_bridge import logical_spec, transpile_for
from hyqs.resources import QPU

FAMILIES = ("ghz", "qft", "qaoa", "vqe", "random")


def ghz(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, name=f"ghz_{n}")
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def qft(n: int) -> QuantumCircuit:
    qc = synth_qft_full(n)
    qc.name = f"qft_{n}"
    return qc


def qaoa_ring(n: int, p: int = 2, seed: int = 0) -> QuantumCircuit:
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n, name=f"qaoa_{n}")
    qc.h(range(n))
    for _ in range(p):
        gamma, beta = rng.uniform(0, np.pi, size=2)
        for i in range(n):
            qc.rzz(2 * gamma, i, (i + 1) % n)
        qc.rx(2 * beta, range(n))
    return qc


def vqe_ansatz(n: int, reps: int = 2, seed: int = 0) -> QuantumCircuit:
    ansatz = efficient_su2(n, reps=reps)
    rng = np.random.default_rng(seed)
    qc = ansatz.assign_parameters(rng.uniform(0, 2 * np.pi, size=ansatz.num_parameters))
    qc.name = f"vqe_{n}"
    return qc


def random_bench(n: int, seed: int = 0) -> QuantumCircuit:
    qc = random_circuit(n, depth=max(4, n), max_operands=2, seed=seed)
    qc.name = f"random_{n}"
    return qc


def build(family: str, n: int, seed: int = 0) -> QuantumCircuit:
    """Build one benchmark circuit and add measurements on all qubits."""
    if family == "ghz":
        qc = ghz(n)
    elif family == "qft":
        qc = qft(n)
    elif family == "qaoa":
        qc = qaoa_ring(n, seed=seed)
    elif family == "vqe":
        qc = vqe_ansatz(n, seed=seed)
    elif family == "random":
        qc = random_bench(n, seed=seed)
    else:
        raise ValueError(f"unknown family {family!r}, expected one of {FAMILIES}")
    qc.measure_all()
    return qc


@dataclass(frozen=True)
class BenchmarkWorkloadConfig:
    num_jobs: int = 500
    arrival_rate: float = 3.0
    families: tuple[str, ...] = FAMILIES
    sizes: tuple[int, ...] = (4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26)
    shots_choices: tuple[int, ...] = (100, 1000, 4000)
    # Above `large_threshold` qubits only these (shallow) families are used,
    # because deep circuits (QFT, random) have fidelity ~0 at that size on any
    # QPU. Has no effect when no size is above the threshold.
    large_threshold: int = 33
    large_families: tuple[str, ...] = ("ghz", "vqe", "qaoa")

    def __post_init__(self) -> None:
        if self.num_jobs < 1 or self.arrival_rate <= 0:
            raise ValueError("num_jobs must be >= 1 and arrival_rate > 0")
        unknown = set(self.families) - set(FAMILIES)
        if unknown:
            raise ValueError(f"unknown families {sorted(unknown)}")
        if not self.sizes or min(self.sizes) < 2:
            raise ValueError("sizes must be at least 2")
        if not set(self.large_families) <= set(FAMILIES) or not self.large_families:
            raise ValueError("large_families must be a non-empty subset of FAMILIES")


class CompileCache:
    """Compiles each (family, size) once per QPU and remembers the result."""

    def __init__(self, qpus: list[QPU], seed: int = 0) -> None:
        self.qpus = qpus
        self.seed = seed
        self._logical: dict[tuple[str, int], object] = {}
        self._compiled: dict[tuple[str, int, str], object] = {}

    def get(self, family: str, n: int):
        key = (family, n)
        if key not in self._logical:
            qc = build(family, n, seed=self.seed)
            self._logical[key] = logical_spec(qc, seed=self.seed)
            for q in self.qpus:
                if q.can_run(n):
                    self._compiled[(family, n, q.name)] = transpile_for(qc, q, seed=self.seed)
        compiled = {q.name: self._compiled[(family, n, q.name)] for q in self.qpus if q.can_run(n)}
        return self._logical[key], compiled


def generate_benchmark_jobs(config: BenchmarkWorkloadConfig, qpus: list[QPU], seed: int = 0,
                            cache: CompileCache | None = None) -> list[QuantumJob]:
    """Poisson arrivals of benchmark circuits, compiled for every fitting QPU."""
    rng = np.random.default_rng(seed)
    cache = cache or CompileCache(qpus)
    largest = max(q.num_qubits for q in qpus)
    sizes = [s for s in config.sizes if s <= largest]
    if not sizes:
        raise ValueError("no benchmark size fits any QPU")

    arrivals = np.cumsum(rng.exponential(1.0 / config.arrival_rate, size=config.num_jobs))
    families = rng.choice(config.families, size=config.num_jobs)
    chosen_sizes = rng.choice(sizes, size=config.num_jobs)
    shots = rng.choice(config.shots_choices, size=config.num_jobs)

    # Large circuits: replace deep families by shallow ones. A separate random
    # stream is used, so workloads without large circuits stay exactly as before.
    large_rng = np.random.default_rng(seed + 1_000_003)
    for i in range(config.num_jobs):
        if chosen_sizes[i] > config.large_threshold and families[i] not in config.large_families:
            families[i] = large_rng.choice(config.large_families)

    jobs = []
    for i in range(config.num_jobs):
        logical, compiled = cache.get(str(families[i]), int(chosen_sizes[i]))
        s = int(shots[i])
        jobs.append(QuantumJob(
            job_id=i,
            submit_time=float(arrivals[i]),
            circuit=_with_shots(logical, s),
            compiled={name: _with_shots(spec, s) for name, spec in compiled.items()},
            family=str(families[i]),
        ))
    return jobs


def _with_shots(spec, shots: int):
    from dataclasses import replace
    return replace(spec, shots=shots)
