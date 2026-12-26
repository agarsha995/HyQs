"""Generate a random stream of quantum circuit jobs.

Each job gets:

* an arrival time: jobs arrive as a Poisson process, so the gaps between
  arrivals are exponentially distributed with mean 1 / arrival_rate.
  This is the standard model for independent users submitting work.
* a circuit size: qubits drawn uniformly from [min_qubits, max_qubits],
  depth drawn uniformly from [min_depth, max_depth].
* gate counts derived from the size and a random "density":
    - one layer can hold at most num_qubits single-qubit gates and
      num_qubits // 2 two-qubit gates (each 2q gate uses two qubits)
    - density_1q and density_2q say how full each layer is (0 to 1)
  So a circuit with density_2q = 0.5 uses half of the possible two-qubit
  slots. Drawing the density per circuit gives a mix of sparse and dense
  circuits, which is what makes the "best device" differ between circuits.
* a number of shots chosen from a fixed list.

The generator is seeded, so the same seed always gives the same workload.
That lets every scheduling policy be compared on identical jobs.

Units: times in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hyqs.jobs import CircuitSpec, QuantumJob


@dataclass(frozen=True)
class WorkloadConfig:
    num_jobs: int = 500
    arrival_rate: float = 5.0          # average jobs per second
    min_qubits: int = 2
    max_qubits: int = 27               # largest device in three_qpus.yaml
    min_depth: int = 5
    max_depth: int = 100
    density_1q: tuple[float, float] = (0.3, 0.9)  # range for single-qubit layer fill
    density_2q: tuple[float, float] = (0.1, 0.6)  # range for two-qubit layer fill
    shots_choices: tuple[int, ...] = (100, 1000, 4000)

    def __post_init__(self) -> None:
        if self.num_jobs < 1:
            raise ValueError("num_jobs must be at least 1")
        if self.arrival_rate <= 0:
            raise ValueError("arrival_rate must be positive")
        if not 2 <= self.min_qubits <= self.max_qubits:
            raise ValueError("need 2 <= min_qubits <= max_qubits")
        if not 1 <= self.min_depth <= self.max_depth:
            raise ValueError("need 1 <= min_depth <= max_depth")
        for label, (low, high) in [("density_1q", self.density_1q), ("density_2q", self.density_2q)]:
            if not 0.0 <= low <= high <= 1.0:
                raise ValueError(f"{label} must satisfy 0 <= low <= high <= 1")
        if not self.shots_choices or min(self.shots_choices) < 1:
            raise ValueError("shots_choices must contain positive numbers")


def generate_quantum_jobs(config: WorkloadConfig, seed: int = 0) -> list[QuantumJob]:
    """Create `config.num_jobs` quantum jobs, sorted by arrival time."""
    rng = np.random.default_rng(seed)
    n = config.num_jobs

    gaps = rng.exponential(scale=1.0 / config.arrival_rate, size=n)
    arrivals = np.cumsum(gaps)

    qubits = rng.integers(config.min_qubits, config.max_qubits + 1, size=n)
    depths = rng.integers(config.min_depth, config.max_depth + 1, size=n)
    dens_1q = rng.uniform(*config.density_1q, size=n)
    dens_2q = rng.uniform(*config.density_2q, size=n)
    shots = rng.choice(config.shots_choices, size=n)

    jobs = []
    for i in range(n):
        q, d = int(qubits[i]), int(depths[i])
        n_1q = int(round(dens_1q[i] * d * q))
        n_2q = int(round(dens_2q[i] * d * (q // 2)))
        circuit = CircuitSpec(
            num_qubits=q,
            depth=d,
            num_1q_gates=n_1q,
            num_2q_gates=n_2q,
            shots=int(shots[i]),
        )
        jobs.append(QuantumJob(job_id=i, submit_time=float(arrivals[i]), circuit=circuit))
    return jobs
