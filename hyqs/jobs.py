"""Job model: the work submitted to the system.

Three job types:

* ClassicalJob: a normal HPC job (CPU or GPU), as found in workload traces
  like HPC2N.
* QuantumJob: runs one quantum circuit for a number of shots, either on a
  QPU or on a GPU simulator.
* HybridJob: a variational loop (VQE, QAOA style). Each iteration runs a
  classical optimisation step on CPU, then the circuit on a quantum target.

All times are in seconds and measured from the start of the simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class JobType(Enum):
    CLASSICAL = "classical"
    QUANTUM = "quantum"
    HYBRID = "hybrid"


class JobState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"


@dataclass(frozen=True)
class CircuitSpec:
    """The properties of a quantum circuit that matter for scheduling.

    We do not store the gates themselves. Runtime, memory and fidelity
    estimates only need these summary numbers.
    """

    num_qubits: int
    depth: int                 # number of gate layers
    num_1q_gates: int
    num_2q_gates: int
    shots: int = 1000

    def __post_init__(self) -> None:
        if self.num_qubits < 1:
            raise ValueError("a circuit needs at least one qubit")
        if self.depth < 1:
            raise ValueError("circuit depth must be at least 1")
        if self.num_1q_gates < 0 or self.num_2q_gates < 0:
            raise ValueError("gate counts must be non-negative")
        if self.num_2q_gates > 0 and self.num_qubits < 2:
            raise ValueError("two-qubit gates need at least two qubits")
        if self.shots < 1:
            raise ValueError("shots must be at least 1")


@dataclass
class Job:
    """Fields and bookkeeping shared by all jobs."""

    job_id: int
    submit_time: float

    state: JobState = field(default=JobState.PENDING, init=False)
    start_time: float | None = field(default=None, init=False)
    end_time: float | None = field(default=None, init=False)
    assigned_to: list[str] = field(default_factory=list, init=False)

    job_type: JobType = field(init=False)

    def __post_init__(self) -> None:
        if self.submit_time < 0:
            raise ValueError("submit_time must be non-negative")

    def start(self, time: float, resource_names: list[str]) -> None:
        if self.state is not JobState.PENDING:
            raise RuntimeError(f"job {self.job_id} already started")
        if time < self.submit_time:
            raise ValueError(f"job {self.job_id} cannot start before it is submitted")
        self.state = JobState.RUNNING
        self.start_time = time
        self.assigned_to = list(resource_names)

    def finish(self, time: float) -> None:
        if self.state is not JobState.RUNNING:
            raise RuntimeError(f"job {self.job_id} is not running")
        if time < self.start_time:
            raise ValueError(f"job {self.job_id} cannot end before it starts")
        self.state = JobState.DONE
        self.end_time = time

    @property
    def wait_time(self) -> float | None:
        if self.start_time is None:
            return None
        return self.start_time - self.submit_time

    @property
    def turnaround_time(self) -> float | None:
        if self.end_time is None:
            return None
        return self.end_time - self.submit_time


@dataclass
class ClassicalJob(Job):
    runtime: float = 0.0            # actual runtime (known to the simulator)
    requested_time: float = 0.0     # user's walltime request (known to the scheduler)
    cores: int = 1
    gpus: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        self.job_type = JobType.CLASSICAL
        if self.runtime < 0 or self.requested_time < 0:
            raise ValueError("runtime and requested_time must be non-negative")
        if self.cores < 1:
            raise ValueError("a job needs at least one core")
        if self.gpus < 0:
            raise ValueError("gpus must be non-negative")

    @property
    def needs_gpu(self) -> bool:
        return self.gpus > 0


@dataclass
class QuantumJob(Job):
    circuit: CircuitSpec | None = None
    # Optional: the circuit after compiling (transpiling) it for each QPU,
    # by QPU name. Routing adds SWAPs, so gate counts and depth differ per
    # device. If a device is missing here, the logical `circuit` is used.
    compiled: dict[str, CircuitSpec] = field(default_factory=dict)
    family: str = "random"   # e.g. "qft", "ghz"; for reporting only

    def __post_init__(self) -> None:
        super().__post_init__()
        self.job_type = JobType.QUANTUM
        if self.circuit is None:
            raise ValueError("a quantum job needs a circuit")

    def circuit_for(self, qpu_name: str) -> CircuitSpec:
        """The circuit as it would run on `qpu_name` (compiled if available)."""
        return self.compiled.get(qpu_name, self.circuit)


@dataclass
class HybridJob(Job):
    circuit: CircuitSpec | None = None
    iterations: int = 1                       # optimisation loop iterations
    classical_time_per_iter: float = 1.0      # seconds of CPU work per iteration
    cores: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        self.job_type = JobType.HYBRID
        if self.circuit is None:
            raise ValueError("a hybrid job needs a circuit")
        if self.iterations < 1:
            raise ValueError("iterations must be at least 1")
        if self.classical_time_per_iter < 0:
            raise ValueError("classical_time_per_iter must be non-negative")
        if self.cores < 1:
            raise ValueError("a job needs at least one core")

    @property
    def total_classical_time(self) -> float:
        return self.iterations * self.classical_time_per_iter
