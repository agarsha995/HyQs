"""Resource model: the hardware a scheduler can place jobs on.

Three kinds of resources exist in a hybrid HPC-quantum system:

* CPUNode: a classical compute node with a number of cores.
* GPUNode: a node with GPUs. It runs classical GPU jobs and can also
  simulate quantum circuits, limited by GPU memory.
* QPU: a quantum processor with a fixed number of qubits and error rates.

Every resource tracks `free_at`, the simulation time (in seconds) when it
becomes available again. Time 0 means it is free from the start.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ResourceKind(Enum):
    CPU = "cpu"
    GPU = "gpu"
    QPU = "qpu"


@dataclass
class Resource:
    """Fields shared by all resources."""

    name: str
    power_idle_w: float   # power draw when idle, in watts
    power_busy_w: float   # power draw when running a job, in watts
    free_at: float = 0.0  # time when the resource is available again
    busy_time: float = 0.0  # total time spent running jobs (for utilisation)

    kind: ResourceKind = field(init=False)

    def __post_init__(self) -> None:
        if self.power_idle_w < 0 or self.power_busy_w < 0:
            raise ValueError(f"{self.name}: power values must be non-negative")
        if self.power_busy_w < self.power_idle_w:
            raise ValueError(f"{self.name}: busy power cannot be lower than idle power")

    def is_free(self, now: float) -> bool:
        return self.free_at <= now

    def allocate(self, start: float, duration: float) -> float:
        """Reserve the resource from `start` for `duration` seconds.

        Returns the end time. Raises an error if the resource is still busy
        at `start`, so scheduling bugs show up early instead of silently
        overlapping jobs.
        """
        if duration < 0:
            raise ValueError("duration must be non-negative")
        if not self.is_free(start):
            raise RuntimeError(
                f"{self.name} is busy until {self.free_at}, cannot start at {start}"
            )
        end = start + duration
        self.free_at = end
        self.busy_time += duration
        return end

    def busy_energy_j(self, duration: float) -> float:
        """Energy in joules for running a job of `duration` seconds."""
        return self.power_busy_w * duration


@dataclass
class CPUNode(Resource):
    cores: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        self.kind = ResourceKind.CPU
        if self.cores < 1:
            raise ValueError(f"{self.name}: a CPU node needs at least one core")


@dataclass
class GPUNode(Resource):
    gpus: int = 1
    gpu_memory_gb: float = 40.0  # memory per GPU
    # Quantum circuit simulation on this node (see hyqs/models/simulation.py):
    sim_speedup: float = 20.0    # ASSUMED speed-up per amplitude update vs. the measured CPU
    sim_overhead_s: float = 0.05 # ASSUMED extra fixed cost per job (GPU setup, data transfer)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.kind = ResourceKind.GPU
        if self.gpus < 1:
            raise ValueError(f"{self.name}: a GPU node needs at least one GPU")
        if self.gpu_memory_gb <= 0:
            raise ValueError(f"{self.name}: GPU memory must be positive")
        if self.sim_speedup <= 0 or self.sim_overhead_s < 0:
            raise ValueError(f"{self.name}: sim_speedup must be positive and sim_overhead_s non-negative")

    @property
    def total_memory_gb(self) -> float:
        return self.gpus * self.gpu_memory_gb

    def max_simulable_qubits(self, bytes_per_amplitude: int = 16) -> int:
        """Largest circuit this node can simulate with a full statevector.

        A statevector of n qubits holds 2**n complex amplitudes. With complex
        double precision (16 bytes each), memory = 16 * 2**n bytes.
        """
        total_bytes = self.total_memory_gb * 1e9
        n = 0
        while bytes_per_amplitude * 2 ** (n + 1) <= total_bytes:
            n += 1
        return n


@dataclass
class QPU(Resource):
    num_qubits: int = 20
    single_qubit_error: float = 1e-3  # average error per single-qubit gate
    two_qubit_error: float = 1e-2     # average error per two-qubit gate
    readout_error: float = 2e-2       # average error per measured qubit
    gate_time_1q_us: float = 0.05     # single-qubit gate duration, microseconds
    gate_time_2q_us: float = 0.3      # two-qubit gate duration, microseconds
    readout_time_us: float = 1.0      # measurement duration, microseconds
    shot_overhead_us: float = 100.0   # reset and control overhead per shot
    job_overhead_s: float = 0.5       # fixed cost per job: loading the program, setup
    coupling: str = "full"            # qubit connectivity: "full", "line" or "grid:RxC"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.kind = ResourceKind.QPU
        if self.num_qubits < 1:
            raise ValueError(f"{self.name}: a QPU needs at least one qubit")
        for label, value in [
            ("gate_time_1q_us", self.gate_time_1q_us),
            ("gate_time_2q_us", self.gate_time_2q_us),
            ("readout_time_us", self.readout_time_us),
            ("shot_overhead_us", self.shot_overhead_us),
            ("job_overhead_s", self.job_overhead_s),
        ]:
            if value < 0:
                raise ValueError(f"{self.name}: {label} must be non-negative")
        self.grid_shape()  # validates `coupling`
        for label, value in [
            ("single_qubit_error", self.single_qubit_error),
            ("two_qubit_error", self.two_qubit_error),
            ("readout_error", self.readout_error),
        ]:
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{self.name}: {label} must be in [0, 1)")

    def grid_shape(self) -> tuple[int, int] | None:
        """(rows, cols) for a "grid:RxC" coupling, None for "full" or "line"."""
        if self.coupling in ("full", "line"):
            return None
        if self.coupling.startswith("grid:"):
            try:
                rows, cols = (int(x) for x in self.coupling[5:].lower().split("x"))
            except ValueError:
                raise ValueError(f"{self.name}: bad grid coupling {self.coupling!r}, use e.g. 'grid:4x5'")
            if rows < 1 or cols < 1 or rows * cols != self.num_qubits:
                raise ValueError(f"{self.name}: grid {rows}x{cols} does not match {self.num_qubits} qubits")
            return rows, cols
        raise ValueError(f"{self.name}: unknown coupling {self.coupling!r}")

    def can_run(self, num_qubits: int) -> bool:
        return num_qubits <= self.num_qubits


class ResourcePool:
    """All resources of one system, grouped by kind."""

    def __init__(self, resources: list[Resource]) -> None:
        names = [r.name for r in resources]
        if len(names) != len(set(names)):
            raise ValueError("resource names must be unique")
        self._resources = list(resources)

    def __len__(self) -> int:
        return len(self._resources)

    def __iter__(self):
        return iter(self._resources)

    def of_kind(self, kind: ResourceKind) -> list[Resource]:
        return [r for r in self._resources if r.kind == kind]

    def free(self, kind: ResourceKind, now: float) -> list[Resource]:
        return [r for r in self.of_kind(kind) if r.is_free(now)]

    def earliest_free(self, kind: ResourceKind) -> Resource | None:
        """The resource of this kind that becomes available soonest."""
        candidates = self.of_kind(kind)
        if not candidates:
            return None
        return min(candidates, key=lambda r: r.free_at)

    def utilisation(self, kind: ResourceKind, makespan: float) -> float:
        """Fraction of time resources of this kind were busy (0 to 1)."""
        group = self.of_kind(kind)
        if not group or makespan <= 0:
            return 0.0
        return sum(r.busy_time for r in group) / (len(group) * makespan)
