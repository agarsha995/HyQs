"""Hybrid scheduling: run each circuit on a QPU or simulate it on a GPU node.

Every target (each QPU and each GPU node) has its own first-come-first-served
queue. When a circuit arrives, the policy picks one target; the circuit then
waits in that queue. Targets offered to the policy are only those that can
run the circuit: a QPU with enough qubits, a GPU node with enough memory.

For every target the scheduler estimates
    fidelity  QPU: estimate_fidelity on the circuit compiled for that QPU
              GPU: 1.0 (exact simulation)
    runtime   QPU: estimate_qpu_runtime;  GPU: simulator model (step L)
    delay     predicted wait in that target's queue + runtime
    energy    extra energy for running it: (busy power - idle power) x runtime.
              Idle power is spent anyway, so only the difference counts.

Policies
--------
qpu_first        a QPU whenever one fits (the one that finishes soonest);
                 the GPU only for circuits no QPU can run
simulator_first  simulate whenever the circuit fits in GPU memory (the GPU
                 node that finishes soonest); a QPU only for larger circuits
adaptive(w, e)   the target with the highest score
                     w * fidelity - (1 - w) * delay / time_scale
                       - e * energy / energy_scale
                 This is the wait-aware rule from Experiment 1, extended to
                 GPU targets, with an optional energy term (e = 0 by default).
                 w = 1, e = 0: always the highest fidelity, so simulation
                 whenever possible (same choices as simulator_first).
                 w = 0, e = 0: whichever target finishes first.
"""

from __future__ import annotations

from collections import deque

from hyqs.jobs import Job, QuantumJob
from hyqs.models.fidelity import SIMULATOR_FIDELITY, estimate_fidelity
from hyqs.models.runtime import estimate_qpu_runtime
from hyqs.models.simulation import SimulatorModel, can_simulate, estimate_gpu_runtime
from hyqs.resources import QPU, GPUNode, Resource

MODES = ("qpu_first", "simulator_first", "adaptive")


class HybridDispatch:
    """EngineScheduler that sends quantum jobs to QPUs or GPU simulators."""

    def __init__(self, mode: str, cpu_model: SimulatorModel, w: float = 0.5,
                 energy_weight: float = 0.0, time_scale: float = 5.0,
                 energy_scale_j: float = 10_000.0) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not 0.0 <= w <= 1.0:
            raise ValueError("w must be between 0 and 1")
        if energy_weight < 0 or time_scale <= 0 or energy_scale_j <= 0:
            raise ValueError("energy_weight must be >= 0, time_scale and energy_scale_j > 0")
        self.mode = mode
        self.cpu_model = cpu_model
        self.w = float(w)
        self.energy_weight = float(energy_weight)
        self.time_scale = float(time_scale)
        self.energy_scale_j = float(energy_scale_j)
        if mode == "adaptive":
            self.name = f"adaptive_w{self.w:.2f}" + (f"_e{self.energy_weight:g}" if energy_weight else "")
        else:
            self.name = mode
        self.reset()

    def reset(self) -> None:
        self.queues: dict[str, deque] = {}
        self.expected_free: dict[str, float] = {}

    # -- estimates ---------------------------------------------------------

    def fits(self, job: QuantumJob, target: Resource) -> bool:
        if isinstance(target, QPU):
            return target.can_run(job.circuit.num_qubits)
        if isinstance(target, GPUNode):
            return can_simulate(job.circuit, target)
        return False

    def fidelity(self, job: QuantumJob, target: Resource) -> float:
        if isinstance(target, GPUNode):
            return SIMULATOR_FIDELITY
        return estimate_fidelity(job.circuit_for(target.name), target)

    def runtime(self, job: QuantumJob, target: Resource) -> float:
        if isinstance(target, GPUNode):
            return estimate_gpu_runtime(job.circuit, target, self.cpu_model)
        return estimate_qpu_runtime(job.circuit_for(target.name), target)

    def delay(self, job: QuantumJob, target: Resource, now: float) -> float:
        wait = max(0.0, self.expected_free.get(target.name, 0.0) - now)
        return wait + self.runtime(job, target)

    def energy_j(self, job: QuantumJob, target: Resource) -> float:
        return (target.power_busy_w - target.power_idle_w) * self.runtime(job, target)

    def score(self, job: QuantumJob, target: Resource, now: float) -> float:
        return (self.w * self.fidelity(job, target)
                - (1.0 - self.w) * self.delay(job, target, now) / self.time_scale
                - self.energy_weight * self.energy_j(job, target) / self.energy_scale_j)

    # -- choosing ----------------------------------------------------------

    def choose(self, job: QuantumJob, targets: list[Resource], now: float) -> Resource:
        qpus = [t for t in targets if isinstance(t, QPU)]
        gpus = [t for t in targets if isinstance(t, GPUNode)]
        soonest = lambda ts: min(ts, key=lambda t: self.delay(job, t, now))  # noqa: E731
        if self.mode == "qpu_first":
            return soonest(qpus) if qpus else soonest(gpus)
        if self.mode == "simulator_first":
            return soonest(gpus) if gpus else soonest(qpus)
        return max(targets, key=lambda t: self.score(job, t, now))

    # -- EngineScheduler interface ------------------------------------------

    def on_arrival(self, job: Job, engine) -> None:
        if not isinstance(job, QuantumJob):
            raise TypeError("HybridDispatch only handles quantum jobs")
        if not self.queues:
            for r in engine.resources:
                if isinstance(r, (QPU, GPUNode)):
                    self.queues[r.name] = deque()
                    self.expected_free[r.name] = 0.0
        targets = [engine.by_name[name] for name in self.queues if self.fits(job, engine.by_name[name])]
        if not targets:
            raise ValueError(f"job {job.job_id} ({job.circuit.num_qubits} qubits) fits on no QPU or GPU node")
        target = self.choose(job, targets, engine.now)
        engine.waiting.append(job)
        self.queues[target.name].append(job)
        start = max(engine.now, self.expected_free[target.name])
        self.expected_free[target.name] = start + self.runtime(job, target)

    def on_finish(self, job: Job, engine) -> None:
        pass

    def select(self, engine) -> list[tuple[Job, list[Resource]]]:
        starts = []
        for name, queue in self.queues.items():
            target = engine.by_name[name]
            if queue and engine.is_free(target):
                starts.append((queue.popleft(), [target]))
        return starts
