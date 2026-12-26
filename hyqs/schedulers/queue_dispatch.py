"""Run the Experiment 1 policies on the event engine.

`QueueDispatch` wraps any multi-QPU `Policy` (round-robin, best fidelity,
paper rule, wait-aware rule). It behaves exactly like `simulator.simulate`:

* on arrival, the policy picks a QPU and the job joins that QPU's own
  first-come-first-served queue
* whenever a QPU is free, the first job in its queue starts

It keeps, for every QPU, the time when everything already queued there will
be finished (`expected_free`), so the wait-aware rule sees the whole queue,
not only the job running right now.

A test checks that engine + QueueDispatch gives the same result as the
mini simulator, which shows the engine is correct.
"""

from __future__ import annotations

from collections import deque

from hyqs.jobs import Job, QuantumJob
from hyqs.models.runtime import estimate_qpu_runtime
from hyqs.resources import QPU, Resource, ResourceKind
from hyqs.schedulers.base import DispatchState, Policy


class QueueDispatch:
    """Adapter: a multi-QPU Policy as an EngineScheduler."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.name = policy.name
        self.reset()

    def reset(self) -> None:
        self.policy.reset()
        self.queues: dict[str, deque] = {}
        self.state = DispatchState(expected_free={})

    def _ensure_qpus(self, engine) -> list[QPU]:
        qpus = [r for r in engine.resources if r.kind is ResourceKind.QPU]
        if not self.queues:
            for q in qpus:
                self.queues[q.name] = deque()
                self.state.assigned[q.name] = 0
                self.state.expected_free[q.name] = 0.0
        return qpus

    def on_arrival(self, job: Job, engine) -> None:
        if not isinstance(job, QuantumJob):
            raise TypeError("QueueDispatch only handles quantum jobs")
        qpus = self._ensure_qpus(engine)
        fitting = [q for q in qpus if q.can_run(job.circuit.num_qubits)]
        if not fitting:
            raise ValueError(f"job {job.job_id} needs {job.circuit.num_qubits} qubits, no QPU is large enough")

        self.state.now = engine.now
        qpu = self.policy.choose(job, fitting, self.state)
        if qpu not in fitting:
            raise RuntimeError(f"policy {self.policy.name} chose {qpu.name}, which cannot run job {job.job_id}")

        engine.waiting.append(job)
        self.queues[qpu.name].append(job)
        self.state.assigned[qpu.name] += 1
        start = max(engine.now, self.state.expected_free[qpu.name])
        self.state.expected_free[qpu.name] = start + estimate_qpu_runtime(job.circuit_for(qpu.name), qpu)

    def on_finish(self, job: Job, engine) -> None:
        pass

    def select(self, engine) -> list[tuple[Job, list[Resource]]]:
        starts = []
        for name, queue in self.queues.items():
            qpu = engine.by_name[name]
            if queue and engine.is_free(qpu):
                starts.append((queue.popleft(), [qpu]))
        return starts
