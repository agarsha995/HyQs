"""Mini simulation of jobs arriving at several QPUs.

How it works
------------
Each QPU has its own first-come-first-served queue. Jobs are handled one at
a time in order of arrival:

    for each job (sorted by arrival time):
        1. the policy picks a QPU (only QPUs with enough qubits are offered)
        2. the job starts when that QPU is free:  start = max(arrival, free_at)
        3. it runs for the estimated runtime;     end = start + runtime
        4. we record wait, runtime, fidelity and the QPU it ran on

Because every job is placed at arrival and queues are first-come-first-served,
the start time is known as soon as the job is placed. That means we do not
need a full event queue yet; a simple loop over arrivals is exact for this
setup.

The simulator works on copies of the QPUs and jobs, so the same system and
workload can be reused to compare several policies fairly.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from hyqs.jobs import QuantumJob
from hyqs.models.fidelity import estimate_fidelity
from hyqs.models.runtime import estimate_qpu_runtime
from hyqs.resources import QPU
from hyqs.schedulers.base import DispatchState, Policy


@dataclass(frozen=True)
class JobRecord:
    """What happened to one job."""

    job_id: int
    qpu: str
    num_qubits: int
    submit_time: float
    start_time: float
    end_time: float
    fidelity: float

    @property
    def wait_time(self) -> float:
        return self.start_time - self.submit_time

    @property
    def runtime(self) -> float:
        return self.end_time - self.start_time

    @property
    def turnaround_time(self) -> float:
        return self.end_time - self.submit_time


@dataclass
class SimulationResult:
    policy: str
    records: list[JobRecord]
    qpus: list[QPU]  # final state of the QPU copies (busy_time etc.)


def simulate(jobs: list[QuantumJob], qpus: list[QPU], policy: Policy) -> SimulationResult:
    """Run `jobs` through `qpus` using `policy`. Inputs are not modified."""
    if not qpus:
        raise ValueError("need at least one QPU")

    qpus = copy.deepcopy(qpus)
    jobs = sorted(copy.deepcopy(jobs), key=lambda j: (j.submit_time, j.job_id))
    for q in qpus:
        q.free_at = 0.0
        q.busy_time = 0.0
    policy.reset()

    state = DispatchState(assigned={q.name: 0 for q in qpus})
    records: list[JobRecord] = []

    for job in jobs:
        state.now = job.submit_time
        fitting = [q for q in qpus if q.can_run(job.circuit.num_qubits)]
        if not fitting:
            raise ValueError(
                f"job {job.job_id} needs {job.circuit.num_qubits} qubits, no QPU is large enough"
            )

        qpu = policy.choose(job, fitting, state)
        if qpu not in fitting:
            raise RuntimeError(f"policy {policy.name} chose {qpu.name}, which cannot run job {job.job_id}")

        start = max(job.submit_time, qpu.free_at)
        runtime = estimate_qpu_runtime(job.circuit_for(qpu.name), qpu)
        end = qpu.allocate(start, runtime)
        job.start(start, [qpu.name])
        job.finish(end)
        state.assigned[qpu.name] += 1

        records.append(JobRecord(
            job_id=job.job_id,
            qpu=qpu.name,
            num_qubits=job.circuit.num_qubits,
            submit_time=job.submit_time,
            start_time=start,
            end_time=end,
            fidelity=estimate_fidelity(job.circuit_for(qpu.name), qpu),
        ))

    return SimulationResult(policy=policy.name, records=records, qpus=qpus)
