"""Runtime and fidelity functions for the event engine.

The engine asks `runtime_fn(job, resources)` how long a job runs once it
starts, and `fidelity_fn(job, resources)` what result quality it gets.
These defaults cover the job types HyQS has so far:

* QuantumJob on a QPU:   estimate_qpu_runtime / estimate_fidelity
* ClassicalJob:          its own `runtime` (taken from the trace or generator)

More cases (GPU simulation, hybrid jobs) are added in later steps.
"""

from __future__ import annotations

from hyqs.jobs import ClassicalJob, Job, QuantumJob
from hyqs.models.fidelity import estimate_fidelity
from hyqs.models.runtime import estimate_qpu_runtime
from hyqs.resources import QPU, Resource


def default_runtime(job: Job, resources: list[Resource]) -> float:
    if isinstance(job, QuantumJob):
        qpu = resources[0]
        if not isinstance(qpu, QPU) or len(resources) != 1:
            raise ValueError(f"quantum job {job.job_id} must run on exactly one QPU")
        return estimate_qpu_runtime(job.circuit_for(qpu.name), qpu)
    if isinstance(job, ClassicalJob):
        return job.runtime
    raise TypeError(f"no runtime model for {type(job).__name__}")


def default_fidelity(job: Job, resources: list[Resource]) -> float | None:
    if isinstance(job, QuantumJob) and isinstance(resources[0], QPU):
        return estimate_fidelity(job.circuit_for(resources[0].name), resources[0])
    return None
