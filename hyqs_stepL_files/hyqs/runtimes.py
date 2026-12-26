"""Runtime and fidelity functions for the event engine.

The engine asks `runtime_fn(job, resources)` how long a job runs once it
starts, and `fidelity_fn(job, resources)` what result quality it gets.

* QuantumJob on a QPU:       estimate_qpu_runtime / estimate_fidelity,
                             using the circuit compiled for that QPU
* QuantumJob on a GPU node:  statevector simulation (models/simulation.py),
                             using the logical circuit; fidelity 1.0
* ClassicalJob:              its own `runtime` (from the trace or generator)

`make_runtime_fn(cpu_model)` is needed as soon as GPU simulation is used,
because the simulator speed comes from the measured CPU calibration.
"""

from __future__ import annotations

from hyqs.jobs import ClassicalJob, Job, QuantumJob
from hyqs.models.fidelity import SIMULATOR_FIDELITY, estimate_fidelity
from hyqs.models.runtime import estimate_qpu_runtime
from hyqs.models.simulation import SimulatorModel, estimate_gpu_runtime
from hyqs.resources import QPU, GPUNode, Resource


def make_runtime_fn(cpu_model: SimulatorModel | None = None):
    """Runtime function for the engine. `cpu_model` enables GPU simulation."""

    def runtime(job: Job, resources: list[Resource]) -> float:
        if isinstance(job, QuantumJob):
            if len(resources) != 1:
                raise ValueError(f"quantum job {job.job_id} must run on exactly one QPU or GPU node")
            target = resources[0]
            if isinstance(target, QPU):
                return estimate_qpu_runtime(job.circuit_for(target.name), target)
            if isinstance(target, GPUNode):
                if cpu_model is None:
                    raise ValueError("GPU simulation needs a CPU calibration (make_runtime_fn(cpu_model))")
                return estimate_gpu_runtime(job.circuit, target, cpu_model)
            raise ValueError(f"quantum job {job.job_id} cannot run on {target.name}")
        if isinstance(job, ClassicalJob):
            return job.runtime
        raise TypeError(f"no runtime model for {type(job).__name__}")

    return runtime


default_runtime = make_runtime_fn()


def default_fidelity(job: Job, resources: list[Resource]) -> float | None:
    if not isinstance(job, QuantumJob):
        return None
    target = resources[0]
    if isinstance(target, QPU):
        return estimate_fidelity(job.circuit_for(target.name), target)
    if isinstance(target, GPUNode):
        return SIMULATOR_FIDELITY
    return None
