"""Workload generation: the jobs that arrive at the system."""

from hyqs.workload.quantum_gen import WorkloadConfig, generate_quantum_jobs

__all__ = ["WorkloadConfig", "generate_quantum_jobs"]
