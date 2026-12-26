"""Round-robin: send jobs to the QPUs in turn, ignoring quality and queues.

This is the baseline from the paper. It spreads jobs evenly but uses no
information about fidelity or waiting time.

If the next QPU in turn is too small for the job, it moves on to the next
one that fits.
"""

from __future__ import annotations

from hyqs.jobs import QuantumJob
from hyqs.resources import QPU
from hyqs.schedulers.base import DispatchState, Policy


class RoundRobin(Policy):
    name = "round_robin"

    def __init__(self, order: list[str]) -> None:
        """`order`: names of all QPUs in the system, in turn order."""
        if not order:
            raise ValueError("round-robin needs at least one QPU name")
        self.order = list(order)
        self._next = 0

    def reset(self) -> None:
        self._next = 0

    def choose(self, job: QuantumJob, qpus: list[QPU], state: DispatchState) -> QPU:
        fitting = {q.name: q for q in qpus}
        for step in range(len(self.order)):
            name = self.order[(self._next + step) % len(self.order)]
            if name in fitting:
                self._next = (self._next + step + 1) % len(self.order)
                return fitting[name]
        raise ValueError(f"no QPU in the round-robin order fits job {job.job_id}")
