"""What every scheduling policy looks like.

A policy gets one arriving job and the current state of the system, and
returns the QPU the job should go to. The simulator then puts the job at
the end of that QPU's queue.

This is "greedy, one at a time, in order of arrival", the same dispatch
style as in Fulginiti et al. (arXiv:2609.09980).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from hyqs.jobs import QuantumJob
from hyqs.resources import QPU


@dataclass
class DispatchState:
    """What a policy may look at when it decides.

    now:            current simulation time (the job's arrival time)
    assigned:       number of jobs sent to each QPU so far, by QPU name
    expected_free:  optional, by QPU name: when the QPU will have finished
                    everything already queued on it. The event engine fills
                    this in, because there a QPU's `free_at` only covers the
                    job running right now. If missing, `free_at` is used.
    """

    now: float = 0.0
    assigned: dict[str, int] = field(default_factory=dict)
    expected_free: dict[str, float] | None = None

    @property
    def total_assigned(self) -> int:
        return sum(self.assigned.values())

    def load_share(self, qpu_name: str) -> float:
        """Share of all jobs so far that went to this QPU (0 if none yet).

        This is s_d from Eq. 2 in the paper: assigned to d / total assigned.
        """
        total = self.total_assigned
        return self.assigned.get(qpu_name, 0) / total if total > 0 else 0.0

    def predicted_wait(self, qpu: QPU) -> float:
        """Seconds a job arriving now would wait before `qpu` is free."""
        free = qpu.free_at
        if self.expected_free is not None:
            free = self.expected_free.get(qpu.name, free)
        return max(0.0, free - self.now)


class Policy(ABC):
    """Base class for all scheduling policies."""

    name: str = "policy"

    @abstractmethod
    def choose(self, job: QuantumJob, qpus: list[QPU], state: DispatchState) -> QPU:
        """Return the QPU for `job`. `qpus` only contains QPUs that fit the job."""

    def reset(self) -> None:
        """Clear any internal state before a new simulation run."""
