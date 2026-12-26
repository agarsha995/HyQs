"""Fidelity-based scheduling policies.

BestFidelity
    Always send the job to the QPU with the highest expected fidelity.
    Ignores load and queues. (The paper calls the ground-truth version of
    this the "Oracle".)

PaperWeighted  (Eq. 3 in Fulginiti et al., arXiv:2609.09980)
    score(d) = w * fidelity(c, d) - (1 - w) * s_d
    where s_d is the share of jobs sent to QPU d so far (Eq. 2).
    w = 1: pure fidelity.  w = 0: least-loaded by job count.
    Note: the paper uses fidelities *predicted* by a neural network. Here we
    use our fidelity formula directly, which matches the paper's
    "GT-Weighted" variant (Eq. 3 with ground-truth fidelities).

WaitAware  (the extension in this project)
    score(d) = w * fidelity(c, d) - (1 - w) * delay(c, d) / time_scale
    where delay = predicted waiting time + runtime on d, i.e. how long from
    now until the job would be finished on that QPU.
    Why delay instead of job share: job share counts jobs but ignores how
    long they take, so ten short jobs and ten long jobs look the same.
    The delay uses the actual queue and the device speed.
    Why include the runtime: otherwise a slow device only looks bad when it
    already has a queue, even though every job it runs takes longer.
    time_scale (seconds) converts time into the same range as fidelity:
    with time_scale = 5, five seconds of extra delay weigh as much as a
    fidelity difference of 1.0 (before the w / 1 - w weights).

All policies break ties by the order of the QPU list.
"""

from __future__ import annotations

from hyqs.jobs import QuantumJob
from hyqs.models.fidelity import estimate_fidelity
from hyqs.models.runtime import estimate_qpu_runtime
from hyqs.resources import QPU
from hyqs.schedulers.base import DispatchState, Policy


def _check_weight(w: float) -> float:
    if not 0.0 <= w <= 1.0:
        raise ValueError("w must be between 0 and 1")
    return float(w)


class BestFidelity(Policy):
    name = "best_fidelity"

    def choose(self, job: QuantumJob, qpus: list[QPU], state: DispatchState) -> QPU:
        return max(qpus, key=lambda q: estimate_fidelity(job.circuit_for(q.name), q))


class PaperWeighted(Policy):
    def __init__(self, w: float) -> None:
        self.w = _check_weight(w)
        self.name = f"paper_w{self.w:.2f}"

    def score(self, job: QuantumJob, qpu: QPU, state: DispatchState) -> float:
        fidelity = estimate_fidelity(job.circuit_for(qpu.name), qpu)
        return self.w * fidelity - (1.0 - self.w) * state.load_share(qpu.name)

    def choose(self, job: QuantumJob, qpus: list[QPU], state: DispatchState) -> QPU:
        return max(qpus, key=lambda q: self.score(job, q, state))


class WaitAware(Policy):
    def __init__(self, w: float, time_scale: float = 5.0) -> None:
        self.w = _check_weight(w)
        if time_scale <= 0:
            raise ValueError("time_scale must be positive")
        self.time_scale = float(time_scale)
        self.name = f"wait_w{self.w:.2f}"

    def delay(self, job: QuantumJob, qpu: QPU, state: DispatchState) -> float:
        """Seconds from now until the job would finish on `qpu`."""
        return state.predicted_wait(qpu) + estimate_qpu_runtime(job.circuit_for(qpu.name), qpu)

    def score(self, job: QuantumJob, qpu: QPU, state: DispatchState) -> float:
        fidelity = estimate_fidelity(job.circuit_for(qpu.name), qpu)
        delay = self.delay(job, qpu, state)
        return self.w * fidelity - (1.0 - self.w) * delay / self.time_scale

    def choose(self, job: QuantumJob, qpus: list[QPU], state: DispatchState) -> QPU:
        return max(qpus, key=lambda q: self.score(job, q, state))
