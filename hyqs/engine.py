"""Discrete-event simulation engine.

Why an event engine
-------------------
The mini simulator in `simulator.py` places every job the moment it arrives,
on one QPU, in a fixed queue. That is exact for Experiment 1, but it cannot
express what the rest of HyQS needs:

* backfilling (EASY): a later, short job may jump ahead if it does not delay
  the first job in the queue. The decision depends on what finishes when.
* jobs that need several nodes at once (classical HPC jobs).
* decisions made when a resource becomes free, not only at arrival.
* events that are not jobs at all, such as QPU calibration (later).

How it works
------------
Time jumps from event to event. Events are kept in a priority queue sorted
by time:

    ARRIVAL   a job is submitted
    FINISH    a running job ends and its resources become free

Loop:
    take the earliest event
    ARRIVAL -> tell the scheduler (scheduler.on_arrival)
    FINISH  -> free the resources, record the job (scheduler.on_finish)
    then ask the scheduler which waiting jobs to start now (scheduler.select)
    start them and add their FINISH events

If a FINISH and an ARRIVAL happen at the same time, the FINISH is processed
first, so the arriving job already sees the freed resource.

The engine knows nothing about policies. A scheduler only decides; the
engine checks every decision (the job must be waiting, the resources free)
and keeps time and records.
"""

from __future__ import annotations

import copy
import heapq
import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum

from hyqs.jobs import Job
from hyqs.resources import Resource


class EventKind(IntEnum):
    # Lower value = processed first when two events have the same time
    FINISH = 0
    ARRIVAL = 1


@dataclass(order=True)
class Event:
    time: float
    kind: EventKind
    seq: int                         # keeps events with equal time in creation order
    job: Job = field(compare=False)


@dataclass(frozen=True)
class RunRecord:
    """What happened to one job."""

    job_id: int
    job_type: str
    resources: tuple[str, ...]
    submit_time: float
    start_time: float
    end_time: float
    fidelity: float | None = None    # only for quantum jobs

    @property
    def qpu(self) -> str:
        """Name of the (first) resource; matches simulator.JobRecord."""
        return self.resources[0]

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
class EngineResult:
    policy: str
    records: list[RunRecord]
    resources: list[Resource]

    @property
    def qpus(self) -> list[Resource]:
        """Alias so metrics.summarize can read engine results too."""
        return self.resources


class EngineScheduler(ABC):
    """Decides which waiting jobs start, and where.

    on_arrival: called when a job arrives. The default puts it in the
                shared waiting list `engine.waiting`.
    on_finish:  called after a job ended and its resources were freed.
    select:     called after every event. Returns the jobs to start right
                now, each with the list of resources it should run on.
    """

    name: str = "scheduler"

    def reset(self) -> None:
        """Clear internal state before a new run."""

    def on_arrival(self, job: Job, engine: "Engine") -> None:
        engine.waiting.append(job)

    def on_finish(self, job: Job, engine: "Engine") -> None:
        """Hook for schedulers that track running jobs."""

    @abstractmethod
    def select(self, engine: "Engine") -> list[tuple[Job, list[Resource]]]:
        """Jobs to start now, as (job, resources)."""


RuntimeFn = Callable[[Job, list[Resource]], float]
FidelityFn = Callable[[Job, list[Resource]], float | None]


class Engine:
    def __init__(
        self,
        resources: list[Resource],
        scheduler: EngineScheduler,
        runtime_fn: RuntimeFn,
        fidelity_fn: FidelityFn | None = None,
    ) -> None:
        if not resources:
            raise ValueError("need at least one resource")
        names = [r.name for r in resources]
        if len(names) != len(set(names)):
            raise ValueError("resource names must be unique")
        self._template = resources
        self.scheduler = scheduler
        self.runtime_fn = runtime_fn
        self.fidelity_fn = fidelity_fn
        self._reset_state()

    # -- state -------------------------------------------------------------

    def _reset_state(self) -> None:
        self.resources: list[Resource] = copy.deepcopy(self._template)
        for r in self.resources:
            r.free_at = 0.0
            r.busy_time = 0.0
        self.by_name = {r.name: r for r in self.resources}
        self.now = 0.0
        self.waiting: list[Job] = []
        self.running: dict[int, tuple[Job, list[Resource]]] = {}
        self._busy: set[str] = set()
        self._events: list[Event] = []
        self._seq = itertools.count()
        self.records: list[RunRecord] = []

    def is_free(self, resource: Resource) -> bool:
        return resource.name not in self._busy

    def free_resources(self, kind=None) -> list[Resource]:
        """Free resources (optionally of one ResourceKind), in list order."""
        return [r for r in self.resources
                if r.name not in self._busy and (kind is None or r.kind == kind)]

    def _push(self, time: float, kind: EventKind, job: Job) -> None:
        heapq.heappush(self._events, Event(time, kind, next(self._seq), job))

    # -- starting and finishing jobs ---------------------------------------

    def _start(self, job: Job, resources: list[Resource]) -> None:
        if job not in self.waiting:
            raise RuntimeError(f"{self.scheduler.name}: job {job.job_id} is not waiting")
        if not resources:
            raise RuntimeError(f"{self.scheduler.name}: job {job.job_id} got no resources")
        if len({r.name for r in resources}) != len(resources):
            raise RuntimeError(f"{self.scheduler.name}: job {job.job_id} got a resource twice")
        for r in resources:
            if r.name not in self.by_name or self.by_name[r.name] is not r:
                raise RuntimeError(f"{self.scheduler.name}: unknown resource {r.name}")
            if not self.is_free(r):
                raise RuntimeError(f"{self.scheduler.name}: {r.name} is busy, cannot start job {job.job_id}")

        runtime = self.runtime_fn(job, resources)
        if runtime < 0:
            raise ValueError(f"negative runtime for job {job.job_id}")
        self.waiting.remove(job)
        for r in resources:
            r.allocate(self.now, runtime)
            self._busy.add(r.name)
        job.start(self.now, [r.name for r in resources])
        self.running[job.job_id] = (job, resources)
        self._push(self.now + runtime, EventKind.FINISH, job)

    def _finish(self, job: Job) -> None:
        job_, resources = self.running.pop(job.job_id)
        for r in resources:
            self._busy.discard(r.name)
        job.finish(self.now)
        fidelity = self.fidelity_fn(job, resources) if self.fidelity_fn else None
        self.records.append(RunRecord(
            job_id=job.job_id,
            job_type=job.job_type.value,
            resources=tuple(r.name for r in resources),
            submit_time=job.submit_time,
            start_time=job.start_time,
            end_time=job.end_time,
            fidelity=fidelity,
        ))

    # -- main loop ---------------------------------------------------------

    def run(self, jobs: list[Job]) -> EngineResult:
        """Simulate `jobs` until all have finished. Inputs are not modified."""
        self._reset_state()
        self.scheduler.reset()
        jobs = sorted(copy.deepcopy(jobs), key=lambda j: (j.submit_time, j.job_id))
        for job in jobs:
            self._push(job.submit_time, EventKind.ARRIVAL, job)

        while self._events:
            event = heapq.heappop(self._events)
            self.now = event.time
            if event.kind is EventKind.ARRIVAL:
                self.scheduler.on_arrival(event.job, self)
            else:
                self._finish(event.job)
                self.scheduler.on_finish(event.job, self)
            for job, resources in self.scheduler.select(self):
                self._start(job, resources)

        if self.waiting:
            ids = [j.job_id for j in self.waiting]
            raise RuntimeError(f"{self.scheduler.name} left jobs waiting forever: {ids[:10]}")

        self.records.sort(key=lambda r: r.job_id)
        return EngineResult(policy=self.scheduler.name, records=self.records, resources=self.resources)
