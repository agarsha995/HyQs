from pathlib import Path

import pytest

from hyqs.config import load_system
from hyqs.engine import Engine, EngineScheduler
from hyqs.jobs import ClassicalJob, CircuitSpec, QuantumJob
from hyqs.metrics import summarize
from hyqs.resources import CPUNode, ResourceKind
from hyqs.runtimes import default_fidelity, default_runtime
from hyqs.schedulers import BestFidelity, PaperWeighted, QueueDispatch, RoundRobin, WaitAware
from hyqs.simulator import simulate
from hyqs.workload import WorkloadConfig, generate_quantum_jobs

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "three_qpus.yaml"


def nodes(n):
    return [CPUNode(f"n{i}", power_idle_w=100, power_busy_w=300, cores=32) for i in range(n)]


def cjob(i, t, runtime, cores=1):
    return ClassicalJob(i, t, runtime=runtime, requested_time=runtime, cores=cores)


class FCFS(EngineScheduler):
    """Start waiting jobs in order on any free node; one node per job."""
    name = "fcfs"

    def select(self, engine):
        starts, free = [], engine.free_resources()
        for job in list(engine.waiting):
            if not free:
                break
            starts.append((job, [free.pop(0)]))
        return starts


class TwoNodes(EngineScheduler):
    """Every job needs two nodes at once."""
    name = "two_nodes"

    def select(self, engine):
        free = engine.free_resources()
        if engine.waiting and len(free) >= 2:
            return [(engine.waiting[0], free[:2])]
        return []


def run(jobs, resources, scheduler, fidelity=False):
    return Engine(resources, scheduler, default_runtime,
                  default_fidelity if fidelity else None).run(jobs)


# --- basic event handling ---------------------------------------------------

def test_fifo_on_one_node():
    result = run([cjob(0, 0, 5), cjob(1, 0, 3), cjob(2, 1, 2)], nodes(1), FCFS())
    starts = {r.job_id: (r.start_time, r.end_time) for r in result.records}
    assert starts == {0: (0, 5), 1: (5, 8), 2: (8, 10)}


def test_parallel_nodes():
    result = run([cjob(0, 0, 5), cjob(1, 0, 3)], nodes(2), FCFS())
    assert all(r.wait_time == 0 for r in result.records)
    assert {r.resources for r in result.records} == {("n0",), ("n1",)}


def test_finish_processed_before_arrival_at_same_time():
    # Job 0 ends at t=5 exactly when job 1 arrives: job 1 starts at once
    result = run([cjob(0, 0, 5), cjob(1, 5, 1)], nodes(1), FCFS())
    assert result.records[1].start_time == 5
    assert result.records[1].wait_time == 0


def test_job_on_several_nodes():
    result = run([cjob(0, 0, 4), cjob(1, 0, 4)], nodes(3), TwoNodes())
    first, second = result.records
    assert len(first.resources) == 2
    assert second.start_time == 4  # only one node left free while job 0 runs


def test_idle_gap_between_jobs():
    result = run([cjob(0, 0, 1), cjob(1, 10, 1)], nodes(1), FCFS())
    assert result.records[1].start_time == 10
    assert result.resources[0].busy_time == 2


def test_inputs_not_modified_and_engine_reusable():
    jobs, res = [cjob(0, 0, 2), cjob(1, 0, 2)], nodes(1)
    engine = Engine(res, FCFS(), default_runtime)
    a, b = engine.run(jobs), engine.run(jobs)
    assert [r.end_time for r in a.records] == [r.end_time for r in b.records] == [2, 4]
    assert jobs[0].start_time is None and res[0].busy_time == 0


# --- the engine checks scheduler decisions ---------------------------------

class StartBusy(EngineScheduler):
    name = "bad_busy"

    def select(self, engine):
        if engine.waiting:
            return [(engine.waiting[0], [engine.resources[0]])]  # even if busy
        return []


class NeverStart(EngineScheduler):
    name = "lazy"

    def select(self, engine):
        return []


def test_starting_on_busy_resource_rejected():
    with pytest.raises(RuntimeError, match="busy"):
        run([cjob(0, 0, 5), cjob(1, 1, 5)], nodes(1), StartBusy())


def test_jobs_left_waiting_detected():
    with pytest.raises(RuntimeError, match="waiting forever"):
        run([cjob(0, 0, 1)], nodes(1), NeverStart())


def test_duplicate_resource_names_rejected():
    with pytest.raises(ValueError):
        Engine([CPUNode("x", power_idle_w=1, power_busy_w=2)] * 2, FCFS(), default_runtime)


# --- the engine reproduces Experiment 1 exactly -----------------------------

def experiment1_policies(qpus):
    return [RoundRobin([q.name for q in qpus]), BestFidelity(),
            PaperWeighted(0.5), WaitAware(0.5), WaitAware(0.9)]


@pytest.mark.parametrize("index", range(5))
def test_engine_matches_mini_simulator(index):
    qpus = load_system(CONFIG).of_kind(ResourceKind.QPU)
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=300, arrival_rate=3.0), seed=7)
    old = simulate(jobs, qpus, experiment1_policies(qpus)[index])
    new = run(jobs, qpus, QueueDispatch(experiment1_policies(qpus)[index]), fidelity=True)
    assert [r.qpu for r in old.records] == [r.qpu for r in new.records]
    for a, b in zip(old.records, new.records):
        assert b.start_time == pytest.approx(a.start_time)
        assert b.end_time == pytest.approx(a.end_time)
        assert b.fidelity == pytest.approx(a.fidelity)
    s_old, s_new = summarize(old), summarize(new)
    for key in ("mean_fidelity", "mean_wait", "p95_wait", "makespan", "load_cv", "energy_kwh"):
        assert s_new[key] == pytest.approx(s_old[key])


def test_quantum_job_needs_exactly_one_qpu():
    qpus = load_system(CONFIG).of_kind(ResourceKind.QPU)
    job = QuantumJob(0, 0, circuit=CircuitSpec(num_qubits=3, depth=2, num_1q_gates=2, num_2q_gates=1))
    with pytest.raises(ValueError):
        default_runtime(job, qpus[:2])
