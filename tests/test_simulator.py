from pathlib import Path

import pytest

from hyqs.config import load_system
from hyqs.jobs import CircuitSpec, QuantumJob
from hyqs.metrics import summarize
from hyqs.models import estimate_qpu_runtime
from hyqs.resources import QPU, ResourceKind
from hyqs.schedulers import DispatchState, Policy, RoundRobin
from hyqs.simulator import simulate
from hyqs.workload import WorkloadConfig, generate_quantum_jobs

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "three_qpus.yaml"


def three_qpus():
    return load_system(CONFIG).of_kind(ResourceKind.QPU)


def make_qpu(name, qubits=20):
    return QPU(name, power_idle_w=10, power_busy_w=20, num_qubits=qubits,
               shot_overhead_us=0, readout_time_us=0, gate_time_1q_us=0,
               gate_time_2q_us=0, job_overhead_s=1.0)  # every job takes exactly 1 s


def job(i, t, qubits=5):
    return QuantumJob(i, t, circuit=CircuitSpec(num_qubits=qubits, depth=5,
                                                num_1q_gates=10, num_2q_gates=4))


class AlwaysFirst(Policy):
    name = "always_first"

    def choose(self, job, qpus, state):
        return qpus[0]


def test_queue_on_one_qpu():
    # Three jobs at t=0 on one QPU, 1 s each: they run 0-1, 1-2, 2-3
    result = simulate([job(0, 0), job(1, 0), job(2, 0)], [make_qpu("a")], AlwaysFirst())
    assert [r.start_time for r in result.records] == [0, 1, 2]
    assert [r.wait_time for r in result.records] == [0, 1, 2]


def test_no_wait_when_qpu_free():
    result = simulate([job(0, 0), job(1, 5)], [make_qpu("a")], AlwaysFirst())
    assert result.records[1].start_time == 5
    assert result.records[1].wait_time == 0


def test_round_robin_alternates():
    qpus = [make_qpu("a"), make_qpu("b")]
    result = simulate([job(i, 0) for i in range(4)], qpus, RoundRobin(["a", "b"]))
    assert [r.qpu for r in result.records] == ["a", "b", "a", "b"]
    assert all(r.wait_time in (0, 1) for r in result.records)


def test_round_robin_skips_too_small_qpu():
    qpus = [make_qpu("small", qubits=10), make_qpu("big", qubits=30)]
    jobs = [job(0, 0, qubits=20), job(1, 0, qubits=20)]
    result = simulate(jobs, qpus, RoundRobin(["small", "big"]))
    assert [r.qpu for r in result.records] == ["big", "big"]


def test_policy_only_sees_fitting_qpus():
    seen = []

    class Spy(AlwaysFirst):
        def choose(self, job, qpus, state):
            seen.append({q.name for q in qpus})
            return qpus[0]

    simulate([job(0, 0, qubits=25)], three_qpus(), Spy())
    assert seen == [{"fast_26", "balanced_27"}]


def test_job_too_large_for_all_rejected():
    with pytest.raises(ValueError):
        simulate([job(0, 0, qubits=30)], three_qpus(), AlwaysFirst())


def test_inputs_not_modified():
    qpus = three_qpus()
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=20), seed=1)
    simulate(jobs, qpus, RoundRobin([q.name for q in qpus]))
    assert all(q.free_at == 0 and q.busy_time == 0 for q in qpus)
    assert all(j.start_time is None for j in jobs)


def test_runtime_and_fidelity_recorded():
    qpus = three_qpus()
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=30), seed=2)
    result = simulate(jobs, qpus, RoundRobin([q.name for q in qpus]))
    by_name = {q.name: q for q in qpus}
    for rec, j in zip(result.records, jobs):
        assert rec.runtime == pytest.approx(estimate_qpu_runtime(j.circuit, by_name[rec.qpu]))
        assert 0 <= rec.fidelity <= 1


def test_dispatch_state_helpers():
    state = DispatchState(now=10, assigned={"a": 3, "b": 1})
    assert state.load_share("a") == 0.75
    assert DispatchState().load_share("a") == 0.0
    q = make_qpu("a")
    q.free_at = 12.5
    assert state.predicted_wait(q) == 2.5
    q.free_at = 5
    assert state.predicted_wait(q) == 0.0


def test_summary_metrics():
    qpus = [make_qpu("a"), make_qpu("b")]
    result = simulate([job(i, 0) for i in range(4)], qpus, RoundRobin(["a", "b"]))
    s = summarize(result)
    assert s["jobs"] == 4
    assert s["makespan"] == 2
    assert s["mean_wait"] == 0.5
    assert s["max_wait"] == 1
    assert s["job_share"] == {"a": 0.5, "b": 0.5}
    assert s["load_cv"] == 0.0
    assert s["utilisation"] == {"a": 1.0, "b": 1.0}
    # both QPUs busy 2 s at 20 W = 80 J
    assert s["energy_kwh"] == pytest.approx(80 / 3.6e6)


def test_full_run_on_generated_workload():
    qpus = three_qpus()
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=300, arrival_rate=3.0), seed=3)
    s = summarize(simulate(jobs, qpus, RoundRobin([q.name for q in qpus])))
    assert s["jobs"] == 300
    assert 0 < s["mean_fidelity"] < 1
    assert s["mean_wait"] >= 0
    assert sum(s["job_share"].values()) == pytest.approx(1.0)
