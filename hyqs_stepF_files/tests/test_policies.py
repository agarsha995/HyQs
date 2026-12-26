from pathlib import Path

import pytest

from hyqs.config import load_system
from hyqs.jobs import CircuitSpec, QuantumJob
from hyqs.metrics import summarize
from hyqs.models import estimate_fidelity, estimate_qpu_runtime
from hyqs.resources import ResourceKind
from hyqs.schedulers import BestFidelity, DispatchState, PaperWeighted, RoundRobin, WaitAware
from hyqs.simulator import simulate
from hyqs.workload import WorkloadConfig, generate_quantum_jobs

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "three_qpus.yaml"


def qpus():
    return load_system(CONFIG).of_kind(ResourceKind.QPU)


def by_name(qs):
    return {q.name: q for q in qs}


def dense_job(i=0, t=0.0):
    # Small circuit with many 2q gates: precise_20 has the best fidelity
    return QuantumJob(i, t, circuit=CircuitSpec(num_qubits=10, depth=50,
                                                num_1q_gates=100, num_2q_gates=80, shots=1000))


def fresh_state(qs, now=0.0):
    return DispatchState(now=now, assigned={q.name: 0 for q in qs})


# --- BestFidelity -----------------------------------------------------------

def test_best_fidelity_picks_highest():
    qs = qpus()
    assert BestFidelity().choose(dense_job(), qs, fresh_state(qs)).name == "precise_20"


def test_best_fidelity_ignores_queue():
    qs = qpus()
    by_name(qs)["precise_20"].free_at = 1000.0  # very long queue
    assert BestFidelity().choose(dense_job(), qs, fresh_state(qs)).name == "precise_20"


# --- PaperWeighted ----------------------------------------------------------

def test_paper_w1_equals_best_fidelity():
    qs = qpus()
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=100), seed=1)
    a = simulate(jobs, qs, BestFidelity())
    b = simulate(jobs, qs, PaperWeighted(1.0))
    assert [r.qpu for r in a.records] == [r.qpu for r in b.records]


def test_paper_score_formula():
    qs = qpus()
    state = DispatchState(assigned={"precise_20": 3, "fast_26": 1, "balanced_27": 0})
    q = by_name(qs)["precise_20"]
    expected = 0.6 * estimate_fidelity(dense_job().circuit, q) - 0.4 * 0.75
    assert PaperWeighted(0.6).score(dense_job(), q, state) == pytest.approx(expected)


def test_paper_moves_away_from_overused_qpu():
    qs = qpus()
    state = DispatchState(assigned={"precise_20": 10, "fast_26": 0, "balanced_27": 0})
    assert PaperWeighted(0.5).choose(dense_job(), qs, state).name != "precise_20"


def test_paper_w0_balances_counts():
    qs = qpus()
    small = WorkloadConfig(num_jobs=300, max_qubits=20)  # every job fits every QPU
    jobs = generate_quantum_jobs(small, seed=2)
    s = summarize(simulate(jobs, qs, PaperWeighted(0.0)))
    assert s["load_cv"] < 0.01


# --- WaitAware --------------------------------------------------------------

def test_wait_w1_equals_best_fidelity():
    qs = qpus()
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=100), seed=3)
    a = simulate(jobs, qs, BestFidelity())
    b = simulate(jobs, qs, WaitAware(1.0))
    assert [r.qpu for r in a.records] == [r.qpu for r in b.records]


def test_wait_score_formula():
    qs = qpus()
    q = by_name(qs)["fast_26"]
    q.free_at = 3.0
    state = fresh_state(qs, now=1.0)
    job = dense_job()
    delay = 2.0 + estimate_qpu_runtime(job.circuit, q)
    expected = 0.7 * estimate_fidelity(job.circuit, q) - 0.3 * delay / 5.0
    assert WaitAware(0.7).score(job, q, state) == pytest.approx(expected)


def test_wait_aware_avoids_long_queue():
    qs = qpus()
    by_name(qs)["precise_20"].free_at = 30.0  # 30 s queue on the best device
    assert WaitAware(0.5).choose(dense_job(), qs, fresh_state(qs)).name != "precise_20"


def test_wait_aware_uses_best_device_when_idle():
    qs = qpus()
    assert WaitAware(0.9).choose(dense_job(), qs, fresh_state(qs)).name == "precise_20"


def test_wait_w0_picks_earliest_finish():
    qs = qpus()
    job = dense_job()
    state = fresh_state(qs)
    chosen = WaitAware(0.0).choose(job, qs, state)
    finish = {q.name: estimate_qpu_runtime(job.circuit, q) for q in qs}
    assert chosen.name == min(finish, key=finish.get) == "fast_26"


# --- Validation and full runs -----------------------------------------------

@pytest.mark.parametrize("make", [
    lambda: PaperWeighted(-0.1), lambda: PaperWeighted(1.1),
    lambda: WaitAware(1.5), lambda: WaitAware(0.5, time_scale=0),
])
def test_invalid_parameters_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_policy_names():
    assert PaperWeighted(0.5).name == "paper_w0.50"
    assert WaitAware(0.25).name == "wait_w0.25"


def test_fidelity_policies_beat_round_robin_on_fidelity():
    qs = qpus()
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=400, arrival_rate=3.0), seed=4)
    rr = summarize(simulate(jobs, qs, RoundRobin([q.name for q in qs])))
    best = summarize(simulate(jobs, qs, BestFidelity()))
    assert best["mean_fidelity"] > rr["mean_fidelity"]


def test_wait_aware_waits_less_than_best_fidelity():
    qs = qpus()
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=400, arrival_rate=3.0), seed=5)
    best = summarize(simulate(jobs, qs, BestFidelity()))
    wait = summarize(simulate(jobs, qs, WaitAware(0.5)))
    assert wait["mean_wait"] < best["mean_wait"]
