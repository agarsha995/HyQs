import pytest

from hyqs.jobs import (
    CircuitSpec, ClassicalJob, HybridJob, JobState, JobType, QuantumJob,
)


def small_circuit(**overrides):
    params = dict(num_qubits=5, depth=10, num_1q_gates=20, num_2q_gates=8, shots=1000)
    params.update(overrides)
    return CircuitSpec(**params)


def test_job_types_are_set_automatically():
    assert ClassicalJob(1, 0, runtime=10, requested_time=20).job_type is JobType.CLASSICAL
    assert QuantumJob(2, 0, circuit=small_circuit()).job_type is JobType.QUANTUM
    assert HybridJob(3, 0, circuit=small_circuit()).job_type is JobType.HYBRID


def test_job_lifecycle_and_times():
    job = ClassicalJob(1, submit_time=100, runtime=50, requested_time=60)
    assert job.state is JobState.PENDING
    assert job.wait_time is None

    job.start(130, ["cpu0"])
    assert job.state is JobState.RUNNING
    assert job.wait_time == 30
    assert job.assigned_to == ["cpu0"]

    job.finish(180)
    assert job.state is JobState.DONE
    assert job.turnaround_time == 80


def test_cannot_start_before_submit():
    job = ClassicalJob(1, submit_time=100, runtime=10, requested_time=10)
    with pytest.raises(ValueError):
        job.start(50, ["cpu0"])


def test_cannot_start_twice_or_finish_pending():
    job = ClassicalJob(1, submit_time=0, runtime=10, requested_time=10)
    with pytest.raises(RuntimeError):
        job.finish(10)
    job.start(0, ["cpu0"])
    with pytest.raises(RuntimeError):
        job.start(1, ["cpu1"])


def test_classical_needs_gpu():
    assert ClassicalJob(1, 0, runtime=1, requested_time=1, gpus=2).needs_gpu
    assert not ClassicalJob(2, 0, runtime=1, requested_time=1).needs_gpu


def test_hybrid_total_classical_time():
    job = HybridJob(1, 0, circuit=small_circuit(), iterations=50, classical_time_per_iter=2.0)
    assert job.total_classical_time == 100.0


def test_quantum_job_requires_circuit():
    with pytest.raises(ValueError):
        QuantumJob(1, 0)


@pytest.mark.parametrize("overrides", [
    dict(num_qubits=0),
    dict(depth=0),
    dict(shots=0),
    dict(num_1q_gates=-1),
    dict(num_qubits=1, num_2q_gates=1),
])
def test_invalid_circuit_rejected(overrides):
    with pytest.raises(ValueError):
        small_circuit(**overrides)


def test_invalid_hybrid_rejected():
    with pytest.raises(ValueError):
        HybridJob(1, 0, circuit=small_circuit(), iterations=0)
