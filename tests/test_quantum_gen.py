import pytest

from hyqs.jobs import JobType
from hyqs.workload import WorkloadConfig, generate_quantum_jobs


def test_number_and_type_of_jobs():
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=50), seed=1)
    assert len(jobs) == 50
    assert all(j.job_type is JobType.QUANTUM for j in jobs)
    assert [j.job_id for j in jobs] == list(range(50))


def test_arrivals_are_increasing_and_positive():
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=200), seed=2)
    times = [j.submit_time for j in jobs]
    assert times[0] > 0
    assert all(a < b for a, b in zip(times, times[1:]))


def test_same_seed_gives_same_workload():
    config = WorkloadConfig(num_jobs=100)
    a = generate_quantum_jobs(config, seed=42)
    b = generate_quantum_jobs(config, seed=42)
    assert [(j.submit_time, j.circuit) for j in a] == [(j.submit_time, j.circuit) for j in b]


def test_different_seed_gives_different_workload():
    config = WorkloadConfig(num_jobs=100)
    a = generate_quantum_jobs(config, seed=1)
    b = generate_quantum_jobs(config, seed=2)
    assert [j.circuit for j in a] != [j.circuit for j in b]


def test_average_arrival_rate():
    config = WorkloadConfig(num_jobs=5000, arrival_rate=10.0)
    jobs = generate_quantum_jobs(config, seed=3)
    observed_rate = len(jobs) / jobs[-1].submit_time
    assert observed_rate == pytest.approx(10.0, rel=0.05)


def test_circuits_respect_limits():
    config = WorkloadConfig(num_jobs=1000, min_qubits=3, max_qubits=12, min_depth=10, max_depth=20)
    for job in generate_quantum_jobs(config, seed=4):
        c = job.circuit
        assert 3 <= c.num_qubits <= 12
        assert 10 <= c.depth <= 20
        assert c.num_1q_gates <= c.depth * c.num_qubits
        assert c.num_2q_gates <= c.depth * (c.num_qubits // 2)
        assert c.shots in config.shots_choices


def test_workload_has_variety():
    jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=500), seed=5)
    qubits = {j.circuit.num_qubits for j in jobs}
    # Both small circuits (fit every device) and large ones (need 26+ qubits)
    assert min(qubits) <= 5
    assert max(qubits) >= 26
    densities = [j.circuit.num_2q_gates / (j.circuit.depth * (j.circuit.num_qubits // 2)) for j in jobs]
    assert min(densities) < 0.2 and max(densities) > 0.5


@pytest.mark.parametrize("kwargs", [
    dict(num_jobs=0),
    dict(arrival_rate=0),
    dict(min_qubits=1),
    dict(min_qubits=10, max_qubits=5),
    dict(min_depth=0),
    dict(density_2q=(0.5, 0.2)),
    dict(density_1q=(0.0, 1.5)),
    dict(shots_choices=()),
])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        WorkloadConfig(**kwargs)
