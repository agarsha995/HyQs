from pathlib import Path

import pytest

from hyqs.config import load_system
from hyqs.jobs import CircuitSpec
from hyqs.models.runtime import estimate_qpu_runtime, shot_time_us
from hyqs.resources import QPU, ResourceKind


def make_qpu(**overrides):
    params = dict(
        name="qpu", power_idle_w=1, power_busy_w=2, num_qubits=20,
        gate_time_1q_us=0.05, gate_time_2q_us=0.3, readout_time_us=1.0,
        shot_overhead_us=100.0, job_overhead_s=0.5,
    )
    params.update(overrides)
    return QPU(**params)


def make_circuit(**overrides):
    params = dict(num_qubits=5, depth=40, num_1q_gates=100, num_2q_gates=20, shots=1000)
    params.update(overrides)
    return CircuitSpec(**params)


def test_shot_time_hand_calculation():
    # f_2q = 20 / 40 = 0.5 -> layers = 40 * (0.5*0.3 + 0.5*0.05) = 7.0 us
    # shot = 7.0 + 1.0 readout + 100 overhead = 108.0 us
    assert shot_time_us(make_circuit(), make_qpu()) == pytest.approx(108.0)


def test_runtime_hand_calculation():
    # 0.5 s setup + 1000 shots * 108 us = 0.5 + 0.108
    assert estimate_qpu_runtime(make_circuit(), make_qpu()) == pytest.approx(0.608)


def test_no_2q_gates_uses_1q_time():
    circuit = make_circuit(num_2q_gates=0)
    assert shot_time_us(circuit, make_qpu()) == pytest.approx(40 * 0.05 + 1.0 + 100.0)


def test_many_2q_gates_cap_at_every_layer():
    few = shot_time_us(make_circuit(num_2q_gates=40), make_qpu())
    many = shot_time_us(make_circuit(num_2q_gates=400), make_qpu())
    assert few == many == pytest.approx(40 * 0.3 + 1.0 + 100.0)


def test_more_shots_take_longer():
    qpu = make_qpu()
    assert estimate_qpu_runtime(make_circuit(shots=4000), qpu) > estimate_qpu_runtime(make_circuit(shots=100), qpu)


def test_runtime_scales_linearly_with_shots():
    qpu = make_qpu(job_overhead_s=0.0)
    one = estimate_qpu_runtime(make_circuit(shots=1000), qpu)
    four = estimate_qpu_runtime(make_circuit(shots=4000), qpu)
    assert four == pytest.approx(4 * one)


def test_too_many_qubits_rejected():
    with pytest.raises(ValueError):
        estimate_qpu_runtime(make_circuit(num_qubits=21), make_qpu(num_qubits=20))


def test_negative_times_rejected():
    with pytest.raises(ValueError):
        make_qpu(gate_time_2q_us=-0.1)


def test_fast_26_is_fastest_in_config():
    pool = load_system(Path(__file__).resolve().parent.parent / "configs" / "three_qpus.yaml")
    qpus = {q.name: q for q in pool.of_kind(ResourceKind.QPU)}
    circuit = make_circuit(num_qubits=15, depth=60, num_1q_gates=300, num_2q_gates=120, shots=4000)
    times = {name: estimate_qpu_runtime(circuit, q) for name, q in qpus.items()}
    assert min(times, key=times.get) == "fast_26"
    assert max(times, key=times.get) == "precise_20"
