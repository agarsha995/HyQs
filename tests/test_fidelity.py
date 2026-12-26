import pytest

from hyqs.jobs import CircuitSpec
from hyqs.models.fidelity import SIMULATOR_FIDELITY, estimate_fidelity
from hyqs.resources import QPU


def make_qpu(**overrides):
    params = dict(
        name="qpu", power_idle_w=1, power_busy_w=2, num_qubits=20,
        single_qubit_error=0.001, two_qubit_error=0.01, readout_error=0.02,
    )
    params.update(overrides)
    return QPU(**params)


def make_circuit(**overrides):
    params = dict(num_qubits=5, depth=10, num_1q_gates=40, num_2q_gates=20, shots=1000)
    params.update(overrides)
    return CircuitSpec(**params)


def test_matches_hand_calculation():
    # 0.999^40 * 0.99^20 * 0.98^5
    expected = 0.999 ** 40 * 0.99 ** 20 * 0.98 ** 5
    assert estimate_fidelity(make_circuit(), make_qpu()) == pytest.approx(expected)


def test_example_from_summary():
    # 100 two-qubit gates at 99% success each: about 37%
    circuit = make_circuit(num_1q_gates=0, num_2q_gates=100)
    qpu = make_qpu(two_qubit_error=0.01, readout_error=0.0)
    assert estimate_fidelity(circuit, qpu) == pytest.approx(0.366, abs=1e-3)


def test_perfect_device_gives_one():
    qpu = make_qpu(single_qubit_error=0, two_qubit_error=0, readout_error=0)
    assert estimate_fidelity(make_circuit(), qpu) == 1.0


def test_more_gates_lower_fidelity():
    qpu = make_qpu()
    small = estimate_fidelity(make_circuit(num_2q_gates=10), qpu)
    large = estimate_fidelity(make_circuit(num_2q_gates=100), qpu)
    assert large < small


def test_better_device_higher_fidelity():
    circuit = make_circuit()
    good = estimate_fidelity(circuit, make_qpu(two_qubit_error=0.005))
    bad = estimate_fidelity(circuit, make_qpu(two_qubit_error=0.02))
    assert good > bad


def test_routing_overhead_lowers_fidelity():
    circuit, qpu = make_circuit(), make_qpu()
    assert estimate_fidelity(circuit, qpu, extra_2q_gates=9) < estimate_fidelity(circuit, qpu)


def test_measured_qubits():
    circuit, qpu = make_circuit(), make_qpu()
    none_measured = estimate_fidelity(circuit, qpu, measured_qubits=0)
    all_measured = estimate_fidelity(circuit, qpu)
    assert all_measured == pytest.approx(none_measured * 0.98 ** 5)


def test_large_circuit_stays_in_range():
    circuit = make_circuit(num_qubits=20, depth=5000, num_1q_gates=50000, num_2q_gates=20000)
    f = estimate_fidelity(circuit, make_qpu())
    assert 0.0 <= f < 1e-50


def test_too_many_qubits_rejected():
    with pytest.raises(ValueError):
        estimate_fidelity(make_circuit(num_qubits=21), make_qpu(num_qubits=20))


@pytest.mark.parametrize("kwargs", [dict(extra_2q_gates=-1), dict(measured_qubits=6)])
def test_invalid_arguments_rejected(kwargs):
    with pytest.raises(ValueError):
        estimate_fidelity(make_circuit(), make_qpu(), **kwargs)


def test_simulator_is_exact():
    assert SIMULATOR_FIDELITY == 1.0
