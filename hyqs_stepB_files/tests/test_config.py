from pathlib import Path

import pytest

from hyqs.config import load_system, resource_from_dict
from hyqs.jobs import CircuitSpec
from hyqs.models.fidelity import estimate_fidelity
from hyqs.resources import QPU, ResourceKind

THREE_QPUS = Path(__file__).resolve().parent.parent / "configs" / "three_qpus.yaml"


@pytest.fixture
def qpus():
    pool = load_system(THREE_QPUS)
    return {q.name: q for q in pool.of_kind(ResourceKind.QPU)}


def test_three_qpus_loaded(qpus):
    assert set(qpus) == {"precise_20", "fast_26", "balanced_27"}
    assert qpus["precise_20"].num_qubits == 20
    assert qpus["fast_26"].num_qubits == 26
    assert qpus["balanced_27"].num_qubits == 27
    assert all(isinstance(q, QPU) for q in qpus.values())


def best_device(circuit, qpus):
    usable = [q for q in qpus.values() if q.can_run(circuit.num_qubits)]
    return max(usable, key=lambda q: estimate_fidelity(circuit, q)).name


def test_precise_wins_for_small_circuit_with_many_2q_gates(qpus):
    circuit = CircuitSpec(num_qubits=10, depth=50, num_1q_gates=100, num_2q_gates=80)
    assert best_device(circuit, qpus) == "precise_20"


def test_balanced_wins_for_wide_shallow_circuit(qpus):
    # Few two-qubit gates, many measured qubits: readout quality decides.
    circuit = CircuitSpec(num_qubits=18, depth=4, num_1q_gates=36, num_2q_gates=5)
    assert best_device(circuit, qpus) == "balanced_27"


def test_only_two_devices_fit_25_qubits(qpus):
    circuit = CircuitSpec(num_qubits=25, depth=10, num_1q_gates=50, num_2q_gates=20)
    usable = {name for name, q in qpus.items() if q.can_run(circuit.num_qubits)}
    assert usable == {"fast_26", "balanced_27"}


def test_fast_has_shortest_gate_times(qpus):
    fast = qpus["fast_26"]
    others = [qpus["precise_20"], qpus["balanced_27"]]
    assert all(fast.gate_time_2q_us < q.gate_time_2q_us for q in others)
    assert all(fast.shot_overhead_us < q.shot_overhead_us for q in others)


def test_cpu_and_gpu_entries():
    cpu = resource_from_dict(dict(kind="cpu", name="c", cores=8, power_idle_w=1, power_busy_w=2))
    gpu = resource_from_dict(dict(kind="gpu", name="g", gpus=2, power_idle_w=1, power_busy_w=2))
    assert cpu.kind is ResourceKind.CPU and cpu.cores == 8
    assert gpu.kind is ResourceKind.GPU and gpu.gpus == 2


@pytest.mark.parametrize("entry", [
    dict(kind="tpu", name="x", power_idle_w=1, power_busy_w=2),                       # unknown kind
    dict(name="x", power_idle_w=1, power_busy_w=2),                                   # missing kind
    dict(kind="qpu", name="x", power_idle_w=1, power_busy_w=2, two_qubit_eror=0.01),  # typo
    dict(kind="qpu", name="x", power_busy_w=2),                                       # missing power
    dict(kind="qpu", name="x", power_idle_w=1, power_busy_w=2, free_at=5),            # state field
])
def test_invalid_entries_rejected(entry):
    with pytest.raises(ValueError):
        resource_from_dict(entry)


def test_empty_resources_rejected(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("name: empty\nresources: []\n")
    with pytest.raises(ValueError):
        load_system(path)
