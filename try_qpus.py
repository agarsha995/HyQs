from hyqs.config import load_system
from hyqs.jobs import CircuitSpec
from hyqs.models import estimate_fidelity
from hyqs.resources import ResourceKind

pool = load_system("configs/three_qpus.yaml")
qpus = pool.of_kind(ResourceKind.QPU)

circuits = {
    "small, many 2q gates": CircuitSpec(num_qubits=10, depth=50, num_1q_gates=100, num_2q_gates=80),
    "wide and shallow":     CircuitSpec(num_qubits=18, depth=4,  num_1q_gates=36,  num_2q_gates=5),
    "25 qubits":            CircuitSpec(num_qubits=25, depth=10, num_1q_gates=50,  num_2q_gates=20),
}

for label, circuit in circuits.items():
    print(f"\n{label}:")
    for qpu in qpus:
        if qpu.can_run(circuit.num_qubits):
            print(f"  {qpu.name:12s} fidelity = {estimate_fidelity(circuit, qpu):.3f}")
        else:
            print(f"  {qpu.name:12s} too small ({qpu.num_qubits} qubits)")