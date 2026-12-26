from hyqs.config import load_system
from hyqs.jobs import CircuitSpec
from hyqs.models import estimate_fidelity, estimate_qpu_runtime
from hyqs.resources import ResourceKind

qpus = load_system("configs/three_qpus.yaml").of_kind(ResourceKind.QPU)
circuit = CircuitSpec(num_qubits=15, depth=60, num_1q_gates=300, num_2q_gates=120, shots=4000)

for qpu in qpus:
    t = estimate_qpu_runtime(circuit, qpu)
    f = estimate_fidelity(circuit, qpu)
    print(f"{qpu.name:12s} runtime = {t:.2f} s   fidelity = {f:.3f}")