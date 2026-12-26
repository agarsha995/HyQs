from hyqs import QPU, CircuitSpec
from hyqs.models import estimate_fidelity

good_qpu = QPU("accurate", power_idle_w=1000, power_busy_w=2000,
               num_qubits=20, two_qubit_error=0.005)
noisy_qpu = QPU("noisy", power_idle_w=1000, power_busy_w=2000,
                num_qubits=27, two_qubit_error=0.02)

circuit = CircuitSpec(num_qubits=10, depth=30, num_1q_gates=60, num_2q_gates=40)

for qpu in (good_qpu, noisy_qpu):
    f = estimate_fidelity(circuit, qpu)
    print(f"{qpu.name:10s} fidelity = {f:.3f}")