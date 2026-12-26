"""Turn Qiskit circuits into HyQS CircuitSpecs, and compile them per QPU.

Two things happen here:

1. `circuit_spec_from_qiskit` counts what the scheduler needs from a Qiskit
   circuit: qubits, depth, single- and two-qubit gates. Barriers,
   measurements, resets and delays are not gates and are not counted.

2. `transpile_for` compiles ("transpiles") a circuit for one QPU, the way
   real devices require:
     * only native gates: rz, sx, x and cz (similar to IQM devices)
     * only connected qubit pairs, from the QPU's `coupling`; two-qubit
       gates between unconnected qubits need extra SWAPs, which become
       extra CZ gates
     * Qiskit optimisation level 2, as used in Fulginiti et al.
   The result is the circuit as it would really run on that device, so
   fidelity and runtime estimates include routing overhead.

The number of qubits in the spec stays the logical number (the qubits the
algorithm uses and measures), even though the transpiled circuit is
mapped onto the whole device.
"""

from __future__ import annotations

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

from hyqs.jobs import CircuitSpec
from hyqs.resources import QPU

NATIVE_GATES = ["rz", "sx", "x", "cz"]
NOT_GATES = {"barrier", "measure", "reset", "delay"}


def _is_gate(instruction) -> bool:
    return instruction.operation.name not in NOT_GATES


def circuit_spec_from_qiskit(qc: QuantumCircuit, shots: int = 1000,
                             num_qubits: int | None = None) -> CircuitSpec:
    """Summarise a Qiskit circuit as a CircuitSpec.

    num_qubits: logical qubit count to store. Defaults to qc.num_qubits.
    Gates acting on 3 or more qubits are not allowed; transpile first.
    """
    n_1q = n_2q = 0
    for instruction in qc.data:
        if not _is_gate(instruction):
            continue
        k = len(instruction.qubits)
        if k == 1:
            n_1q += 1
        elif k == 2:
            n_2q += 1
        else:
            raise ValueError(f"gate {instruction.operation.name} acts on {k} qubits; transpile the circuit first")
    depth = max(1, qc.depth(filter_function=_is_gate))
    return CircuitSpec(
        num_qubits=num_qubits if num_qubits is not None else qc.num_qubits,
        depth=depth,
        num_1q_gates=n_1q,
        num_2q_gates=n_2q,
        shots=shots,
    )


def coupling_map(qpu: QPU) -> CouplingMap:
    """Qiskit CouplingMap for the QPU's `coupling` setting."""
    shape = qpu.grid_shape()
    if shape is not None:
        return CouplingMap.from_grid(*shape, bidirectional=True)
    if qpu.coupling == "line":
        return CouplingMap.from_line(qpu.num_qubits, bidirectional=True)
    return CouplingMap.from_full(qpu.num_qubits, bidirectional=True)


def transpile_for(qc: QuantumCircuit, qpu: QPU, shots: int = 1000, seed: int = 0) -> CircuitSpec:
    """Compile `qc` for `qpu` and return the spec of the compiled circuit."""
    if not qpu.can_run(qc.num_qubits):
        raise ValueError(f"{qpu.name} has {qpu.num_qubits} qubits, circuit needs {qc.num_qubits}")
    compiled = transpile(
        qc,
        coupling_map=coupling_map(qpu),
        basis_gates=NATIVE_GATES,
        optimization_level=2,
        seed_transpiler=seed,
    )
    return circuit_spec_from_qiskit(compiled, shots=shots, num_qubits=qc.num_qubits)


def logical_spec(qc: QuantumCircuit, shots: int = 1000, seed: int = 0) -> CircuitSpec:
    """Spec of `qc` in native gates but with all qubits connected (no routing)."""
    compiled = transpile(qc, basis_gates=NATIVE_GATES, optimization_level=2, seed_transpiler=seed)
    return circuit_spec_from_qiskit(compiled, shots=shots, num_qubits=qc.num_qubits)
