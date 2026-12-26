"""Expected fidelity of running a circuit on a QPU.

We use the same idea as Eq. 1 in Fulginiti et al., "Fidelity-Aware
Scheduling of Quantum Circuits on Multi-QPU Systems" (arXiv:2609.09980):
the probability that a run succeeds is the product of the success
probabilities of every operation.

    F = (1 - e_1q)^n_1q  *  (1 - e_2q)^n_2q  *  (1 - e_readout)^n_measured

where e_1q, e_2q and e_readout are the device's average error rates and
n_* are the operation counts of the circuit.

Simplifications (same spirit as the paper, plus one more):
* No idle-time decoherence, crosstalk, calibration drift or shot noise.
* We use device-average error rates instead of per-qubit calibration data.
* We do not compile the circuit, so routing overhead (extra SWAPs) is only
  included if the caller passes `extra_2q_gates`.

Treat the result as a relative score for comparing devices, not as an
exact prediction of real hardware.
"""

from __future__ import annotations

import math

from hyqs.jobs import CircuitSpec
from hyqs.resources import QPU

# A statevector simulation on a GPU is exact, so its fidelity is 1.
SIMULATOR_FIDELITY = 1.0


def estimate_fidelity(
    circuit: CircuitSpec,
    qpu: QPU,
    extra_2q_gates: int = 0,
    measured_qubits: int | None = None,
) -> float:
    """Expected fidelity (0 to 1) of running `circuit` on `qpu`.

    extra_2q_gates: additional two-qubit gates added by routing (one SWAP
        is usually 3 CNOTs). Default 0.
    measured_qubits: how many qubits are measured. Defaults to all qubits
        of the circuit.

    Raises ValueError if the circuit needs more qubits than the QPU has.
    """
    if not qpu.can_run(circuit.num_qubits):
        raise ValueError(
            f"{qpu.name} has {qpu.num_qubits} qubits, "
            f"circuit needs {circuit.num_qubits}"
        )
    if extra_2q_gates < 0:
        raise ValueError("extra_2q_gates must be non-negative")

    n_meas = circuit.num_qubits if measured_qubits is None else measured_qubits
    if not 0 <= n_meas <= circuit.num_qubits:
        raise ValueError("measured_qubits must be between 0 and the circuit's qubits")

    n_2q = circuit.num_2q_gates + extra_2q_gates

    # Add logarithms instead of multiplying many numbers close to 1.
    # This avoids rounding problems for circuits with thousands of gates.
    log_f = (
        circuit.num_1q_gates * math.log1p(-qpu.single_qubit_error)
        + n_2q * math.log1p(-qpu.two_qubit_error)
        + n_meas * math.log1p(-qpu.readout_error)
    )
    return math.exp(log_f)
