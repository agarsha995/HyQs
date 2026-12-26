"""How long a circuit occupies a QPU.

A job runs the same circuit `shots` times. Each shot consists of:

    1. the gate layers (the circuit itself)
    2. measuring the qubits (readout)
    3. resetting the qubits and control overhead before the next shot

On top of that, every job has a fixed setup cost (loading the program,
configuring the control electronics).

    runtime = job_overhead + shots * (layer_time + readout_time + shot_overhead)

Layer time
----------
Gates in the same layer run in parallel, so one layer takes as long as its
slowest gate. Two-qubit gates are slower than single-qubit gates, so a layer
that contains a two-qubit gate takes `gate_time_2q`, otherwise `gate_time_1q`.

We only know the total gate counts, not which layer each gate is in. We
estimate the fraction of layers that contain a two-qubit gate as

    f_2q = min(1, num_2q_gates / depth)

(if there are at least as many 2q gates as layers, assume every layer has
one). Then

    layer_time = depth * (f_2q * gate_time_2q + (1 - f_2q) * gate_time_1q)

Simplifications: no compilation (routing could add layers), no classical
communication delays, no queueing inside the device. Like the fidelity
model, this is an estimate for comparing devices, not an exact prediction.

Units: device times are in microseconds, the result is in seconds.
"""

from __future__ import annotations

from hyqs.jobs import CircuitSpec
from hyqs.resources import QPU

_US = 1e-6  # one microsecond in seconds


def shot_time_us(circuit: CircuitSpec, qpu: QPU) -> float:
    """Duration of one shot on `qpu`, in microseconds."""
    f_2q = min(1.0, circuit.num_2q_gates / circuit.depth)
    layer_time = circuit.depth * (f_2q * qpu.gate_time_2q_us + (1.0 - f_2q) * qpu.gate_time_1q_us)
    return layer_time + qpu.readout_time_us + qpu.shot_overhead_us


def estimate_qpu_runtime(circuit: CircuitSpec, qpu: QPU) -> float:
    """Total time in seconds that `circuit` occupies `qpu`, including setup.

    Raises ValueError if the circuit needs more qubits than the QPU has.
    """
    if not qpu.can_run(circuit.num_qubits):
        raise ValueError(
            f"{qpu.name} has {qpu.num_qubits} qubits, circuit needs {circuit.num_qubits}"
        )
    return qpu.job_overhead_s + circuit.shots * shot_time_us(circuit, qpu) * _US
