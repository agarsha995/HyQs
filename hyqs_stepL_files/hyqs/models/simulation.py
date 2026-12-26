"""How long a classical computer needs to simulate a circuit exactly.

Model
-----
A statevector simulator keeps all 2**n amplitudes of an n-qubit state and
updates every one of them for each gate. So

    runtime = c0 + c1 * gates * 2**n                         (1)

* c0: fixed cost per job (start-up, setting up the state)
* c1: time per gate per amplitude
* memory = 16 * 2**n bytes (complex double precision); if that does not
  fit, the circuit cannot be simulated at all

Where the numbers come from
---------------------------
* CPU: c0 and c1 are MEASURED with Qiskit Aer on a real machine by
  experiments/calibrate_simulator.py and stored in
  configs/simulator_cpu_calibration.yaml.
* GPU: no GPU was available, so the GPU model is DERIVED from the CPU
  measurement with two assumptions, set per GPU node in the config:
      c1_gpu = c1_cpu / sim_speedup        (GPUs update amplitudes faster)
      c0_gpu = c0_cpu + sim_overhead_s     (but every job has extra setup)
  This gives the known behaviour qualitatively: GPUs are slower for small
  circuits and much faster for large ones. The exact crossover depends on
  the assumed values, so results that rely on it must say so.

What is simplified
------------------
* Shots: the simulator computes the final state once and then samples all
  shots from it, which is cheap. This is exact for circuits that measure
  only at the end, like all HyQS benchmarks, so shots are ignored here.
* Gates: the logical circuit is used (a simulator can apply a gate to any
  pair of qubits, so no routing is needed). Single- and two-qubit gates
  count the same.
* A node with several GPUs is modelled as one device with their combined
  memory and the same speed.
* Result quality: the simulation is exact, so its fidelity is 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from hyqs.jobs import CircuitSpec
from hyqs.resources import GPUNode

BYTES_PER_AMPLITUDE = 16


@dataclass(frozen=True)
class SimulatorModel:
    c0_s: float
    c1_s: float

    def __post_init__(self) -> None:
        if self.c0_s < 0 or self.c1_s < 0:
            raise ValueError("c0_s and c1_s must be non-negative")

    def runtime(self, circuit: CircuitSpec) -> float:
        """Seconds to simulate `circuit` once (all shots sampled from it)."""
        gates = circuit.num_1q_gates + circuit.num_2q_gates
        return self.c0_s + self.c1_s * gates * 2.0 ** circuit.num_qubits


def memory_bytes(num_qubits: int) -> float:
    return BYTES_PER_AMPLITUDE * 2.0 ** num_qubits


def load_cpu_calibration(path: str | Path) -> SimulatorModel:
    """Read c0 and c1 written by experiments/calibrate_simulator.py."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    try:
        return SimulatorModel(c0_s=float(data["c0_s"]), c1_s=float(data["c1_s"]))
    except (TypeError, KeyError) as exc:
        raise ValueError(f"{path}: expected keys c0_s and c1_s") from exc


def gpu_model(cpu: SimulatorModel, node: GPUNode) -> SimulatorModel:
    """GPU model for `node`, derived from the measured CPU model (see top)."""
    return SimulatorModel(c0_s=cpu.c0_s + node.sim_overhead_s, c1_s=cpu.c1_s / node.sim_speedup)


def can_simulate(circuit: CircuitSpec, node: GPUNode) -> bool:
    return circuit.num_qubits <= node.max_simulable_qubits(BYTES_PER_AMPLITUDE)


def estimate_gpu_runtime(circuit: CircuitSpec, node: GPUNode, cpu: SimulatorModel) -> float:
    """Seconds to simulate `circuit` on `node`. Raises if it does not fit in memory."""
    if not can_simulate(circuit, node):
        raise ValueError(
            f"{node.name}: {circuit.num_qubits} qubits need {memory_bytes(circuit.num_qubits) / 1e9:.0f} GB, "
            f"node has {node.total_memory_gb:.0f} GB"
        )
    return gpu_model(cpu, node).runtime(circuit)
