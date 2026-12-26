"""Tests for the Qiskit integration. Skipped when Qiskit is not installed."""

from pathlib import Path

import pytest

qiskit = pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from qiskit import QuantumCircuit  # noqa: E402

from hyqs.config import load_system  # noqa: E402
from hyqs.models import estimate_fidelity  # noqa: E402
from hyqs.quantum.aer_timing import (  # noqa: E402
    TimingPoint, fit_model, measure, predict, random_gate_circuit,
)
from hyqs.quantum.benchmarks import (  # noqa: E402
    FAMILIES, BenchmarkWorkloadConfig, CompileCache, build, generate_benchmark_jobs,
)
from hyqs.quantum.qiskit_bridge import (  # noqa: E402
    NATIVE_GATES, circuit_spec_from_qiskit, coupling_map, transpile_for,
)
from hyqs.resources import QPU, ResourceKind  # noqa: E402
from hyqs.schedulers import BestFidelity  # noqa: E402
from hyqs.simulator import simulate  # noqa: E402

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "three_qpus.yaml"


def qpus():
    return load_system(CONFIG).of_kind(ResourceKind.QPU)


def make_qpu(coupling="full", n=6):
    return QPU("q", power_idle_w=1, power_busy_w=2, num_qubits=n, coupling=coupling)


# --- counting gates ----------------------------------------------------------

def test_spec_counts_ghz():
    qc = QuantumCircuit(5)
    qc.h(0)
    for i in range(4):
        qc.cx(i, i + 1)
    qc.barrier()
    qc.measure_all()
    spec = circuit_spec_from_qiskit(qc, shots=200)
    assert (spec.num_qubits, spec.num_1q_gates, spec.num_2q_gates, spec.depth, spec.shots) == (5, 1, 4, 5, 200)


def test_three_qubit_gate_needs_transpiling():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    with pytest.raises(ValueError, match="transpile"):
        circuit_spec_from_qiskit(qc)


# --- coupling and transpiling -----------------------------------------------

def test_coupling_maps():
    assert coupling_map(make_qpu("line", 5)).size() == 5
    grid = coupling_map(make_qpu("grid:2x3", 6))
    assert grid.size() == 6
    assert grid.distance(0, 5) == 3  # opposite corners of a 2x3 grid


@pytest.mark.parametrize("coupling", ["grid:2x4", "grid:abc", "ring"])
def test_invalid_coupling_rejected(coupling):
    with pytest.raises(ValueError):
        make_qpu(coupling, 6)


def test_transpile_uses_native_gates_and_adds_swaps():
    qc = build("qft", 6)
    full = transpile_for(qc, make_qpu("full", 6))
    line = transpile_for(qc, make_qpu("line", 6))
    assert line.num_2q_gates > full.num_2q_gates  # routing on a line adds SWAPs
    assert line.num_qubits == full.num_qubits == 6

    from qiskit import transpile
    from hyqs.quantum.qiskit_bridge import coupling_map as cm
    compiled = transpile(qc, coupling_map=cm(make_qpu("line", 6)), basis_gates=NATIVE_GATES,
                         optimization_level=2, seed_transpiler=0)
    assert set(compiled.count_ops()) <= set(NATIVE_GATES) | {"measure", "barrier"}


def test_ghz_needs_no_swaps_on_grid():
    qc = build("ghz", 6)
    spec = transpile_for(qc, make_qpu("grid:2x3", 6))
    assert spec.num_2q_gates == 5


def test_transpile_too_large_rejected():
    with pytest.raises(ValueError):
        transpile_for(build("ghz", 8), make_qpu("full", 6))


# --- benchmark workload -----------------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_builds(family):
    qc = build(family, 5)
    assert qc.num_qubits == 5
    assert qc.count_ops().get("measure", 0) == 5


def test_unknown_family_rejected():
    with pytest.raises(ValueError):
        build("shor", 5)


def test_benchmark_jobs_compiled_per_fitting_qpu():
    qs = qpus()
    config = BenchmarkWorkloadConfig(num_jobs=40, sizes=(4, 12, 24))
    jobs = generate_benchmark_jobs(config, qs, seed=1)
    for job in jobs:
        fitting = {q.name for q in qs if q.can_run(job.circuit.num_qubits)}
        assert set(job.compiled) == fitting
        assert job.family in FAMILIES
        for spec in job.compiled.values():
            assert spec.shots == job.circuit.shots


def test_benchmark_jobs_reproducible():
    qs = qpus()
    cache = CompileCache(qs)
    config = BenchmarkWorkloadConfig(num_jobs=30, sizes=(4, 8))
    a = generate_benchmark_jobs(config, qs, seed=3, cache=cache)
    b = generate_benchmark_jobs(config, qs, seed=3, cache=cache)
    assert [(j.submit_time, j.family, j.compiled) for j in a] == [(j.submit_time, j.family, j.compiled) for j in b]


def test_simulator_uses_compiled_circuit():
    qs = qpus()
    jobs = generate_benchmark_jobs(BenchmarkWorkloadConfig(num_jobs=20, sizes=(6, 10)), qs, seed=2)
    result = simulate(jobs, qs, BestFidelity())
    by_name = {q.name: q for q in qs}
    for rec, job in zip(result.records, jobs):
        assert rec.fidelity == pytest.approx(estimate_fidelity(job.circuit_for(rec.qpu), by_name[rec.qpu]))


# --- Aer timing ---------------------------------------------------------------

def test_random_gate_circuit_has_exact_gate_count():
    qc = random_gate_circuit(5, 30, seed=1)
    ops = qc.count_ops()
    assert sum(v for k, v in ops.items() if k not in ("measure", "barrier")) == 30
    assert ops["cx"] == 10


def test_measure_and_fit_small():
    points = measure(range(3, 7), num_gates=20, repeats=1)
    assert all(p.seconds > 0 for p in points)
    c0, c1 = fit_model(points)
    assert c0 >= 0 and c1 >= 0


def test_fit_recovers_known_model():
    c0, c1 = 0.002, 1e-9
    points = [TimingPoint(n, 100, predict(c0, c1, n, 100)) for n in range(4, 20)]
    fit_c0, fit_c1 = fit_model(points)
    assert fit_c0 == pytest.approx(c0, rel=1e-6)
    assert fit_c1 == pytest.approx(c1, rel=1e-6)
