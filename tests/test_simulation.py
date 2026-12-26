import pytest

from hyqs.engine import Engine, EngineScheduler
from hyqs.jobs import CircuitSpec, QuantumJob
from hyqs.models.fidelity import SIMULATOR_FIDELITY
from hyqs.models.simulation import (
    SimulatorModel, can_simulate, estimate_gpu_runtime, gpu_model, load_cpu_calibration, memory_bytes,
)
from hyqs.resources import GPUNode, QPU
from hyqs.runtimes import default_fidelity, make_runtime_fn

CPU = SimulatorModel(c0_s=0.002, c1_s=3e-10)


def gpu(**overrides):
    params = dict(name="gpu", power_idle_w=300, power_busy_w=1500, gpus=4, gpu_memory_gb=40,
                  sim_speedup=20.0, sim_overhead_s=0.05)
    params.update(overrides)
    return GPUNode(**params)


def circuit(n=10, g1=60, g2=40, shots=1000):
    return CircuitSpec(num_qubits=n, depth=20, num_1q_gates=g1, num_2q_gates=g2, shots=shots)


def test_model_formula():
    # 0.002 + 3e-10 * 100 gates * 2^10
    assert CPU.runtime(circuit()) == pytest.approx(0.002 + 3e-10 * 100 * 1024)


def test_shots_do_not_change_simulation_time():
    assert CPU.runtime(circuit(shots=100)) == CPU.runtime(circuit(shots=4000))


def test_time_doubles_per_qubit_for_large_circuits():
    model = SimulatorModel(c0_s=0.0, c1_s=1e-9)
    assert model.runtime(circuit(n=21)) == pytest.approx(2 * model.runtime(circuit(n=20)))


def test_gpu_model_derived_from_cpu():
    m = gpu_model(CPU, gpu())
    assert m.c0_s == pytest.approx(0.052)
    assert m.c1_s == pytest.approx(3e-10 / 20)


def test_gpu_slower_for_small_faster_for_large():
    node = gpu()
    small, large = circuit(n=6), circuit(n=28)
    assert estimate_gpu_runtime(small, node, CPU) > CPU.runtime(small)
    assert estimate_gpu_runtime(large, node, CPU) < CPU.runtime(large)


def test_memory_limit():
    node = gpu()  # 160 GB -> 33 qubits (16 * 2^33 = 137 GB)
    assert memory_bytes(33) == pytest.approx(137.4e9, rel=1e-3)
    assert can_simulate(circuit(n=33), node)
    assert not can_simulate(circuit(n=34), node)
    with pytest.raises(ValueError, match="GB"):
        estimate_gpu_runtime(circuit(n=34), node, CPU)


def test_load_calibration(tmp_path):
    path = tmp_path / "cal.yaml"
    path.write_text("c0_s: 0.0024\nc1_s: 2.8e-10\nmachine: {cpu_count: 16}\n")
    model = load_cpu_calibration(path)
    assert (model.c0_s, model.c1_s) == (0.0024, 2.8e-10)
    bad = tmp_path / "bad.yaml"
    bad.write_text("c0: 1\n")
    with pytest.raises(ValueError):
        load_cpu_calibration(bad)


@pytest.mark.parametrize("kwargs", [dict(sim_speedup=0), dict(sim_overhead_s=-1)])
def test_invalid_gpu_settings_rejected(kwargs):
    with pytest.raises(ValueError):
        gpu(**kwargs)


def test_negative_coefficients_rejected():
    with pytest.raises(ValueError):
        SimulatorModel(c0_s=-1, c1_s=0)


# --- in the engine -----------------------------------------------------------

class ToGPU(EngineScheduler):
    name = "to_gpu"

    def select(self, engine):
        free = [r for r in engine.free_resources() if isinstance(r, GPUNode)]
        return [(engine.waiting[0], free[:1])] if engine.waiting and free else []


def test_engine_runs_quantum_job_on_gpu():
    job = QuantumJob(0, 0.0, circuit=circuit(n=20))
    node = gpu()
    result = Engine([node], ToGPU(), make_runtime_fn(CPU), default_fidelity).run([job])
    rec = result.records[0]
    assert rec.resources == ("gpu",)
    assert rec.runtime == pytest.approx(estimate_gpu_runtime(job.circuit, node, CPU))
    assert rec.fidelity == SIMULATOR_FIDELITY


def test_gpu_simulation_uses_logical_circuit_not_compiled():
    logical = circuit(n=10, g2=40)
    routed = circuit(n=10, g2=400)
    job = QuantumJob(0, 0.0, circuit=logical, compiled={"some_qpu": routed})
    node = gpu()
    assert make_runtime_fn(CPU)(job, [node]) == pytest.approx(estimate_gpu_runtime(logical, node, CPU))


def test_gpu_needs_calibration():
    job = QuantumJob(0, 0.0, circuit=circuit())
    with pytest.raises(ValueError, match="calibration"):
        make_runtime_fn()(job, [gpu()])


def test_quantum_job_on_cpu_node_rejected():
    from hyqs.resources import CPUNode
    job = QuantumJob(0, 0.0, circuit=circuit())
    with pytest.raises(ValueError):
        make_runtime_fn(CPU)(job, [CPUNode("c", power_idle_w=1, power_busy_w=2)])


def test_fidelity_on_qpu_unchanged():
    q = QPU("q", power_idle_w=1, power_busy_w=2, num_qubits=20)
    job = QuantumJob(0, 0.0, circuit=circuit())
    assert default_fidelity(job, [q]) < 1.0
