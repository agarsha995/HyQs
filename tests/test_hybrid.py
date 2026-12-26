import pytest

from hyqs.engine import Engine
from hyqs.jobs import CircuitSpec, QuantumJob
from hyqs.metrics import summarize
from hyqs.models import SimulatorModel, estimate_fidelity, estimate_gpu_runtime, estimate_qpu_runtime
from hyqs.resources import GPUNode, QPU
from hyqs.runtimes import default_fidelity, make_runtime_fn
from hyqs.schedulers import HybridDispatch

CPU = SimulatorModel(c0_s=0.002, c1_s=3e-10)


def system():
    small = QPU("small_qpu", power_idle_w=20000, power_busy_w=25000, num_qubits=20,
                two_qubit_error=0.005, job_overhead_s=0.5)
    big = QPU("big_qpu", power_idle_w=20000, power_busy_w=25000, num_qubits=50,
              two_qubit_error=0.01, job_overhead_s=0.5)
    gpu = GPUNode("gpu", power_idle_w=300, power_busy_w=1500, gpus=4, gpu_memory_gb=40)  # 33 qubits
    return [small, big, gpu]


def job(i, t, n, g2=None):
    g2 = n if g2 is None else g2
    return QuantumJob(i, t, circuit=CircuitSpec(num_qubits=n, depth=10, num_1q_gates=2 * n, num_2q_gates=g2))


def run(jobs, policy):
    return Engine(system(), policy, make_runtime_fn(CPU), default_fidelity).run(jobs)


def test_qpu_first_never_simulates_when_a_qpu_fits():
    result = run([job(i, i * 0.1, 10) for i in range(10)], HybridDispatch("qpu_first", CPU))
    assert all(r.qpu != "gpu" for r in result.records)


def test_qpu_first_uses_gpu_only_when_no_qpu_fits():
    # 60 qubits: too big for every QPU here? big_qpu has 50 -> use a 30-qubit system without big
    res = system()
    res = [res[0], res[2]]  # small_qpu (20) and gpu (33)
    result = Engine(res, HybridDispatch("qpu_first", CPU), make_runtime_fn(CPU), default_fidelity).run([job(0, 0, 25)])
    assert result.records[0].qpu == "gpu"


def test_simulator_first_simulates_whatever_fits():
    result = run([job(0, 0, 10), job(1, 0, 33), job(2, 0, 40)], HybridDispatch("simulator_first", CPU))
    where = {r.job_id: r.qpu for r in result.records}
    assert where[0] == where[1] == "gpu"
    assert where[2] == "big_qpu"  # 40 qubits do not fit in GPU memory


def test_large_circuit_never_offered_to_gpu():
    result = run([job(0, 0, 45)], HybridDispatch("adaptive", CPU, w=1.0))
    assert result.records[0].qpu == "big_qpu"


def test_too_large_for_everything_rejected():
    with pytest.raises(ValueError, match="fits on no"):
        run([job(0, 0, 60)], HybridDispatch("adaptive", CPU))


def test_adaptive_w1_matches_simulator_first():
    jobs = [job(i, i * 0.2, n) for i, n in enumerate([4, 12, 28, 30, 40, 8, 33, 20])]
    a = run(jobs, HybridDispatch("adaptive", CPU, w=1.0))
    b = run(jobs, HybridDispatch("simulator_first", CPU))
    assert [r.qpu for r in a.records] == [r.qpu for r in b.records]


def test_adaptive_prefers_exact_simulation_when_gpu_free():
    result = run([job(0, 0, 10)], HybridDispatch("adaptive", CPU, w=0.5))
    assert result.records[0].qpu == "gpu"
    assert result.records[0].fidelity == 1.0


def test_adaptive_avoids_slow_simulation():
    # A 32-qubit circuit with many gates takes very long to simulate
    big_job = job(0, 0, 32, g2=2000)
    sim_time = estimate_gpu_runtime(big_job.circuit, system()[2], CPU)
    assert sim_time > 30
    result = run([big_job], HybridDispatch("adaptive", CPU, w=0.5))
    assert result.records[0].qpu == "big_qpu"


def test_busy_gpu_trade_off_depends_on_w():
    # A 5.8 s simulation occupies the GPU, then a small circuit arrives.
    # w = 0.5: waiting ~5.8 s for an exact result is not worth it -> QPU.
    # w = 0.95: result quality matters much more -> still wait for the GPU.
    # Without big_qpu the 30-qubit blocker can only be simulated.
    res = system()
    res = [res[0], res[2]]
    blocker = job(0, 0, 30, g2=300)
    small = job(1, 0.1, 8)
    for w, expect_gpu in ((0.5, False), (0.95, True)):
        result = Engine(res, HybridDispatch("adaptive", CPU, w=w), make_runtime_fn(CPU),
                        default_fidelity).run([blocker, small])
        where = {r.job_id: r.qpu for r in result.records}
        assert where[0] == "gpu"
        assert (where[1] == "gpu") == expect_gpu


def test_score_formula():
    res = system()
    policy = HybridDispatch("adaptive", CPU, w=0.6, energy_weight=0.5)
    policy.expected_free = {"small_qpu": 3.0}
    j, q = job(0, 0, 10), res[0]
    runtime = estimate_qpu_runtime(j.circuit, q)
    delay = (3.0 - 1.0) + runtime
    energy = 5000 * runtime
    expected = 0.6 * estimate_fidelity(j.circuit, q) - 0.4 * delay / 5.0 - 0.5 * energy / 10_000
    assert policy.score(j, q, now=1.0) == pytest.approx(expected)


def test_energy_term_pushes_towards_gpu():
    # GPU extra power 1.2 kW vs. QPU 5 kW: the energy term favours simulation
    jobs = [job(i, i * 0.05, 12) for i in range(40)]
    plain = summarize(run(jobs, HybridDispatch("adaptive", CPU, w=0.3)))
    green = summarize(run(jobs, HybridDispatch("adaptive", CPU, w=0.3, energy_weight=5.0)))
    assert green["job_share"]["gpu"] >= plain["job_share"]["gpu"]


def test_names_and_validation():
    assert HybridDispatch("adaptive", CPU, w=0.5).name == "adaptive_w0.50"
    assert HybridDispatch("adaptive", CPU, w=0.5, energy_weight=1).name == "adaptive_w0.50_e1"
    assert HybridDispatch("qpu_first", CPU).name == "qpu_first"
    for bad in (dict(mode="fastest"), dict(mode="adaptive", w=2), dict(mode="adaptive", energy_weight=-1)):
        mode = bad.pop("mode")
        with pytest.raises(ValueError):
            HybridDispatch(mode, CPU, **bad)
