import pytest

from hyqs.resources import CPUNode, GPUNode, QPU, ResourceKind, ResourcePool


def make_pool():
    return ResourcePool([
        CPUNode("cpu0", power_idle_w=100, power_busy_w=300, cores=32),
        CPUNode("cpu1", power_idle_w=100, power_busy_w=300, cores=32),
        GPUNode("gpu0", power_idle_w=200, power_busy_w=1200, gpus=4, gpu_memory_gb=40),
        QPU("qpu0", power_idle_w=15000, power_busy_w=25000, num_qubits=20),
    ])


def test_kinds_are_set_automatically():
    pool = make_pool()
    assert len(pool.of_kind(ResourceKind.CPU)) == 2
    assert len(pool.of_kind(ResourceKind.GPU)) == 1
    assert len(pool.of_kind(ResourceKind.QPU)) == 1


def test_allocate_marks_resource_busy():
    cpu = CPUNode("cpu0", power_idle_w=100, power_busy_w=300)
    end = cpu.allocate(start=10, duration=50)
    assert end == 60
    assert not cpu.is_free(30)
    assert cpu.is_free(60)
    assert cpu.busy_time == 50


def test_allocate_busy_resource_raises():
    cpu = CPUNode("cpu0", power_idle_w=100, power_busy_w=300)
    cpu.allocate(start=0, duration=100)
    with pytest.raises(RuntimeError):
        cpu.allocate(start=50, duration=10)


def test_free_and_earliest_free():
    pool = make_pool()
    cpu0, cpu1 = pool.of_kind(ResourceKind.CPU)
    cpu0.allocate(0, 100)
    cpu1.allocate(0, 40)
    assert pool.free(ResourceKind.CPU, now=50) == [cpu1]
    assert pool.earliest_free(ResourceKind.CPU) is cpu1


def test_utilisation():
    pool = make_pool()
    cpu0, cpu1 = pool.of_kind(ResourceKind.CPU)
    cpu0.allocate(0, 100)
    cpu1.allocate(0, 50)
    # (100 + 50) busy seconds over 2 nodes * 100 seconds
    assert pool.utilisation(ResourceKind.CPU, makespan=100) == pytest.approx(0.75)


def test_gpu_max_simulable_qubits():
    # 4 x 40 GB = 160 GB. 16 bytes * 2**33 = 137 GB fits, 2**34 = 275 GB does not.
    gpu = GPUNode("gpu0", power_idle_w=200, power_busy_w=1200, gpus=4, gpu_memory_gb=40)
    assert gpu.max_simulable_qubits() == 33


def test_qpu_can_run():
    qpu = QPU("qpu0", power_idle_w=1, power_busy_w=2, num_qubits=20)
    assert qpu.can_run(20)
    assert not qpu.can_run(21)


def test_busy_energy():
    cpu = CPUNode("cpu0", power_idle_w=100, power_busy_w=300)
    assert cpu.busy_energy_j(10) == 3000


@pytest.mark.parametrize("kwargs", [
    dict(power_idle_w=-1, power_busy_w=10),
    dict(power_idle_w=100, power_busy_w=50),
])
def test_invalid_power_rejected(kwargs):
    with pytest.raises(ValueError):
        CPUNode("bad", **kwargs)


def test_invalid_qpu_error_rate_rejected():
    with pytest.raises(ValueError):
        QPU("bad", power_idle_w=1, power_busy_w=2, two_qubit_error=1.5)


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        ResourcePool([
            CPUNode("x", power_idle_w=1, power_busy_w=2),
            CPUNode("x", power_idle_w=1, power_busy_w=2),
        ])
