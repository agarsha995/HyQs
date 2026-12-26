# HyQS: Hybrid HPC-Quantum Scheduler

HyQS is a simulation framework for scheduling workloads on hybrid systems that combine classical HPC resources (CPUs, GPUs) with quantum processing units (QPUs). It decides where and when each job should run: on CPU, on GPU, on a real QPU, or on a GPU-based quantum simulator. It weighs waiting time, runtime, result quality and energy.

HyQS extends ideas from my master's thesis, **AEES (Adaptive Error-aware Energy-efficient Scheduler)**, which schedules jobs on heterogeneous CPU/GPU HPC systems. HyQS adds quantum resources and hybrid quantum-classical workflows to that model.

> **Status:** Work in progress. Features marked ✅ are implemented, 🔄 are in progress, and ⏳ are planned.

---

## Motivation

Quantum computers are being integrated into HPC centres as accelerators, similar to GPUs. This creates new scheduling problems that classical batch schedulers like Slurm were not designed for:

- **QPUs are scarce.** A centre may have one QPU shared by many users, so queueing decisions matter a lot.
- **Hybrid jobs alternate.** Variational algorithms (VQE, QAOA) loop between classical optimisation on CPU/GPU and circuit execution on the QPU. Holding classical nodes idle while waiting for the QPU wastes resources.
- **Quality varies.** QPU error rates drift between calibrations, and a noisy QPU result may be worse than an exact simulation on GPUs for small circuits.
- **Simulation has limits.** GPU simulators work well for small circuits, but memory grows exponentially with qubit count, so large circuits must go to the QPU.
- **Energy matters.** Simulating a 30-qubit circuit on GPUs can cost far more energy than running it on a QPU, and the opposite holds for small circuits.

HyQS models these effects and compares scheduling strategies under realistic workloads.

---

## Features

| Feature | Status |
|---|---|
| Resource model: CPU nodes, GPU nodes, QPU(s) with qubit count and error rates | ✅ |
| Job model: classical, quantum and hybrid (iterative quantum-classical) jobs | ✅ |
| Synthetic quantum workload generator (circuit width, depth, shots, iterations) | ⏳ |
| Classical workload from real HPC traces (e.g. HPC2N, as in AEES) | ⏳ |
| Discrete-event simulation engine | ⏳ |
| QPU runtime model (shots, circuit depth, gate times, queue and calibration overhead) | ⏳ |
| GPU simulator cost model (runtime and memory vs. qubit count) | ⏳ |
| Fidelity estimate per execution target (product of gate and readout success rates, as in Eq. 1 of Fulginiti et al.) | ✅ |
| QPU calibration windows and error-rate drift | ⏳ |
| Baseline schedulers: FCFS, EASY backfilling, QPU-first, simulator-first | ⏳ |
| Adaptive hybrid scheduler (QPU vs. GPU simulation decision, error- and energy-aware) | ⏳ |
| Co-scheduling for hybrid jobs to reduce idle classical nodes | ⏳ |
| Evaluation metrics and plots | ⏳ |

---

## How the adaptive scheduler decides

For every quantum or hybrid job, HyQS estimates for each possible target (QPU or GPU simulator):

- **Expected completion time** = predicted waiting time + predicted runtime
- **Expected fidelity** of the result (exact for simulation, error-dependent for the QPU)
- **Expected energy** consumption

It then chooses the target with the lowest combined cost:

```
cost(target) = w_t * time_norm + w_f * (1 - fidelity) + w_e * energy_norm
```

The weights `w_t`, `w_f` and `w_e` are configurable, so the scheduler can favour speed, result quality or energy saving. Targets that cannot run the job at all (e.g. too many qubits for GPU memory, or more qubits than the QPU has) are excluded first.

As in AEES, runtime predictions are uncertain, so the scheduler adds a safety margin based on observed prediction error.

---

## Architecture

```
  +-------------------+      +-------------------+
  | Classical traces  |      | Quantum workload  |
  | (HPC2N, ...)      |      | generator         |
  +---------+---------+      +---------+---------+
            |                          |
            +------------+-------------+
                         v
               +-------------------+
               |    Job queue      |
               +---------+---------+
                         v
               +-------------------+      +----------------------------+
               |    Scheduler      | <--> | Predictors                 |
               | (baseline or      |      |  - runtime (classical)     |
               |  adaptive hybrid) |      |  - QPU / simulator runtime |
               +---------+---------+      |  - fidelity, energy        |
                         v                +----------------------------+
               +-------------------+
               | Resource model    |  CPU nodes | GPU nodes | QPU(s)
               +---------+---------+
                         v
               +-------------------+
               | Discrete-event    |
               | simulation engine |
               +---------+---------+
                         v
               +-------------------+
               | Metrics + plots   |
               +-------------------+
```

### Project structure

```
hyqs/
├── pyproject.toml
├── configs/
│   ├── system_small.yaml       # e.g. 16 CPU nodes, 4 GPU nodes, 1 QPU (20 qubits)
│   └── system_large.yaml
├── hyqs/
│   ├── resources.py            # CPU, GPU and QPU resource classes
│   ├── jobs.py                 # Classical, quantum and hybrid job classes
│   ├── workload/
│   │   ├── trace_loader.py     # Reads SWF workload traces (HPC2N etc.)
│   │   └── quantum_gen.py      # Generates quantum and hybrid jobs
│   ├── models/
│   │   ├── qpu_model.py        # QPU runtime, fidelity, calibration
│   │   ├── gpu_sim_model.py    # Simulator runtime and memory
│   │   └── energy_model.py
│   ├── predictors.py
│   ├── schedulers/
│   │   ├── fcfs.py
│   │   ├── easy_backfill.py
│   │   ├── qpu_first.py
│   │   ├── simulator_first.py
│   │   └── adaptive_hybrid.py
│   ├── simulator.py            # Discrete-event engine
│   └── metrics.py
├── experiments/
│   └── run_experiment.py
├── tests/                      # pytest unit and integration tests
└── docs/
```

---

## Getting started

### Requirements

- Python 3.10+
- NumPy, pandas, PyYAML, matplotlib
- Optional: Qiskit (to generate realistic benchmark circuits and validate the simulator cost model)

### Install

```bash
git clone https://github.com/<your-username>/hyqs.git
cd hyqs
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Run tests

```bash
pytest
```

### Run an experiment

```bash
python experiments/run_experiment.py \
    --config configs/system_small.yaml \
    --classical-trace data/HPC2N.swf \
    --quantum-jobs 500 \
    --scheduler adaptive_hybrid \
    --output results/run_01
```

| Option | Description |
|---|---|
| `--config` | System description (nodes, GPUs, QPU size, error rates, energy values) |
| `--classical-trace` | Classical workload trace in SWF format |
| `--quantum-jobs` | Number of generated quantum and hybrid jobs |
| `--scheduler` | `fcfs`, `easy_backfill`, `qpu_first`, `simulator_first` or `adaptive_hybrid` |
| `--output` | Folder for metrics (CSV) and plots |

---

## Evaluation

Each scheduler is evaluated on the same workloads using:

- Makespan
- Average and maximum waiting time
- Throughput
- CPU, GPU and QPU utilisation
- Idle classical node time during hybrid jobs
- Average result fidelity of quantum jobs
- Total energy consumption
- Prediction error of runtime estimates

| Scheduler | Makespan | Avg. wait | QPU util. | Avg. fidelity | Energy |
|---|---|---|---|---|---|
| *Results will be added after the experiments are run.* | | | | | |

---

## Roadmap

1. Resource and job models with tests
2. Discrete-event simulation engine
3. Classical trace loader and quantum workload generator
4. QPU and GPU simulator cost models
5. Baseline schedulers
6. Adaptive hybrid scheduler
7. Co-scheduling for hybrid jobs
8. Experiments, plots and comparison of all schedulers
9. Optional: validate cost models with real Qiskit circuit runs on a simulator

---

## Relation to AEES

| | AEES (thesis) | HyQS (this project) |
|---|---|---|
| Resources | CPU, GPU, hybrid nodes | CPU, GPU, QPU, GPU-based quantum simulation |
| Jobs | Classical HPC jobs | Classical, quantum and hybrid jobs |
| Decision factors | Runtime prediction, prediction error, energy | Same, plus result fidelity and qubit limits |
| Workloads | HPC2N and other traces | HPC traces plus generated quantum workloads |

---

## Author

**Agarsha Merin John Thettayil**
MSc High-Performance Computing & Quantum Computing, Technische Hochschule Deggendorf
[linkedin.com/in/agarsha-merin-john-thettayil-350850126](https://www.linkedin.com/in/agarsha-merin-john-thettayil-350850126/)

## License

MIT License
