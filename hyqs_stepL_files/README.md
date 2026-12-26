# HyQS: Hybrid HPC-Quantum Scheduler

HyQS is a simulation framework for scheduling workloads on hybrid systems that combine classical HPC resources (CPUs, GPUs) with quantum processing units (QPUs). It decides where and when each job should run: on CPU, on GPU, on a real QPU, or on a GPU-based quantum simulator. It weighs waiting time, runtime, result quality and energy.

HyQS extends ideas from my master's thesis, **AEES (Adaptive Error-aware Energy-efficient Scheduler)**, which schedules jobs on heterogeneous CPU/GPU HPC systems. HyQS adds quantum resources and hybrid quantum-classical workflows to that model.

> **Status:** Work in progress. Features marked ✅ are implemented, 🔄 are in progress, and ⏳ are planned. The first finished part is the multi-QPU experiment below.

---

## Experiment 1: Fidelity vs. waiting time on several QPUs

**Question.** When a centre has several QPUs, which one should each circuit go to? Fulginiti et al. ([arXiv:2609.09980](https://arxiv.org/abs/2609.09980)) score each device by predicted fidelity minus its share of the jobs assigned so far (their Eq. 3). Job share counts jobs but ignores how long they take and how long the queue already is. This experiment asks: **what happens if the load term is replaced by the predicted delay (waiting time + runtime) on each device?**

**Setup.**
- Three invented QPUs with 20, 26 and 27 qubits (sizes follow the paper's setup; error rates and speeds are invented): `precise_20` (lowest gate errors, slowest), `fast_26` (fastest, noisiest), `balanced_27` (best readout). See [`configs/three_qpus.yaml`](configs/three_qpus.yaml).
- 500 random circuits per workload (2 to 27 qubits, depth 5 to 100, 100 to 4000 shots), arriving as a Poisson process at 2.5, 3.0 and 3.5 circuits per second. 5 random workloads per rate.
- Expected fidelity: product of gate and readout success rates (as in the paper's Eq. 1). Runtime: shots x (gate layers + readout + reset) + fixed setup per job.
- Each QPU has a first-come-first-served queue; every circuit is placed greedily on arrival.

**Policies compared.**

| Policy | Score per device (highest wins) |
|---|---|
| Round-robin | devices in turn |
| Best fidelity | fidelity |
| Paper rule | w x fidelity - (1 - w) x job share |
| **Wait-aware rule (this project)** | w x fidelity - (1 - w) x (predicted wait + runtime) / 5 s |

The paper rule here uses fidelity from our formula, so it corresponds to the paper's "GT-Weighted" variant, not to their neural-network predictor.

**Results.**

![Fidelity vs. mean waiting time](docs/figures/tradeoff_mean_wait.png)

![Fidelity vs. 95th-percentile waiting time](docs/figures/tradeoff_p95_wait.png)

Waiting time when both rules reach the same mean fidelity (averaged over workloads, full table in [`docs/results_matched.md`](docs/results_matched.md)):

| Rate | Fidelity | Paper rule: mean / 95% wait | Wait-aware: mean / 95% wait |
|---|---|---|---|
| 2.5 /s | 0.37 | 0.46 s / 2.16 s | **0.18 s / 0.78 s** |
| 3.0 /s | 0.37 | 1.28 s / 5.74 s | **0.43 s / 1.38 s** |
| 3.5 /s | 0.36 | 2.45 s / 12.50 s | **0.67 s / 1.97 s** |
| 3.0 /s | 0.40 | 5.53 s / 22.95 s | 3.73 s / 9.48 s |

**Findings.**
- Always choosing the best device gives the highest fidelity (0.42) but overloads it: the fastest device is never used, and the mean wait grows to 40-60 s.
- At a mean fidelity of 0.36 to 0.37, the wait-aware rule mostly cuts the mean wait by about 2.5 to 3.5x and the 95th-percentile wait by about 3 to 6x compared with the paper rule. It waits less in nearly every individual workload.
- The gain shrinks as fidelity rises: at 0.38 it is about 1.2 to 3x, and from about 0.39 at the highest arrival rate the mean waits of both rules are similar (the 95th-percentile wait stays lower). Near the maximum fidelity both rules send most circuits to the same device.
- The wait-aware rule also beats round-robin on both axes for a range of w (higher fidelity and less waiting).
- Trade-off: the wait-aware rule balances by time, not by job count, so jobs are spread less evenly by count (higher load CV).

### Experiment 1b: the same comparison with real circuits (Qiskit)

Random gate counts are replaced by standard benchmark circuits built with **Qiskit**: GHZ, QFT, QAOA (MaxCut on a ring), a VQE ansatz (`efficient_su2`) and random circuits, 4 to 26 qubits. Each circuit is **transpiled with Qiskit for every QPU** it fits on (native gates rz, sx, x, cz; the device's grid layout; optimisation level 2, as in the paper), so routing SWAPs are included in the gate counts, depth, fidelity and runtime. Circuits whose qubits interact only with neighbours (GHZ, QAOA on a ring, VQE) need no extra gates; QFT and random circuits need about 1.6 to 4.2 times more two-qubit gates after routing, and on the long, thin `fast_26` (2x13 grid) the most.

![Fidelity vs. mean waiting time, Qiskit benchmark circuits](docs/figures/tradeoff_mean_wait_benchmark.png)

| Rate | Fidelity | Paper rule: mean / 95% wait | Wait-aware: mean / 95% wait |
|---|---|---|---|
| 2.5 /s | 0.42 | 0.52 s / 2.28 s | **0.21 s / 0.84 s** |
| 3.0 /s | 0.42 | 1.30 s / 5.15 s | **0.39 s / 1.28 s** |
| 3.5 /s | 0.42 | 4.01 s / 17.42 s | **1.04 s / 2.72 s** |
| 3.0 /s | 0.45 | 2.47 s / 9.56 s | **1.36 s / 3.95 s** |

The pattern from Experiment 1 holds with transpiled circuits: at the same mean fidelity the wait-aware rule waits about 2 to 4 times less, in nearly every workload (full table in [`docs/results_matched_benchmark.md`](docs/results_matched_benchmark.md)). The curves again meet close to the maximum fidelity. Large QFT and random circuits reach almost zero fidelity on every device after routing, which is realistic for current hardware.

**Limitations.** Devices are invented; fidelity and runtime come from simple formulas (Experiment 1b adds Qiskit transpilation and routing, but there is still no decoherence, crosstalk or drift); device-average error rates instead of per-qubit calibration; one time scale (5 s) for the wait-aware rule; the paper did not optimise for waiting time, so this is an extension of its rule, not a comparison of their method.

**Reproduce.**

```bash
pip install -e ".[dev,plot,quantum]"
python3 experiments/run_experiment.py     # about 3 s, writes results/
python3 experiments/plot_results.py       # writes docs/figures/ and docs/results_matched.md

# Experiment 1b, Qiskit benchmark circuits (about 10 s)
python3 experiments/run_experiment.py --workload benchmark --output results_benchmark
python3 experiments/plot_results.py --results results_benchmark --tag benchmark \
    --targets 0.41 0.42 0.43 0.44 0.45 --note "5 workloads of 500 Qiskit benchmark circuits, transpiled per QPU"

# Measure Qiskit Aer simulation times on this machine (used by the simulator model)
python3 experiments/calibrate_simulator.py
```

**Tools.** Python, NumPy, Qiskit (circuit library, transpiler), Qiskit Aer (statevector simulation timing), matplotlib, pytest.

**Next ideas.** Treat fidelity as an imperfect prediction and correct it with recent errors (as AEES does for runtime); add idle-time decoherence using the runtime model; test other time scales and device mixes.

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
| Synthetic quantum workload generator (circuit width, depth, shots; hybrid iterations planned) | 🔄 |
| Classical workload from real HPC traces (e.g. HPC2N, as in AEES) | ⏳ |
| Discrete-event simulation engine (arrival and finish events, multi-node jobs; checked against the Experiment 1 simulator) | ✅ |
| QPU runtime model (shots, circuit depth, gate times, setup overhead; calibration overhead planned) | 🔄 |
| GPU simulator cost model (runtime and memory vs. qubit count; CPU speed measured with Qiskit Aer, GPU speed-up assumed) | ✅ |
| Fidelity estimate per execution target (product of gate and readout success rates, as in Eq. 1 of Fulginiti et al.) | ✅ |
| Qiskit integration: benchmark circuits (GHZ, QFT, QAOA, VQE, random), transpiling per QPU layout, Aer simulation timing | ✅ |
| QPU calibration windows and error-rate drift | ⏳ |
| Multi-QPU policies: round-robin, best fidelity, paper rule (Eq. 3), wait-aware rule | ✅ |
| Baseline schedulers: FCFS, EASY backfilling, QPU-first, simulator-first | ⏳ |
| Adaptive hybrid scheduler (QPU vs. GPU simulation decision, error- and energy-aware) | ⏳ |
| Co-scheduling for hybrid jobs to reduce idle classical nodes | ⏳ |
| Evaluation metrics and plots | ✅ |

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
│   ├── simulator.py            # Mini simulator for Experiment 1
│   ├── engine.py               # Discrete-event engine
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
- Optional: Qiskit and Qiskit Aer (benchmark circuits, transpiling per QPU, simulator timing): `pip install -e ".[quantum]"`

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
