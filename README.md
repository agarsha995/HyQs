# HyQS: Hybrid HPC-Quantum Scheduler

HyQS is a simulation framework for scheduling workloads on hybrid systems that combine classical HPC resources (CPUs, GPUs) with quantum processing units (QPUs). It decides where and when each job should run: on CPU, on GPU, on a real QPU, or on a GPU-based quantum simulator. It weighs waiting time, runtime, result quality and energy.

HyQS extends ideas from my master's thesis, **AEES (Adaptive Error-aware Energy-efficient Scheduler)**, which schedules jobs on heterogeneous CPU/GPU HPC systems. HyQS adds quantum resources and hybrid quantum-classical workflows to that model.

> **Status:** Work in progress. Features marked ✅ are implemented, 🔄 are in progress, and ⏳ are planned. Finished so far: Experiment 1 (scheduling across several QPUs) and Experiment 2 (QPU or GPU simulation).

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

## Experiment 2: run on a QPU or simulate on a GPU?

**Question.** Small circuits can be simulated exactly on classical hardware, often faster than a QPU can run them. Large circuits cannot: a statevector needs 16 x 2^n bytes, so a 4 x 40 GB GPU node stops at 33 qubits. Which circuits should go where when QPUs and a simulator share one system?

**Simulator model (step L).** Simulation time = c0 + c1 x gates x 2^n. c0 and c1 were **measured with Qiskit Aer** on a 16-thread laptop (`experiments/calibrate_simulator.py`, see `docs/figures/aer_calibration.png`). No GPU was available, so the GPU node is modelled as the measured CPU with an **assumed** 10x, 20x or 50x speed-up and 0.05 s extra setup per job; every result is shown for all three. Shots add no time (all are sampled from one final state), and the simulator needs no routing.

![GPU simulation vs. QPU runtime](docs/figures/sim_vs_qpu.png)

Below about 25 qubits the simulation is 10 to 15 times faster than a QPU job and exact. Above that its time doubles with every qubit, and above 33 qubits it is impossible.

**Setup.** QPUs with 20, 26 and 27 qubits (as in Experiment 1) plus an invented, noisier **54-qubit** QPU, and one GPU node ([`configs/hybrid_system.yaml`](configs/hybrid_system.yaml)). 500 Qiskit benchmark circuits per workload, 4 to 50 qubits, transpiled for every QPU; above 33 qubits only shallow families (GHZ, VQE, QAOA), because deep ones (QFT, random) reach fidelity ~0 at that size on any QPU. 3 and 4 circuits per second, 5 workloads each.

**Policies.**

| Policy | Rule |
|---|---|
| QPU-first | a QPU whenever one fits (the one that finishes first) |
| Simulator-first | simulate whenever the circuit fits in GPU memory |
| **Adaptive (this project)** | target with the highest w x fidelity - (1 - w) x (wait + runtime) / 5 s, with simulation counted as fidelity 1 (the Experiment 1 rule, extended to the GPU) |
| Adaptive + energy | the same, minus 1.0 x extra energy / 10 kJ, where extra energy = (busy - idle power) x runtime |

**Results.**

![Fidelity vs. waiting time, QPU or GPU](docs/figures/hybrid_tradeoff.png)

At 3 circuits per second with the 20x GPU (full table, all speed-ups and rates, in [`docs/results_hybrid.md`](docs/results_hybrid.md)):

| Policy | Mean fidelity | Mean wait | 95% wait | Share simulated |
|---|---|---|---|---|
| QPU-first | 0.235 | 8.1 s | 31.8 s | 0% |
| Simulator-first | 0.663 | 692 s | 2256 s | 62% |
| Adaptive, w = 0.5 | 0.489 | **4.6 s** | **18.7 s** | 34% |
| Adaptive + energy, w = 0.5 | **0.530** | 4.9 s | 18.9 s | 43% |

![Where the adaptive rule sends circuits](docs/figures/hybrid_placement.png)

**Findings.**
- **Simulator-first gives the best fidelity but is unusable:** a few 28 to 33-qubit simulations take minutes and block the single GPU, so circuits wait 4 to 24 minutes on average, depending on the assumed GPU speed.
- **The adaptive rule beats QPU-first on both axes:** 1.6 to 2.3 times the fidelity (0.39 to 0.53 instead of 0.24) with shorter waits, at both arrival rates and for every tested GPU speed-up (10x, 20x, 50x). A faster GPU shifts more work to simulation and raises fidelity, but the conclusion does not depend on the assumed value.
- **Where circuits go:** small circuits are mostly simulated; around 30 qubits the rule moves to the QPUs because simulation becomes slow; above 33 qubits only the 54-qubit QPU is possible. Small circuits still go to QPUs when the GPU is busy with a larger simulation.
- **A greedy choice can hurt overall:** at 3 circuits per second, a very high w (0.9) is worse than w = 0.5 on both fidelity and waiting. It sends mid-size circuits to the GPU for their exact result, which blocks the GPU for many small circuits that would also have been simulated. The rule decides one circuit at a time and cannot see this.
- **The energy term helps, but mostly indirectly:** a QPU job adds about 5 to 7 kW, a GPU job about 1.2 kW, so the energy term pushes more small circuits to the GPU. That raised fidelity (0.53 vs. 0.49) at almost the same waiting time, which suggests the 5 s time scale under-values simulation for small circuits. Tuning it is future work.
- At 4 circuits per second the 54-qubit QPU, the only device for circuits above 33 qubits, is close to saturated, so waits grow for every policy.

**Limitations.** QPUs are invented and their fidelity is a simple estimate; the GPU speed is assumed (shown for three values); one GPU node; the rule is greedy, deciding one circuit at a time; the simulation fidelity of 1 counts an exact result as perfect, while a QPU result with fidelity 0.3 can still be useful for some algorithms.

**Reproduce.**

```bash
python3 experiments/calibrate_simulator.py   # measure Aer on your machine (a few minutes)
python3 experiments/sim_vs_qpu.py            # GPU vs. QPU runtime figure
python3 experiments/run_hybrid.py            # Experiment 2, about 20 s
```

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
| Hybrid baselines: QPU-first, simulator-first | ✅ |
| Classical baseline schedulers: FCFS, EASY backfilling | ⏳ |
| Adaptive hybrid scheduler (QPU vs. GPU simulation decision, fidelity-, wait- and energy-aware) | ✅ |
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
