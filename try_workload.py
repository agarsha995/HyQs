from hyqs.workload import WorkloadConfig, generate_quantum_jobs

jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=10), seed=1)
for j in jobs:
    c = j.circuit
    print(f"job {j.job_id}: arrives at {j.submit_time:5.2f}s  "
          f"qubits={c.num_qubits:2d}  depth={c.depth:3d}  "
          f"1q={c.num_1q_gates:4d}  2q={c.num_2q_gates:4d}  shots={c.shots}")