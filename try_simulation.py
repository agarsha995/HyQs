from hyqs.config import load_system
from hyqs.metrics import summarize
from hyqs.resources import ResourceKind
from hyqs.schedulers import RoundRobin
from hyqs.simulator import simulate
from hyqs.workload import WorkloadConfig, generate_quantum_jobs

qpus = load_system("configs/three_qpus.yaml").of_kind(ResourceKind.QPU)
jobs = generate_quantum_jobs(WorkloadConfig(num_jobs=500, arrival_rate=3.0), seed=1)

result = simulate(jobs, qpus, RoundRobin([q.name for q in qpus]))
s = summarize(result)

print(f"mean fidelity : {s['mean_fidelity']:.3f}")
print(f"mean wait     : {s['mean_wait']:.2f} s   (95%: {s['p95_wait']:.2f} s)")
print(f"load CV       : {s['load_cv']:.3f}")
for name, share in s["job_share"].items():
    print(f"  {name:12s} {share:.0%} of jobs, busy {s['utilisation'][name]:.0%} of the time")