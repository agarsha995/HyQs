import csv
from pathlib import Path

import pytest

from hyqs.config import load_system
from hyqs.experiment import aggregate, build_policies, run_grid, write_csv
from hyqs.resources import ResourceKind
from hyqs.workload import WorkloadConfig

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "three_qpus.yaml"


def qpus():
    return load_system(CONFIG).of_kind(ResourceKind.QPU)


def small_grid():
    return run_grid(qpus(), WorkloadConfig(num_jobs=40), rates=[2.0, 3.0],
                    seeds=[0, 1], weights=[0.0, 0.5, 1.0])


def test_build_policies():
    policies = build_policies(["a", "b"], [0.2, 0.8], time_scale=5.0)
    families = [f for f, _, _ in policies]
    assert families == ["round_robin", "best_fidelity", "paper", "paper", "wait_aware", "wait_aware"]
    assert [w for _, w, _ in policies] == [None, None, 0.2, 0.8, 0.2, 0.8]


def test_grid_has_one_row_per_run():
    rows = small_grid()
    # 2 rates x 2 seeds x (2 + 2*3) policies
    assert len(rows) == 2 * 2 * 8
    assert {r["rate"] for r in rows} == {2.0, 3.0}
    assert all("mean_fidelity" in r and "share_precise_20" in r for r in rows)


def test_grid_is_reproducible():
    assert small_grid() == small_grid()


def test_aggregate_means_and_std():
    rows = [
        {"family": "x", "w": 0.5, "rate": 1.0, "seed": 0, "mean_wait": 1.0},
        {"family": "x", "w": 0.5, "rate": 1.0, "seed": 1, "mean_wait": 3.0},
        {"family": "y", "w": None, "rate": 1.0, "seed": 0, "mean_wait": 5.0},
    ]
    out = {(r["family"], r["w"]): r for r in aggregate(rows)}
    assert out[("x", 0.5)]["mean_wait_mean"] == 2.0
    assert out[("x", 0.5)]["mean_wait_std"] == pytest.approx(2 ** 0.5)
    assert out[("x", 0.5)]["seeds"] == 2
    assert out[("y", None)]["mean_wait_std"] == 0.0


def test_aggregate_full_grid():
    summary = aggregate(small_grid())
    assert len(summary) == 2 * 8  # per rate and policy
    assert all(r["seeds"] == 2 for r in summary)


def test_write_csv(tmp_path):
    rows = small_grid()
    path = tmp_path / "out" / "raw.csv"
    write_csv(rows, path)
    with open(path) as f:
        read = list(csv.DictReader(f))
    assert len(read) == len(rows)
    assert read[0]["w"] == ""  # round-robin has no weight


def test_write_empty_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_csv([], tmp_path / "x.csv")
