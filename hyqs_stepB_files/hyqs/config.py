"""Load a system description (the list of resources) from a YAML file.

Example file (see configs/three_qpus.yaml):

    name: my_system
    resources:
      - kind: qpu
        name: qpu_a
        num_qubits: 20
        power_idle_w: 20000
        power_busy_w: 25000
        two_qubit_error: 0.005
      - kind: cpu
        name: cpu0
        cores: 32
        power_idle_w: 100
        power_busy_w: 300

Every field of the matching class in hyqs.resources can be set. Fields that
are left out use the class defaults. Unknown fields are rejected, so typos
like `two_qubit_eror` are caught instead of silently ignored.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import yaml

from hyqs.resources import CPUNode, GPUNode, QPU, Resource, ResourcePool

_CLASSES: dict[str, type[Resource]] = {"cpu": CPUNode, "gpu": GPUNode, "qpu": QPU}

# Fields a config file may not set: they describe simulation state, not hardware.
_STATE_FIELDS = {"free_at", "busy_time", "kind"}


def _allowed_fields(cls: type[Resource]) -> set[str]:
    return {f.name for f in dataclasses.fields(cls) if f.init} - _STATE_FIELDS


def resource_from_dict(entry: dict) -> Resource:
    """Build one resource from a config entry like {'kind': 'qpu', 'name': ...}."""
    entry = dict(entry)
    kind = entry.pop("kind", None)
    if kind not in _CLASSES:
        raise ValueError(f"unknown or missing kind {kind!r}, expected one of {sorted(_CLASSES)}")
    cls = _CLASSES[kind]

    unknown = set(entry) - _allowed_fields(cls)
    if unknown:
        raise ValueError(f"{entry.get('name', '?')}: unknown fields {sorted(unknown)} for kind {kind!r}")
    for required in ("name", "power_idle_w", "power_busy_w"):
        if required not in entry:
            raise ValueError(f"{entry.get('name', '?')}: missing required field {required!r}")

    return cls(**entry)


def load_system(path: str | Path) -> ResourcePool:
    """Read a YAML system description and return a ResourcePool."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or not isinstance(data.get("resources"), list):
        raise ValueError(f"{path}: expected a mapping with a 'resources' list")
    if not data["resources"]:
        raise ValueError(f"{path}: the 'resources' list is empty")
    return ResourcePool([resource_from_dict(e) for e in data["resources"]])
