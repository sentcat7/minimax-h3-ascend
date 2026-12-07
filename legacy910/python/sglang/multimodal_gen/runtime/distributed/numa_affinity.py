"""Opt-in NUMA affinity for the 8-rank legacy d801 H3 runtime."""
from __future__ import annotations

import os
from pathlib import Path


# Device indices on bms-32fa are interleaved across the four PCIe NUMA nodes:
# NPU0/4 -> node6, NPU1/5 -> node4, NPU2/6 -> node2, NPU3/7 -> node0.
# Keep the map overridable for a different chassis, but make this deployed
# d801 topology the audited default.
DEFAULT_NUMA_NODE_MAP = (6, 4, 2, 0, 6, 4, 2, 0)


def parse_cpu_list(value: str) -> tuple[int, ...]:
    cpus: list[int] = []
    for raw_part in value.strip().split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_raw, stop_raw = part.split("-", 1)
            start, stop = int(start_raw), int(stop_raw)
            if start < 0 or stop < start:
                raise ValueError(f"invalid CPU range: {part!r}")
            cpus.extend(range(start, stop + 1))
        else:
            cpu = int(part)
            if cpu < 0:
                raise ValueError(f"invalid CPU number: {part!r}")
            cpus.append(cpu)
    if not cpus or len(set(cpus)) != len(cpus):
        raise ValueError(f"CPU list must be non-empty and unique: {value!r}")
    return tuple(cpus)


def parse_numa_node_map(value: str | None = None) -> tuple[int, ...]:
    if value is None or not value.strip():
        return DEFAULT_NUMA_NODE_MAP
    try:
        nodes = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise ValueError("H3_NUMA_NODE_MAP must contain integer NUMA nodes") from exc
    if len(nodes) != 8 or min(nodes) < 0:
        raise ValueError("H3_NUMA_NODE_MAP must contain exactly 8 non-negative nodes")
    return nodes


def affinity_plan(
    local_rank: int,
    *,
    node_map: tuple[int, ...],
    node_cpus: tuple[int, ...],
) -> tuple[int, tuple[int, ...]]:
    if local_rank < 0 or local_rank >= len(node_map):
        raise ValueError(f"local rank is outside NUMA map: {local_rank}")
    node = node_map[local_rank]
    peer_ranks = [rank for rank, rank_node in enumerate(node_map) if rank_node == node]
    peer_index = peer_ranks.index(local_rank)
    if len(node_cpus) < len(peer_ranks):
        raise ValueError(f"NUMA node {node} has fewer CPUs than assigned ranks")
    base, remainder = divmod(len(node_cpus), len(peer_ranks))
    start = peer_index * base + min(peer_index, remainder)
    count = base + (1 if peer_index < remainder else 0)
    return node, node_cpus[start : start + count]


def bind_legacy_d801_rank_to_numa(local_rank: int) -> dict[str, object] | None:
    """Bind this worker when H3_NUMA_BIND=1 and return audit metadata."""
    if os.getenv("H3_NUMA_BIND", "0") != "1":
        return None
    node_map = parse_numa_node_map(os.getenv("H3_NUMA_NODE_MAP"))
    node = node_map[local_rank]
    cpulist_path = Path(f"/sys/devices/system/node/node{node}/cpulist")
    try:
        node_cpus = parse_cpu_list(cpulist_path.read_text(encoding="ascii"))
    except OSError as exc:
        raise RuntimeError(f"cannot read NUMA CPU list: {cpulist_path}") from exc
    _, assigned_cpus = affinity_plan(
        local_rank, node_map=node_map, node_cpus=node_cpus
    )
    os.sched_setaffinity(0, assigned_cpus)

    thread_count = len(assigned_cpus)
    os.environ["OMP_NUM_THREADS"] = str(thread_count)
    os.environ["MKL_NUM_THREADS"] = str(thread_count)
    return {
        "local_rank": local_rank,
        "numa_node": node,
        "cpus": assigned_cpus,
        "omp_threads": thread_count,
        # The persistent container's default seccomp profile rejects
        # set_mempolicy.  Binding before model construction preserves Linux's
        # default first-touch locality without pretending an explicit mbind
        # succeeded.
        "memory_policy": "default_first_touch",
    }
