"""Pure contract tests for legacy d801 rank-to-NUMA planning."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest


LEGACY_PYTHON = Path(__file__).parents[1] / "python"
sys.path.insert(0, str(LEGACY_PYTHON))

from sglang.multimodal_gen.runtime.distributed.numa_affinity import (  # noqa: E402
    DEFAULT_NUMA_NODE_MAP,
    affinity_plan,
    parse_cpu_list,
    parse_numa_node_map,
)


def test_real_machine_cpu_ranges_split_per_rank() -> None:
    node6_cpus = parse_cpu_list("144-167")

    assert affinity_plan(
        0, node_map=DEFAULT_NUMA_NODE_MAP, node_cpus=node6_cpus
    ) == (6, tuple(range(144, 156)))
    assert affinity_plan(
        4, node_map=DEFAULT_NUMA_NODE_MAP, node_cpus=node6_cpus
    ) == (6, tuple(range(156, 168)))


def test_all_eight_ranks_map_to_real_machine_nodes() -> None:
    plans = []
    for rank, node in enumerate(DEFAULT_NUMA_NODE_MAP):
        cpus = tuple(range(node * 24, node * 24 + 24))
        plans.append(affinity_plan(rank, node_map=DEFAULT_NUMA_NODE_MAP, node_cpus=cpus))

    assert [node for node, _ in plans] == [6, 4, 2, 0, 6, 4, 2, 0]
    assert all(len(cpus) == 12 for _, cpus in plans)


@pytest.mark.parametrize("value", ("", "0,0,2", "0,0,2,2,4,4,6,-1", "x"))
def test_invalid_numa_map_is_rejected(value: str) -> None:
    if value == "":
        assert parse_numa_node_map(value) == DEFAULT_NUMA_NODE_MAP
    else:
        with pytest.raises(ValueError):
            parse_numa_node_map(value)


@pytest.mark.parametrize("value", ("", "4-2", "1,1", "-1"))
def test_invalid_cpu_list_is_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        parse_cpu_list(value)
