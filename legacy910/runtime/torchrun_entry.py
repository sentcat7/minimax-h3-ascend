"""External-torchrun bootstrap utilities for the legacy d801 runtime.

The module owns exactly one HCCL WORLD created by ``torchrun``.  It is also the
shared bootstrap used by SGLang integration smoke tests.  Model-parallel group
construction is intentionally delegated to SGLang after this bootstrap so that
it can reuse the pre-existing HCCL WORLD rather than create a second one.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

_CONTROL_GROUP = None


@dataclass(frozen=True)
class RuntimeContext:
    rank: int
    local_rank: int
    world_size: int
    hccl_world_size: int
    control_world_size: int


def _require_env_int(name: str) -> int:
    try:
        return int(os.environ[name])
    except KeyError as error:
        raise RuntimeError(f"torchrun environment is missing {name}") from error


def bootstrap() -> RuntimeContext:
    """Initialize exactly one HCCL world before importing model code."""
    rank = _require_env_int("RANK")
    local_rank = _require_env_int("LOCAL_RANK")
    world_size = _require_env_int("WORLD_SIZE")
    rank_log_dir = Path("/data/h3/logs/ascend") / str(rank)
    rank_log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["ASCEND_PROCESS_LOG_PATH"] = str(rank_log_dir)

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401  # Registers the HCCL backend with PyTorch.

    if world_size != 8:
        raise RuntimeError(f"legacy H3 external torchrun requires WORLD_SIZE=8, got {world_size}")

    torch.npu.set_device(local_rank)
    dist.init_process_group(
        backend="hccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=int(os.getenv("HCCL_EXEC_TIMEOUT", "1800"))),
    )
    global _CONTROL_GROUP
    control_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
    _CONTROL_GROUP = control_group
    return RuntimeContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        hccl_world_size=dist.get_world_size(),
        control_world_size=dist.get_world_size(control_group),
    )


def get_control_group():
    if _CONTROL_GROUP is None:
        raise RuntimeError("legacy d801 Gloo control group is not initialized")
    return _CONTROL_GROUP


def shutdown() -> None:
    """Release the control group and launcher-owned WORLD exactly once."""
    global _CONTROL_GROUP
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        _CONTROL_GROUP = None
        return
    if _CONTROL_GROUP is not None:
        try:
            dist.destroy_process_group(_CONTROL_GROUP)
        finally:
            _CONTROL_GROUP = None
    dist.destroy_process_group()


def run_bootstrap_smoke() -> int:
    """Validate the HCCL WORLD only; this does not import SGLang."""
    context = bootstrap()
    import torch
    import torch.distributed as dist

    sample = torch.tensor(
        [context.rank + 1], device=f"npu:{context.local_rank}", dtype=torch.float32
    )
    dist.all_reduce(sample, op=dist.ReduceOp.SUM)
    if sample.item() != 36.0:
        raise RuntimeError(f"unexpected HCCL world all-reduce value: {sample.item()}")

    result_dir = Path(os.getenv("H3_TORCHRUN_SMOKE_DIR", "/data/h3/outputs/torchrun-bootstrap"))
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / f"rank{context.rank}.json").write_text(
        json.dumps({**asdict(context), "all_reduce": sample.item()}, indent=2) + "\n",
        encoding="utf-8",
    )
    dist.barrier()
    if context.rank == 0:
        (result_dir / "SUCCESS").write_text(
            "external torchrun HCCL bootstrap passed\n", encoding="utf-8"
        )
    dist.destroy_process_group()
    return 0


def main() -> int:
    return run_bootstrap_smoke()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"legacy d801 torchrun bootstrap failed: {error}", file=sys.stderr)
        raise
