"""T4/T5 smoke: attach SGLang TP8 groups to a preinitialized d801 HCCL WORLD.

Run only under ``torchrun --nproc-per-node=8`` using the legacy environment.
It intentionally does not import a pipeline, load weights, or generate media.
The test proves that SGLang imports after the external bootstrap, aliases its
WORLD and TP8 group to the original HCCL communicator, uses Gloo for all
single-rank control groups, and executes one TP collective on every rank.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from torchrun_entry import RuntimeContext, bootstrap


def _group_backend(dist, group) -> str:
    return str(dist.get_backend(group))


def _write_report(
    result_dir: Path,
    context: RuntimeContext,
    report: dict[str, object],
) -> None:
    (result_dir / f"rank{context.rank}.json").write_text(
        json.dumps({**asdict(context), **report}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    context = bootstrap()
    import torch
    import torch.distributed as dist

    from sglang.multimodal_gen.runtime.distributed import parallel_state

    if parallel_state.world_group_is_initialized():
        raise RuntimeError("SGLang world coordinator was initialized before external attach")

    parallel_state.maybe_init_distributed_environment_and_model_parallel(
        tp_size=8,
        sp_size=1,
        cfg_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        dp_size=1,
        distributed_init_method="env://",
        dist_timeout=int(os.getenv("HCCL_EXEC_TIMEOUT", "1800")),
    )

    world = parallel_state.get_world_group()
    tp = parallel_state.get_tp_group()
    dp = parallel_state.get_dp_group()
    sp = parallel_state.get_sp_group()
    cfg = parallel_state.get_cfg_group()
    pp = parallel_state.get_pp_group()
    vae_decode = parallel_state.get_decode_parallel_group_coordinator()

    if world.device_group is not dist.group.WORLD:
        raise RuntimeError("SGLang world coordinator did not reuse the external HCCL WORLD")
    if tp.device_group is not dist.group.WORLD:
        raise RuntimeError("TP8 group did not reuse the external HCCL WORLD")
    if parallel_state.get_dit_group() is not dist.group.WORLD:
        raise RuntimeError("DiT TP8 group did not reuse the external HCCL WORLD")

    singleton_groups = {"dp": dp, "sp": sp, "cfg": cfg, "pp": pp}
    for name, group in singleton_groups.items():
        if group.world_size != 1:
            raise RuntimeError(f"expected singleton {name} group, got {group.world_size}")
        if _group_backend(dist, group.device_group) != "gloo":
            raise RuntimeError(f"singleton {name} device group must use gloo")
    if vae_decode.device_group is not dist.group.WORLD:
        raise RuntimeError("VAE decode TP8 group did not reuse the external HCCL WORLD")

    sample = torch.tensor(
        [context.rank + 1], device=f"npu:{context.local_rank}", dtype=torch.float32
    )
    tp.all_reduce(sample)
    if sample.item() != 36.0:
        raise RuntimeError(f"unexpected TP8 all-reduce value: {sample.item()}")

    result_dir = Path(os.getenv("H3_SGLANG_TP8_SMOKE_DIR", "/data/h3/outputs/sglang-tp8-smoke"))
    result_dir.mkdir(parents=True, exist_ok=True)
    _write_report(
        result_dir,
        context,
        {
            "world_reused": True,
            "tp_reused": True,
            "dit_reused": True,
            "vae_decode_reused": True,
            "world_backend": _group_backend(dist, world.device_group),
            "tp_backend": _group_backend(dist, tp.device_group),
            "singleton_backends": {
                name: _group_backend(dist, group.device_group)
                for name, group in singleton_groups.items()
            },
            "tp_ranks": tp.ranks,
            "tp_rank": tp.rank_in_group,
            "tp_world_size": tp.world_size,
            "all_reduce": sample.item(),
        },
    )
    dist.barrier()
    # Do not call SGLang's generic teardown in this isolated smoke: it mutates
    # auxiliary process-group globals owned outside this invocation. The process
    # exits immediately after the assertion and torchrun owns worker cleanup.
    dist.barrier()
    if context.rank == 0:
        (result_dir / "SUCCESS").write_text(
            "SGLang TP8 reuses the external HCCL WORLD\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"legacy d801 SGLang TP8 smoke failed: {error}", file=sys.stderr)
        raise
