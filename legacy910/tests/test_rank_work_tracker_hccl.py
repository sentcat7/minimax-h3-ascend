"""Eight-rank HCCL smoke test for legacy d801 participation evidence."""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from sglang.multimodal_gen.runtime.distributed.rank_work_tracker import (
    get_rank_work_tracker,
)


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        tracker = get_rank_work_tracker()
        assert tracker.enabled(), "set H3_REQUIRE_ALL_RANKS_ACTIVE=1"
        tracker.begin_request("rank-work-tracker-hccl")
        for _ in range(50):
            tracker.text_encoder_layer()
        for _ in range(2):
            tracker.dit_block()
            tracker.packed_attention(448)
        payload = torch.ones(8, device=f"npu:{local_rank}", dtype=torch.float16)
        tracker.collective(payload)
        dist.all_reduce(payload)
        tracker.vae_tiles(1, 4096)
        tracker.finish_request(success=True)
        dist.barrier()
        if dist.get_rank() == 0:
            report_dir = Path(os.environ["H3_RANK_EVIDENCE_DIR"])
            report = report_dir / "rank-work-tracker-hccl.rank-participation.json"
            assert report.is_file(), f"missing report: {report}"
            print(f"RANK_WORK_TRACKER_HCCL_OK {report}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
