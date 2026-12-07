"""Eight-rank failure-protocol smoke with one controlled pre-collective failure."""
from __future__ import annotations

import json
import os
from pathlib import Path

from failure_protocol import DistributedRequestFailure, FailureProtocol
from torchrun_entry import bootstrap


def main() -> int:
    context = bootstrap()
    import torch.distributed as dist

    request_id = "failure-protocol-smoke"
    protocol = FailureProtocol(request_id)
    try:
        if context.rank == int(os.getenv("H3_FAILURE_INJECT_RANK", "3")):
            raise RuntimeError("injected encoder-stage failure")
    except Exception as error:
        protocol.record_exception("text_encoder", error)

    aborted = False
    try:
        protocol.checkpoint("dit")
    except DistributedRequestFailure:
        aborted = True
    if not aborted:
        raise RuntimeError("injected request was not globally aborted")

    result_dir = Path(os.getenv("H3_FAILURE_SMOKE_DIR", "/data/h3/outputs/failure-protocol-smoke"))
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / f"rank{context.rank}.json").write_text(
        json.dumps({"rank": context.rank, "globally_aborted": aborted}, indent=2) + "\n",
        encoding="utf-8",
    )
    dist.barrier()
    if context.rank == 0:
        failures = list(Path(os.getenv("H3_FAILURE_DIR", "/data/h3/outputs/failures")).glob(f"{request_id}.rank-*.failure.json"))
        if len(failures) != 1:
            raise RuntimeError(f"expected exactly one injected failure artifact, found {len(failures)}")
        (result_dir / "SUCCESS").write_text("distributed failure protocol passed\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
