"""Fail-closed rank agreement for a single external-torchrun H3 request.

Every rank writes a local diagnostic immediately on an exception.  Ranks that
reach a stage boundary then run an int64 HCCL all-reduce flag before any later
collective.  A nonzero global flag makes all healthy ranks stop at the same
boundary instead of entering a mismatched collective sequence.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class RankFailure:
    request_id: str
    rank: int
    stage: str
    error_type: str
    error_message: str
    monotonic_ns: int


class DistributedRequestFailure(RuntimeError):
    """Raised on every rank after an agreed request failure."""


class FailureProtocol:
    def __init__(self, request_id: str) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("failure protocol requires an initialized process group")
        if dist.get_world_size() != 8:
            raise RuntimeError("legacy H3 failure protocol requires WORLD_SIZE=8")
        self.request_id = request_id
        self._local_failure: RankFailure | None = None

    @property
    def rank(self) -> int:
        return dist.get_rank()

    def _output_dir(self) -> Path:
        path = Path(os.getenv("H3_FAILURE_DIR", "/data/h3/outputs/failures"))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def record_exception(self, stage: str, error: BaseException) -> None:
        if self._local_failure is not None:
            return
        failure = RankFailure(
            request_id=self.request_id,
            rank=self.rank,
            stage=stage,
            error_type=type(error).__name__,
            error_message=str(error),
            monotonic_ns=time.monotonic_ns(),
        )
        self._local_failure = failure
        (self._output_dir() / f"{self.request_id}.rank-{self.rank}.failure.json").write_text(
            json.dumps(asdict(failure), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def checkpoint(self, stage: str) -> None:
        """Collectively stop before the next HCCL stage when any rank failed."""
        device = f"npu:{os.getenv('LOCAL_RANK', '0')}" if hasattr(torch, "npu") else "cpu"
        local_failed = 1 if self._local_failure is not None else 0
        flag = torch.tensor([local_failed], dtype=torch.int64, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item():
            raise DistributedRequestFailure(
                f"request {self.request_id} aborted before stage {stage}; "
                f"local_failed={bool(local_failed)}"
            )
