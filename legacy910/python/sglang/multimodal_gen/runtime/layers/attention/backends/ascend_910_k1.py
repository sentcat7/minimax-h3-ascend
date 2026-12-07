"""Legacy Ascend 910 K1 custom-op interface for dense H3 DiT attention.

K1 intentionally supports one narrow kernel contract only: non-causal dense
FP16 attention with Q=K=V shaped ``[T, 7, 128]``, contiguous and zero-offset.
The varlen wrapper preserves packed segment boundaries by materializing each
non-empty segment independently before invoking that dense kernel. Causal
attention, GQA, BF16, and malformed packed metadata fail closed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from sglang.multimodal_gen.runtime.distributed.rank_work_tracker import (
    get_rank_work_tracker,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


class Ascend910K1Metadata:
    pass


class Ascend910K1MetadataBuilder(AttentionMetadataBuilder):
    def __init__(self) -> None:
        pass

    def prepare(self) -> None:
        pass

    def build(self, **kwargs: dict[str, Any]) -> AttentionMetadata:
        return Ascend910K1Metadata()


def _library_candidates() -> tuple[Path, ...]:
    configured = os.getenv("H3_ASCEND910_K1_LIBRARY", "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser().resolve())

    here = Path(__file__).resolve()
    # Avoid recursive scans from the vendored package up to `/`. Locate the
    # repository root by its legacy910 directory, then inspect only the custom
    # op build directory and the module directory.
    repository_root = next(
        (parent for parent in here.parents if (parent / "legacy910").is_dir()),
        None,
    )
    candidates.extend(sorted(here.parent.glob("_h3_ascend910_k1*.so")))
    if repository_root is not None:
        custom_op = repository_root / "legacy910/custom_ops/ascend910_k1"
        candidates.extend(sorted(custom_op.glob("_h3_ascend910_k1*.so")))
        candidates.extend(
            sorted(custom_op.glob("build/**/_h3_ascend910_k1*.so"))
        )
    return tuple(dict.fromkeys(candidates))


def _load_custom_op() -> None:
    if hasattr(torch.ops, "h3_legacy910") and hasattr(
        torch.ops.h3_legacy910, "attention_k1"
    ):
        return
    failures: list[str] = []
    for candidate in _library_candidates():
        if not candidate.is_file():
            continue
        try:
            torch.ops.load_library(str(candidate))
        except Exception as error:
            failures.append(f"{candidate}: {error}")
            continue
        if hasattr(torch.ops, "h3_legacy910") and hasattr(
            torch.ops.h3_legacy910, "attention_k1"
        ):
            return
    detail = "; ".join(failures[:4]) if failures else "no compiled library found"
    raise RuntimeError(
        "legacy Ascend910 K1 custom op is unavailable; build the repository "
        f"skeleton and set H3_ASCEND910_K1_LIBRARY. Detail: {detail}"
    )


def validate_k1_contract(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    require_npu: bool = True,
) -> None:
    if causal:
        raise RuntimeError("legacy Ascend910 K1 does not support causal attention")
    if (num_heads, num_kv_heads, head_size) != (7, 7, 128):
        raise RuntimeError(
            "legacy Ascend910 K1 supports dense DiT H=7, KVH=7, D=128 only; "
            f"got H={num_heads}, KVH={num_kv_heads}, D={head_size}"
        )
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise RuntimeError("legacy Ascend910 K1 requires dense [T,7,128] tensors")
    if query.shape != key.shape or query.shape != value.shape:
        raise RuntimeError(
            "legacy Ascend910 K1 does not support GQA or unequal Q/K/V lengths"
        )
    if tuple(query.shape[1:]) != (7, 128):
        raise RuntimeError(
            f"legacy Ascend910 K1 requires [T,7,128], got {tuple(query.shape)}"
        )
    for name, tensor in (("query", query), ("key", key), ("value", value)):
        if tensor.dtype != torch.float16:
            raise RuntimeError(
                f"legacy Ascend910 K1 requires FP16 {name}, got {tensor.dtype}"
            )
        if not tensor.is_contiguous() or tensor.storage_offset() != 0:
            raise RuntimeError(
                f"legacy Ascend910 K1 requires contiguous zero-offset {name}"
            )
        if tensor.device != query.device:
            raise RuntimeError("legacy Ascend910 K1 requires Q/K/V on one device")
    if require_npu and query.device.type != "npu":
        raise RuntimeError(
            f"legacy Ascend910 K1 requires an NPU tensor, got {query.device.type}"
        )


def attention_k1(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    softmax_scale: float,
    causal: bool = False,
    num_heads: int = 7,
    num_kv_heads: int = 7,
    head_size: int = 128,
) -> torch.Tensor:
    validate_k1_contract(
        query,
        key,
        value,
        causal=causal,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
    )
    _load_custom_op()
    output = torch.ops.h3_legacy910.attention_k1(
        query,
        key,
        value,
        float(softmax_scale),
    )
    if output.shape != query.shape or output.dtype != torch.float16:
        raise RuntimeError(
            "legacy Ascend910 K1 returned an invalid output contract: "
            f"shape={tuple(output.shape)}, dtype={output.dtype}"
        )
    if not output.is_contiguous() or output.storage_offset() != 0:
        raise RuntimeError("legacy Ascend910 K1 output must be contiguous and zero-offset")
    return output


class Ascend910K1Backend(AttentionBackend):
    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.ASCEND_910_EXACT

    @staticmethod
    def get_impl_cls() -> type["Ascend910K1Impl"]:
        return Ascend910K1Impl

    @staticmethod
    def get_metadata_cls() -> type["AttentionMetadata"]:
        return Ascend910K1Metadata

    @staticmethod
    def get_builder_cls() -> type["AttentionMetadataBuilder"]:
        return Ascend910K1MetadataBuilder

    @classmethod
    def supports_ring_rotation(cls) -> bool:
        return False


class Ascend910K1Impl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args: Any,
    ) -> None:
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads or num_heads)
        self.head_size = int(head_size)
        self.causal = bool(causal)
        self.softmax_scale = float(softmax_scale)
        self.prefix = prefix
        self._capture_dir = os.getenv("H3_K1_CAPTURE_DIR", "").strip()
        self._capture_count = 0
        if self.causal:
            raise RuntimeError("legacy Ascend910 K1 does not support causal attention")
        if (self.num_heads, self.num_kv_heads, self.head_size) != (7, 7, 128):
            raise RuntimeError(
                "legacy Ascend910 K1 supports dense DiT H=7, KVH=7, D=128 only"
            )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        if query.ndim != 4 or query.shape[0] != 1:
            raise RuntimeError("legacy Ascend910 K1 dense wrapper requires [1,T,7,128]")
        return attention_k1(
            query[0],
            key[0],
            value[0],
            softmax_scale=self.softmax_scale,
            causal=self.causal,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
        ).unsqueeze(0)

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        bounds = (
            tuple(int(item) for item in cu_seqlens_host)
            if cu_seqlens_host is not None
            else tuple(int(item) for item in cu_seqlens.cpu().tolist())
        )
        if (
            len(bounds) < 2
            or bounds[0] != 0
            or bounds[-1] != query.shape[0]
            or any(stop < start for start, stop in zip(bounds[:-1], bounds[1:]))
        ):
            raise ValueError(
                f"Invalid packed boundaries {bounds} for T={query.shape[0]}"
            )
        if query.shape != key.shape or query.shape != value.shape:
            raise RuntimeError(
                "legacy Ascend910 K1 packed attention requires equal Q/K/V shapes"
            )

        tracker = get_rank_work_tracker()
        materialize_key = tracker.profile_key(self.prefix, "k1_packed_materialize")
        native_key = tracker.profile_key(self.prefix, "k1_native")
        scatter_key = tracker.profile_key(self.prefix, "k1_output_scatter")
        if native_key is not None:
            tracker.diagnostic_once(
                f"{self.prefix}.k1_contract",
                {
                    "query_shape": list(query.shape),
                    "key_shape": list(key.shape),
                    "value_shape": list(value.shape),
                    "query_stride": list(query.stride()),
                    "key_stride": list(key.stride()),
                    "value_stride": list(value.stride()),
                    "query_storage_offset": int(query.storage_offset()),
                    "key_storage_offset": int(key.storage_offset()),
                    "value_storage_offset": int(value.storage_offset()),
                    "cu_seqlens_host": list(bounds),
                    "max_seqlen": int(max_seqlen),
                },
            )

        output = torch.zeros_like(query)
        skip_h3_padding = os.getenv("H3_910_SKIP_PADDING_SUFFIX", "1") == "1"
        for index, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
            if stop <= start:
                continue
            is_h3_padding_suffix = (
                skip_h3_padding
                and len(bounds) == 3
                and index == 1
                and bounds[1] == int(max_seqlen)
            )
            if is_h3_padding_suffix:
                continue

            with tracker.segment_timed(materialize_key):
                segments = []
                for tensor in (query, key, value):
                    segment = tensor[start:stop]
                    if not segment.is_contiguous() or segment.storage_offset() != 0:
                        segment = segment.clone(memory_format=torch.contiguous_format)
                    if not segment.is_contiguous() or segment.storage_offset() != 0:
                        raise RuntimeError(
                            "legacy Ascend910 K1 packed segment materialization "
                            "did not produce a contiguous zero-offset tensor"
                        )
                    segments.append(segment)

            with tracker.segment_timed(native_key):
                segment_output = attention_k1(
                    segments[0],
                    segments[1],
                    segments[2],
                    softmax_scale=self.softmax_scale,
                    causal=self.causal,
                    num_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_size=self.head_size,
                )
            if self._capture_dir and index == 0:
                self._capture_real_attention(segments, segment_output, bounds, tracker)
            with tracker.segment_timed(scatter_key):
                output[start:stop] = segment_output
        return output

    def _capture_real_attention(self, segments, output, bounds, tracker) -> None:
        """Opt-in rank-local diagnostic; never alter attention tensors/results."""
        if (self.prefix != os.getenv("H3_K1_CAPTURE_PREFIX", "blocks.24.attn")
                or tracker.counters.rank != 0
                or self._capture_count >= int(os.getenv("H3_K1_CAPTURE_LIMIT", "4"))
                or output.shape[0] < int(os.getenv("H3_K1_CAPTURE_MIN_TOKENS", "70000"))):
            return
        self._capture_count += 1
        tokens = output.shape[0]
        # Dense sampling near text/condition/audio rows, plus the entire timeline.
        rows = sorted(set(range(0, min(tokens, 8192), 32)) |
                      {round(i * (tokens - 1) / 31) for i in range(32)})
        ids = torch.tensor(rows, dtype=torch.long, device=output.device)
        artifact = {
            "schema": "minimax-h3-real-k1-capture/v1",
            "prefix": self.prefix, "rank": tracker.counters.rank,
            "ordinal": self._capture_count, "bounds": list(bounds),
            "scale": self.softmax_scale, "indices": rows,
            "query": segments[0].index_select(0, ids).detach().cpu(),
            "key": segments[1].detach().cpu(),
            "value": segments[2].detach().cpu(),
            "actual": output.index_select(0, ids).detach().cpu(),
        }
        directory = Path(self._capture_dir)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"{self.prefix}.rank0.call{self._capture_count}.pt"
        temporary = destination.with_suffix(".pt.part")
        torch.save(artifact, temporary)
        os.replace(temporary, destination)
        print(f"[H3-K1-CAPTURE] {destination} tokens={tokens}", flush=True)


__all__ = [
    "Ascend910K1Backend",
    "Ascend910K1Impl",
    "attention_k1",
    "validate_k1_contract",
]
