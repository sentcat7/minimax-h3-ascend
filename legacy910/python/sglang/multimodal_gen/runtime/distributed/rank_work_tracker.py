"""Request-scoped all-rank work evidence for the legacy d801 H3 runtime.

This tracker is deliberately inert unless ``H3_REQUIRE_ALL_RANKS_ACTIVE=1``.
Counters are rank-local Python integers during inference; the only global
synchronization is the request-end all-gather used to reject a pseudo-TP run.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.distributed as dist


_ENABLED_ENV = "H3_REQUIRE_ALL_RANKS_ACTIVE"
_OUTPUT_ENV = "H3_RANK_EVIDENCE_DIR"
_TIMING_ENV = "H3_DIT_BLOCK_PROFILE"
_TIMING_PREFIXES_ENV = "H3_DIT_PROFILE_PREFIXES"
_TIMING_STEP_ENV = "H3_DIT_PROFILE_STEP"
_AUDIO_TELEMETRY_ENV = "H3_AUDIO_DENOISE_TELEMETRY"
_DEFAULT_TIMING_PREFIXES = (
    "blocks.0",
    "blocks.24",
    "blocks.49",
    "token_refiner.blocks.0",
    "token_refiner.blocks.1",
)
_EVIDENCE_FIELDS = (
    "text_encoder_layer_calls",
    "text_presentation_cache_calls",
    "text_presentation_cache_all_hits",
    "dit_block_calls",
    "packed_attention_calls",
    "attention_tokens",
    "hccl_tx_bytes",
    "hccl_rx_bytes",
    "vae_tile_count",
    "vae_pixels",
)
_CORE_REQUIRED_FIELDS = (
    "text_encoder_layer_calls",
    "dit_block_calls",
    "hccl_tx_bytes",
    "hccl_rx_bytes",
    "vae_tile_count",
    "vae_pixels",
)
_OPTIONAL_ATTENTION_FIELDS = ("packed_attention_calls", "attention_tokens")


def classify_rank_evidence(
    rows: list[list[int]],
) -> tuple[str, dict[str, list[int]]]:
    """Classify the attention path and return invalid all-rank evidence.

    Packed-attention counters are path-specific rather than universal work
    evidence.  A request may legitimately use the dense/non-packed path, but
    all ranks must agree on that path.  Core text/DiT/HCCL/VAE participation is
    mandatory regardless of the attention implementation selected.
    """
    if not rows or any(len(row) != len(_EVIDENCE_FIELDS) for row in rows):
        raise ValueError("rank evidence rows must match the evidence field schema")

    columns = {
        name: [int(row[index]) for row in rows]
        for index, name in enumerate(_EVIDENCE_FIELDS)
    }
    failed = {
        name: columns[name]
        for name in _CORE_REQUIRED_FIELDS
        if name != "text_encoder_layer_calls" and min(columns[name]) <= 0
    }

    text_layers = columns["text_encoder_layer_calls"]
    text_cache_calls = columns["text_presentation_cache_calls"]
    text_cache_all_hits = columns["text_presentation_cache_all_hits"]
    exact_text_cache_request = (
        max(text_layers) == 0
        and min(text_cache_calls) > 0
        and len(set(text_cache_calls)) == 1
        and min(text_cache_all_hits) == 1
        and max(text_cache_all_hits) == 1
    )
    if min(text_layers) <= 0 and not exact_text_cache_request:
        failed["text_encoder_layer_calls"] = text_layers

    packed_calls = columns["packed_attention_calls"]
    attention_tokens = columns["attention_tokens"]
    if max(packed_calls) == 0 and max(attention_tokens) == 0:
        attention_path = "non_packed"
    elif min(packed_calls) > 0 and min(attention_tokens) > 0:
        attention_path = "packed"
    else:
        attention_path = "inconsistent"
        failed["packed_attention_calls"] = packed_calls
        failed["attention_tokens"] = attention_tokens

    return attention_path, failed


def summarize_rank_timings(
    keys: tuple[str, ...], rows: list[list[float]]
) -> tuple[dict[str, float], dict[str, int]]:
    """Return the slowest value and rank for each identically ordered key."""
    if any(len(row) != len(keys) for row in rows):
        raise ValueError("rank timing rows must match the timing key schema")
    maximum_ms: dict[str, float] = {}
    maximum_rank: dict[str, int] = {}
    for index, key in enumerate(keys):
        rank, value = max(
            enumerate(float(row[index]) for row in rows),
            key=lambda item: item[1],
        )
        maximum_ms[key] = value
        maximum_rank[key] = rank
    return maximum_ms, maximum_rank


@dataclass
class RankWorkCounters:
    rank: int
    text_encoder_layer_calls: int = 0
    text_presentation_cache_calls: int = 0
    text_presentation_cache_all_hits: int = 0
    dit_block_calls: int = 0
    packed_attention_calls: int = 0
    attention_tokens: int = 0
    hccl_tx_bytes: int = 0
    hccl_rx_bytes: int = 0
    vae_tile_count: int = 0
    vae_pixels: int = 0
    stage_time_ms: dict[str, float] = field(default_factory=dict)
    timing_ms: dict[str, float] = field(default_factory=dict)
    timing_calls: dict[str, int] = field(default_factory=dict)
    host_timing_ms: dict[str, float] = field(default_factory=dict)
    host_timing_calls: dict[str, int] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    cpu_fallback_ops: list[str] = field(default_factory=list)


class RankWorkTracker:
    def __init__(self) -> None:
        self.counters = RankWorkCounters(rank=self._rank())
        self._stage_start: dict[str, float] = {}
        self._pending_device_timings: list[tuple[str, Any, Any]] = []
        self._request_active = False
        self._step_index: int | None = None

    @staticmethod
    def enabled() -> bool:
        return os.getenv(_ENABLED_ENV, "0") == "1"

    @staticmethod
    def timing_enabled() -> bool:
        return os.getenv(_TIMING_ENV, "0") == "1"

    @staticmethod
    def timing_prefixes() -> tuple[str, ...]:
        configured = os.getenv(_TIMING_PREFIXES_ENV, "")
        if not configured.strip():
            return _DEFAULT_TIMING_PREFIXES
        return tuple(item.strip() for item in configured.split(",") if item.strip())

    @staticmethod
    def timing_step_filter() -> int | None:
        configured = os.getenv(_TIMING_STEP_ENV, "").strip()
        if not configured:
            return None
        if not configured.isdecimal():
            raise RuntimeError("H3_DIT_PROFILE_STEP must be a non-negative integer")
        return int(configured)

    def _profile_step_selected(self) -> bool:
        selected = self.timing_step_filter()
        return selected is None or self._step_index == selected

    def profile_key(self, prefix: str, operation: str) -> str | None:
        """Return a key only for representative modules selected for profiling."""
        if not self.timing_enabled() or not self._profile_step_selected():
            return None
        if any(prefix == item or prefix.startswith(f"{item}.") for item in self.timing_prefixes()):
            return f"{prefix}.{operation}"
        return None

    @staticmethod
    def _rank() -> int:
        return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

    @staticmethod
    def _world_size() -> int:
        return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

    def begin_request(self, request_id: str | None = None) -> None:
        if not self.enabled():
            return
        self.counters = RankWorkCounters(rank=self._rank())
        self._stage_start.clear()
        self._pending_device_timings.clear()
        self._request_id = request_id or "unknown-request"
        self._step_index = None
        self._request_active = True

    def stage_begin(self, name: str) -> None:
        if self._request_active:
            self._stage_start[name] = time.perf_counter()

    def stage_end(self, name: str) -> None:
        if not self._request_active:
            return
        start = self._stage_start.pop(name, None)
        if start is not None:
            self.counters.stage_time_ms[name] = (
                self.counters.stage_time_ms.get(name, 0.0)
                + (time.perf_counter() - start) * 1000.0
            )
        if "Denoising" in name and (
            self.timing_enabled() or os.getenv(_AUDIO_TELEMETRY_ENV, "0") == "1"
        ):
            self._resolve_device_timings()
            self._write_local_snapshot("denoising")

    @contextmanager
    def timed(self, name: str | None) -> Iterator[None]:
        """Record one opt-in device interval without synchronizing per operation."""
        if name is None or not self._request_active or not self.timing_enabled():
            yield
            return

        try:
            device_module = torch.get_device_module()
            start_event = device_module.Event(enable_timing=True)
            end_event = device_module.Event(enable_timing=True)
            start_event.record()
        except (AttributeError, RuntimeError, TypeError):
            started = time.perf_counter()
            try:
                yield
            finally:
                self._add_timing(name, (time.perf_counter() - started) * 1000.0)
            return

        try:
            yield
        finally:
            end_event.record()
            self._pending_device_timings.append((name, start_event, end_event))

    @contextmanager
    def host_timed(self, name: str | None) -> Iterator[None]:
        """Record host wall time separately from asynchronous device Events."""
        if name is None or not self._request_active or not self.timing_enabled():
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.counters.host_timing_ms[name] = (
                self.counters.host_timing_ms.get(name, 0.0) + elapsed_ms
            )
            self.counters.host_timing_calls[name] = (
                self.counters.host_timing_calls.get(name, 0) + 1
            )

    @contextmanager
    def step_context(self, step_index: int) -> Iterator[None]:
        """Expose one denoising step to nested model timing scopes.

        This is request-scoped and completely inert unless the existing DiT
        profiler is enabled. Restoring the previous value makes the context
        safe for nested runners and exception paths.
        """
        if not self._request_active or not self.timing_enabled():
            yield
            return
        previous = self._step_index
        self._step_index = int(step_index)
        try:
            yield
        finally:
            self._step_index = previous

    def step_key(self, name: str | None) -> str | None:
        if (
            name is None
            or not self._request_active
            or not self.timing_enabled()
            or self._step_index is None
            or not self._profile_step_selected()
        ):
            return None
        return f"{name}.step{self._step_index}"

    @contextmanager
    def step_timed(self, name: str | None) -> Iterator[None]:
        """Record the current step while aggregate timing remains unchanged."""
        key = self.step_key(name)
        with self.host_timed(key), self.timed(key):
            yield

    @contextmanager
    def segment_timed(self, name: str | None) -> Iterator[None]:
        """Record one selected segment in both device and host timing maps.

        The device interval keeps asynchronous NPU work attributable while the
        host interval exposes blocking collectives and Python/materialization
        overhead. Both paths remain inert unless request profiling is enabled.
        """
        with self.host_timed(name):
            with self.timed(name):
                yield

    def _add_timing(self, name: str, elapsed_ms: float) -> None:
        self.counters.timing_ms[name] = (
            self.counters.timing_ms.get(name, 0.0) + float(elapsed_ms)
        )
        self.counters.timing_calls[name] = self.counters.timing_calls.get(name, 0) + 1

    def _resolve_device_timings(self) -> None:
        if not self._pending_device_timings:
            return
        torch.get_device_module().synchronize()
        for name, start_event, end_event in self._pending_device_timings:
            self._add_timing(name, start_event.elapsed_time(end_event))
        self._pending_device_timings.clear()

    def diagnostic(self, name: str, payload: Any) -> None:
        if self._request_active:
            self.counters.diagnostics[name] = payload

    def diagnostic_once(self, name: str, payload: Any) -> None:
        if self._request_active:
            self.counters.diagnostics.setdefault(name, payload)

    def diagnostic_once_factory(
        self, name: str, payload_factory: Callable[[], Any]
    ) -> None:
        """Build one diagnostic lazily, avoiding repeated device synchronization."""
        if self._request_active and name not in self.counters.diagnostics:
            self.counters.diagnostics[name] = payload_factory()

    def diagnostic_append(self, name: str, payload: Any) -> None:
        if not self._request_active:
            return
        values = self.counters.diagnostics.setdefault(name, [])
        if not isinstance(values, list):
            raise RuntimeError(f"diagnostic {name!r} is not appendable")
        values.append(payload)

    def _write_local_snapshot(self, label: str) -> None:
        output_dir = self._output_dir()
        target = output_dir / (
            f"{self._request_id}.rank-{self._rank()}.{label}.json"
        )
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        payload = {
            "request_id": self._request_id,
            "rank": self._rank(),
            "checkpoint": label,
            "counters": asdict(self.counters),
        }
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, target)

    def text_encoder_layer(self) -> None:
        if self._request_active:
            self.counters.text_encoder_layer_calls += 1

    def text_presentation_cache_result(self, collective_hit: bool) -> None:
        """Record one all-rank exact-cache decision for the active request."""
        if not self._request_active:
            return
        self.counters.text_presentation_cache_calls += 1
        if self.counters.text_presentation_cache_calls == 1:
            self.counters.text_presentation_cache_all_hits = int(bool(collective_hit))
        elif not collective_hit:
            self.counters.text_presentation_cache_all_hits = 0

    def keyframe_rows_cache_result(
        self,
        collective_hit: bool,
        *,
        encoder_called: bool,
    ) -> None:
        """Record cache consensus and real visual-encoder work as evidence."""
        if not self._request_active:
            return
        state = self.counters.diagnostics.setdefault(
            "h3.keyframe_rows_cache_evidence",
            {"calls": 0, "all_hits": 1, "encoder_calls": 0},
        )
        state["calls"] += 1
        if not collective_hit:
            state["all_hits"] = 0
        if encoder_called:
            state["encoder_calls"] += 1

    def dit_block(self) -> None:
        if self._request_active:
            self.counters.dit_block_calls += 1

    def packed_attention(self, tokens: int) -> None:
        if self._request_active:
            self.counters.packed_attention_calls += 1
            self.counters.attention_tokens += int(tokens)

    def collective(self, tensor: torch.Tensor, world_size: int | None = None) -> None:
        if not self._request_active:
            return
        peers = world_size if world_size is not None else self._world_size()
        payload = tensor.numel() * tensor.element_size()
        # Logical bytes: one rank contributes/receives this payload per peer.
        # This intentionally does not claim a physical HCCL algorithm's wire bytes.
        peer_payload = payload * max(peers - 1, 0)
        self.counters.hccl_tx_bytes += peer_payload
        self.counters.hccl_rx_bytes += peer_payload

    def vae_tiles(self, count: int, pixels: int) -> None:
        if self._request_active:
            self.counters.vae_tile_count += int(count)
            self.counters.vae_pixels += int(pixels)

    def cpu_fallback(self, op: str) -> None:
        if self._request_active and op not in self.counters.cpu_fallback_ops:
            self.counters.cpu_fallback_ops.append(op)

    def abort_request(self, error: BaseException) -> None:
        if not self._request_active:
            return
        self._resolve_device_timings()
        self._request_active = False
        self._step_index = None
        self.counters.cpu_fallback_ops.append(
            f"request_failed:{type(error).__name__}"
        )
        output_dir = self._output_dir()
        (output_dir / f"{self._request_id}.rank-{self._rank()}.failed.json").write_text(
            json.dumps(asdict(self.counters), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _output_dir(self) -> Path:
        path = Path(os.getenv(_OUTPUT_ENV, "/data/h3/outputs/rank-evidence"))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _local_tensor(self) -> torch.Tensor:
        values = [
            self.counters.text_encoder_layer_calls,
            self.counters.text_presentation_cache_calls,
            self.counters.text_presentation_cache_all_hits,
            self.counters.dit_block_calls,
            self.counters.packed_attention_calls,
            self.counters.attention_tokens,
            self.counters.hccl_tx_bytes,
            self.counters.hccl_rx_bytes,
            self.counters.vae_tile_count,
            self.counters.vae_pixels,
        ]
        npu = getattr(torch, "npu", None)
        device = (
            f"npu:{os.getenv('LOCAL_RANK', '0')}"
            if npu is not None and npu.is_available()
            else "cpu"
        )
        return torch.tensor(values, dtype=torch.int64, device=device)

    @staticmethod
    def _timing_key_fingerprint(keys: tuple[str, ...]) -> int:
        digest = hashlib.sha256("\0".join(keys).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="big", signed=True)

    def _gather_timing_rank_max(
        self,
        values: dict[str, float],
        *,
        world_size: int,
        label: str,
    ) -> tuple[dict[str, float], dict[str, int]]:
        keys = tuple(sorted(values))
        local_meta = self._local_tensor().new_tensor(
            [len(keys), self._timing_key_fingerprint(keys)]
        )
        gathered_meta = [torch.empty_like(local_meta) for _ in range(world_size)]
        dist.all_gather(gathered_meta, local_meta)
        meta_rows = torch.stack(gathered_meta).cpu().tolist()
        expected_meta = meta_rows[0]
        if any(row != expected_meta for row in meta_rows[1:]):
            raise RuntimeError(
                f"H3 {label} timing keys differ across ranks: {meta_rows}"
            )
        if not keys:
            return {}, {}

        local_values = torch.tensor(
            [float(values[key]) for key in keys],
            dtype=torch.float32,
            device=self._local_tensor().device,
        )
        gathered_values = [
            torch.empty_like(local_values) for _ in range(world_size)
        ]
        dist.all_gather(gathered_values, local_values)
        timing_rows = torch.stack(gathered_values).cpu().tolist()
        return summarize_rank_timings(keys, timing_rows)

    def finish_request(self, *, success: bool) -> None:
        if not self._request_active:
            return
        for name in tuple(self._stage_start):
            self.stage_end(name)
        self._resolve_device_timings()
        self._request_active = False
        self._step_index = None

        world_size = self._world_size()
        if world_size != 8:
            raise RuntimeError(f"H3 all-rank evidence requires WORLD_SIZE=8, got {world_size}")
        local = self._local_tensor()
        gathered = [torch.empty_like(local) for _ in range(world_size)]
        dist.all_gather(gathered, local)
        rows = torch.stack(gathered).cpu().tolist()
        attention_path, failed = classify_rank_evidence(rows)
        timing_max_ms: dict[str, float] = {}
        timing_max_rank: dict[str, int] = {}
        host_timing_max_ms: dict[str, float] = {}
        host_timing_max_rank: dict[str, int] = {}
        if self.timing_enabled():
            timing_max_ms, timing_max_rank = self._gather_timing_rank_max(
                self.counters.timing_ms,
                world_size=world_size,
                label="device",
            )
            host_timing_max_ms, host_timing_max_rank = (
                self._gather_timing_rank_max(
                    self.counters.host_timing_ms,
                    world_size=world_size,
                    label="host",
                )
            )

        output_dir = self._output_dir()
        (output_dir / f"rank-{self._rank()}.json").write_text(
            json.dumps(asdict(self.counters), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if self._rank() == 0:
            fields = list(_EVIDENCE_FIELDS)
            summary = {
                "request_id": self._request_id,
                "success": success,
                "world_size": world_size,
                "attention_path": attention_path,
                "rank0_stage_time_ms": dict(self.counters.stage_time_ms),
                "rank0_timing_ms": dict(self.counters.timing_ms),
                "rank0_timing_calls": dict(self.counters.timing_calls),
                "rank0_host_timing_ms": dict(self.counters.host_timing_ms),
                "rank0_host_timing_calls": dict(self.counters.host_timing_calls),
                "timing_max_ms": timing_max_ms,
                "timing_max_rank": timing_max_rank,
                "host_timing_max_ms": host_timing_max_ms,
                "host_timing_max_rank": host_timing_max_rank,
                "rank0_diagnostics": dict(self.counters.diagnostics),
                "rank0_cpu_fallback_ops": list(self.counters.cpu_fallback_ops),
                "required_fields": list(_CORE_REQUIRED_FIELDS),
                "optional_fields": list(_OPTIONAL_ATTENTION_FIELDS),
                "fields": fields,
                "per_rank": [dict(zip(fields, row, strict=True)) for row in rows],
            }
            (output_dir / f"{self._request_id}.rank-participation.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        if not success or failed:
            raise RuntimeError(f"H3 all-rank evidence rejected request: success={success}, inactive={failed}")


_TRACKER = RankWorkTracker()


def get_rank_work_tracker() -> RankWorkTracker:
    return _TRACKER
