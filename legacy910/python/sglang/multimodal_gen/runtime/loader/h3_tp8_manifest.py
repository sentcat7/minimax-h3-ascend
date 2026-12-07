"""Strict manifest loader for pre-sharded legacy d801 H3 checkpoints.

This deliberately bypasses ordinary SGLang weight loaders: those loaders expect
full checkpoint tensors and would shard or reorder a converted TP-local tensor a
second time.  It is inert unless ``H3_TP8_CHECKPOINT_ROOT`` is set.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.distributed as dist
from safetensors import safe_open

from sglang.multimodal_gen.runtime.platforms.ascend_profile import legacy_910_enabled

_SCHEMA = "h3-legacy910-tp8-fp16-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise RuntimeError(f"invalid legacy H3 TP8 manifest: {path}") from error


def _read_process_memory() -> dict[str, int]:
    values: dict[str, int] = {}
    status = Path("/proc/self/status")
    if not status.is_file():
        return values
    for line in status.read_text(encoding="utf-8").splitlines():
        name, _, raw = line.partition(":")
        if name in {"VmRSS", "VmHWM"}:
            values[name] = int(raw.strip().split()[0]) * 1024
    return values


def _manifest_root() -> Path | None:
    configured = os.getenv("H3_TP8_CHECKPOINT_ROOT")
    return Path(configured).resolve() if configured else None


def _validate_manifest(root: Path) -> tuple[dict[str, Any], int]:
    if not legacy_910_enabled():
        raise RuntimeError("H3 TP8 manifest loader requires legacy_910_d801 profile")
    if not dist.is_initialized() or dist.get_world_size() != 8:
        raise RuntimeError("H3 TP8 manifest loader requires initialized WORLD_SIZE=8")
    rank = dist.get_rank()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"H3 TP8 manifest completion marker missing: {manifest_path}")
    manifest = _load_json(manifest_path)
    if manifest.get("schema_version") != _SCHEMA or manifest.get("state") != "complete":
        raise RuntimeError("H3 TP8 manifest has incompatible schema or incomplete state")
    if manifest.get("tp_size") != 8:
        raise RuntimeError("H3 TP8 manifest does not describe TP8 tensors")
    return manifest, rank


def _planned_files(manifest: dict[str, Any], component: str, rank: int) -> list[str]:
    common = f"common/{component}-common.safetensors"
    local = f"rank{rank:02d}/{component}.safetensors"
    outputs = manifest.get("outputs", {})
    for relative in (common, local):
        metadata = outputs.get(relative)
        if not isinstance(metadata, dict):
            raise RuntimeError(f"missing manifest output entry: {relative}")
    return [common, local]


def _target_name(component: str, checkpoint_name: str) -> str:
    if component == "text_encoder":
        # The native Qwen3-VL visual tower calls its fused projection
        # ``qkv_proj`` while the upstream checkpoint calls it ``qkv``.
        return checkpoint_name.replace(".attn.qkv.", ".attn.qkv_proj.")
    return checkpoint_name


def _iter_component_tensors(
    root: Path,
    manifest: dict[str, Any],
    component: str,
    rank: int,
    checkpoint_key_filter: Callable[[str], bool] | None = None,
) -> Iterator[tuple[str, str, torch.Tensor]]:
    """Yield one verified CPU tensor at a time.

    The previous draft accumulated the complete common and rank-local files in
    a Python dictionary.  A DiT rank file is about 11.5 GiB, so doing that
    defeated the purpose of a rank-local checkpoint.  Keeping the safetensors
    handle scoped to one file and yielding one tensor bounds anonymous RSS to
    the largest individual tensor plus the model itself.
    """
    seen_targets: set[str] = set()
    for relative in _planned_files(manifest, component, rank):
        path = root / relative
        with safe_open(path, framework="pt", device="cpu") as handle:
            for checkpoint_name in handle.keys():
                if (
                    checkpoint_key_filter is not None
                    and not checkpoint_key_filter(checkpoint_name)
                ):
                    continue
                target_name = _target_name(component, checkpoint_name)
                if target_name in seen_targets:
                    raise RuntimeError(
                        "duplicate common/rank tensor key in manifest after mapping: "
                        f"{checkpoint_name} -> {target_name}"
                    )
                seen_targets.add(target_name)
                yield checkpoint_name, target_name, handle.get_tensor(checkpoint_name)


def _inspect_component(
    root: Path,
    manifest: dict[str, Any],
    component: str,
    rank: int,
    checkpoint_key_filter: Callable[[str], bool] | None = None,
) -> tuple[dict[str, tuple[tuple[int, ...], str]], dict[str, int]]:
    metadata: dict[str, tuple[tuple[int, ...], str]] = {}
    metrics = {"local_read_bytes": 0, "common_read_bytes": 0}
    for relative in _planned_files(manifest, component, rank):
        path = root / relative
        expected = manifest["outputs"][relative]
        if not path.is_file() or _sha256_file(path) != expected.get("sha256"):
            raise RuntimeError(f"manifest output hash mismatch: {path}")
        if expected.get("bytes") != path.stat().st_size:
            raise RuntimeError(f"manifest output byte count mismatch: {path}")
        destination_metric = (
            "common_read_bytes" if relative.startswith("common/") else "local_read_bytes"
        )
        metrics[destination_metric] += path.stat().st_size
        with safe_open(path, framework="pt", device="cpu") as handle:
            for checkpoint_name in handle.keys():
                if (
                    checkpoint_key_filter is not None
                    and not checkpoint_key_filter(checkpoint_name)
                ):
                    continue
                target_name = _target_name(component, checkpoint_name)
                if target_name in metadata:
                    raise RuntimeError(
                        "duplicate common/rank tensor key in manifest after mapping: "
                        f"{checkpoint_name} -> {target_name}"
                    )
                view = handle.get_slice(checkpoint_name)
                metadata[target_name] = (tuple(view.get_shape()), view.get_dtype())
    return metadata, metrics


def maybe_load_h3_tp8_manifest_component(
    model: torch.nn.Module,
    *,
    component: str,
    checkpoint_key_filter: Callable[[str], bool] | None = None,
) -> set[str] | None:
    """Load one H3 component directly from its TP8 FP16 manifest or return None.

    There is intentionally no fallback once the environment asks for manifest
    loading: a missing key, hash mismatch, BF16 entry, or shape mismatch aborts
    instead of reading the original full safetensors checkpoint.
    """
    root = _manifest_root()
    if root is None:
        return None
    manifest, rank = _validate_manifest(root)
    started = time.monotonic()
    metadata, metrics = _inspect_component(
        root,
        manifest,
        component,
        rank,
        checkpoint_key_filter,
    )
    max_host_tensor_bytes = 0
    for shape, dtype_name in metadata.values():
        elements = 1
        for dimension in shape:
            elements *= dimension
        item_size = {"F16": 2, "BF16": 2, "F32": 4, "I32": 4, "I64": 8}.get(
            dtype_name, 0
        )
        max_host_tensor_bytes = max(max_host_tensor_bytes, elements * item_size)
    # ``state_dict(keep_vars=True)`` includes persistent buffers such as
    # MiniMax-H3 ``rope.inv_freq``.  The old draft checked parameters only and
    # therefore rejected every real DiT manifest as having an unexpected key.
    targets = model.state_dict(keep_vars=True)
    expected = set(targets)
    actual = set(metadata)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    validation_errors: list[dict[str, Any]] = []
    if missing or unexpected:
        validation_errors.append(
            {
                "kind": "coverage",
                "missing": missing,
                "unexpected": unexpected,
            }
        )
    for name in sorted(expected):
        if name not in metadata:
            continue
        shape, dtype_name = metadata[name]
        target = targets[name]
        if dtype_name == "BF16":
            validation_errors.append(
                {"kind": "bf16", "name": name, "source_dtype": dtype_name}
            )
        if shape != tuple(target.shape):
            validation_errors.append(
                {
                    "kind": "shape",
                    "name": name,
                    "source_shape": list(shape),
                    "target_shape": list(target.shape),
                }
            )
        expected_dtype_name = {
            torch.float16: "F16",
            torch.float32: "F32",
            torch.int32: "I32",
            torch.int64: "I64",
        }.get(target.dtype)
        if dtype_name != expected_dtype_name:
            validation_errors.append(
                {
                    "kind": "dtype",
                    "name": name,
                    "source_dtype": dtype_name,
                    "target_dtype": str(target.dtype),
                }
            )
        if target.is_meta:
            validation_errors.append(
                {"kind": "meta_target", "name": name}
            )

    log_dir = Path(os.getenv("H3_TP8_LOAD_EVIDENCE_DIR", "/data/h3/outputs/tp8-load"))
    if validation_errors:
        log_dir.mkdir(parents=True, exist_ok=True)
        failure = {
            "rank": rank,
            "component": component,
            "validation_error_count": len(validation_errors),
            "errors": validation_errors,
            "fallback_full_tensor_keys": [],
            **metrics,
        }
        (log_dir / f"rank{rank}.{component}.validation-failure.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        first = validation_errors[0]
        if any(item["kind"] == "bf16" for item in validation_errors):
            prefix = "BF16 entry is forbidden in legacy H3 manifest"
        else:
            prefix = "H3 TP8 manifest metadata validation failed"
        raise RuntimeError(
            f"{prefix}: component={component}, "
            f"error_count={len(validation_errors)}, first={first}"
        )

    loaded: set[str] = set()
    peak_memory = _read_process_memory()
    with torch.no_grad():
        for checkpoint_name, name, weight in _iter_component_tensors(
            root,
            manifest,
            component,
            rank,
            checkpoint_key_filter,
        ):
            target = targets[name]
            if weight.dtype == torch.bfloat16:
                raise RuntimeError(
                    f"BF16 entry is forbidden in legacy H3 manifest: {checkpoint_name}"
                )
            if not weight.is_contiguous() or weight.storage_offset() != 0:
                raise RuntimeError(
                    "H3 TP8 manifest tensor must be contiguous and zero-offset: "
                    f"{name}"
                )
            target.copy_(weight.to(device=target.device, non_blocking=False))
            loaded.add(name)
            current_memory = _read_process_memory()
            for metric_name, value in current_memory.items():
                peak_memory[metric_name] = max(peak_memory.get(metric_name, 0), value)
            del weight
    metrics.update(
        {
            "rank": rank,
            "component": component,
            "loaded_key_count": len(loaded),
            "bf16_entries": 0,
            "max_host_tensor_bytes": max_host_tensor_bytes,
            "fallback_full_tensor_keys": [],
            "load_duration_ms": (time.monotonic() - started) * 1000.0,
            **peak_memory,
            "manifest_sha256": _sha256_file(root / "manifest.json"),
        }
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"rank{rank}.{component}.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return loaded


def h3_tp8_adaln_weight_files(*, tp_size: int, tp_rank: int) -> list[str] | None:
    """Resolve verified, already-sharded AdaLN weights for online rebuilding.

    The ordinary model directory may contain metadata-only placeholders. Never
    use those, or slice the converted rank-local tensors a second time.
    """
    root = _manifest_root()
    if root is None:
        return None
    manifest, rank = _validate_manifest(root)
    if tp_size != 8 or tp_rank != rank:
        raise RuntimeError("AdaLN TP group must match the TP8 checkpoint rank")
    metadata, _ = _inspect_component(
        root, manifest, "transformer", rank,
        lambda name: ".adaln_proj.linear." in name,
    )
    if not metadata:
        raise RuntimeError("TP8 manifest contains no AdaLN projection weights")
    if any(dtype != "F16" for _, dtype in metadata.values()):
        raise RuntimeError("TP8 AdaLN projection weights must be FP16")
    return [str(root / relative) for relative in _planned_files(manifest, "transformer", rank)]
