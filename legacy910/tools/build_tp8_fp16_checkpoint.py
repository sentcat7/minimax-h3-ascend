#!/usr/bin/env python3
"""Build an auditable FP16 TP8 checkpoint for legacy d801 MiniMax-H3.

This is intentionally an offline CPU-only tool.  It never initializes NPU,
HCCL, or torch.distributed.  It reads safetensors with ``get_slice`` only;
large TP tensors are sliced before BF16-to-FP16 conversion.  ``manifest.json``
is written last and is the only completion marker.

The initial rule set targets the fixed FL2VA H3 layout: 56-head DiT MHA and
Qwen3-VL 64Q/8KV GQA.  Unknown tensors are retained as explicit common
(replica) entries rather than silently falling back to full checkpoint loading.
The runtime loader must still reject any tensor absent from this manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Literal

import torch
from safetensors import safe_open

TP_SIZE = 8
SCHEMA = "h3-legacy910-tp8-fp16-v1"
DTYPE_NAMES = {torch.float16: "F16", torch.float32: "F32"}


@dataclass(frozen=True)
class SourceTensor:
    component: str
    key: str
    file: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class TensorPlan:
    component: str
    key: str
    destination: str
    rank: int | None
    rule: str
    shape: tuple[int, ...]
    dtype: str
    source: SourceTensor


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_index(component_root: Path, component: str) -> dict[str, SourceTensor]:
    indexes = sorted(component_root.glob("*.safetensors.index.json"))
    if len(indexes) != 1:
        raise RuntimeError(f"expected exactly one safetensors index in {component_root}")
    mapping = json.loads(indexes[0].read_text(encoding="utf-8"))["weight_map"]
    result: dict[str, SourceTensor] = {}
    handles: dict[Path, object] = {}
    try:
        for key, file_name in sorted(mapping.items()):
            file_path = component_root / file_name
            if not file_path.is_file():
                raise RuntimeError(f"missing indexed checkpoint file: {file_path}")
            handle = handles.setdefault(file_path, safe_open(file_path, framework="pt", device="cpu"))
            tensor_slice = handle.get_slice(key)
            result[key] = SourceTensor(
                component=component,
                key=key,
                file=file_name,
                shape=tuple(tensor_slice.get_shape()),
                dtype=tensor_slice.get_dtype(),
            )
    finally:
        for handle in handles.values():
            handle.__exit__(None, None, None)
    return result


def local_shape(shape: tuple[int, ...], dim: int) -> tuple[int, ...]:
    if not shape or shape[dim] % TP_SIZE:
        raise RuntimeError(f"cannot TP{TP_SIZE} shard shape {shape} at dimension {dim}")
    values = list(shape)
    values[dim] //= TP_SIZE
    return tuple(values)


def dit_rule(key: str, source: SourceTensor) -> tuple[Literal["common", "rank"], str, int | None, str]:
    # QKV source is grouped [Q(head),K(head),V(head)] but runtime expects
    # rank-local [Q_all,K_all,V_all].
    if key.endswith(".attn.qkv_proj.weight"):
        if source.shape[0] != 56 * 3 * 128:
            raise RuntimeError(f"unexpected DiT grouped QKV shape: {key} {source.shape}")
        return "rank", "dit_grouped_qkv_local_reorder", 0, "F16"
    # Checkpoint stores [gate_all, up_all], whereas MergedColumnParallelLinear
    # needs [gate_local, up_local].
    if key.endswith(".mlp.fc1.weight"):
        if source.shape[0] != 2 * 14336:
            raise RuntimeError(f"unexpected DiT fused gate/up shape: {key} {source.shape}")
        return "rank", "dit_fused_gate_up_local", 0, "F16"
    if key.endswith(".attn.out_proj.weight") or key.endswith(".mlp.fc2.weight"):
        return "rank", "row_parallel_dim1", 1, "F16"
    if ".adaln_proj.linear." in key:
        # The no-curve H3 path constructs AdaLN with the model parameter dtype.
        # Only the curve-table configuration promotes these weights to FP32.
        return "rank", "column_parallel_dim0", 0, "F16"
    if key in ("time_embedder.proj_in.weight", "time_embedder.proj_in.bias"):
        return "rank", "column_parallel_dim0_fp32", 0, "F32"
    if key == "time_embedder.proj_out.weight":
        return "rank", "row_parallel_dim1", 1, "F32"
    if key.startswith(("video_patch_proj.", "audio_patch_proj.", "condition_proj.")):
        return "rank", "column_parallel_dim0", 0, "F32" if source.dtype == "F32" else "F16"
    if key.startswith("final_layer.") and key.endswith((".weight", ".bias")):
        # H3 final video/audio heads are column parallel. Norm/adaln special
        # cases above remain explicit and all other final tensors are common.
        if any(token in key for token in ("video_out", "audio_out")):
            return "rank", "column_parallel_dim0", 0, "F32" if source.dtype == "F32" else "F16"
    return "common", "replicate", None, "F32" if source.dtype == "F32" else "F16"


def qwen_layer_number(key: str) -> int | None:
    marker = "model.language_model.layers."
    if not key.startswith(marker):
        return None
    tail = key[len(marker):]
    number, _, _ = tail.partition(".")
    return int(number) if number.isdigit() else None


def qwen_rule(key: str, source: SourceTensor) -> tuple[Literal["common", "rank"], str, int | None, str]:
    layer = qwen_layer_number(key)
    if layer is not None and layer >= 50:
        return "common", "omit_unconsumed_qwen_layer", None, "F16"
    if key == "lm_head.weight" or key.endswith("language_model.norm.weight"):
        return "common", "omit_unused_qwen_output", None, "F16"
    if key.startswith("model.visual."):
        # Qwen3-VL stores fused visual Q/K/V as [Q_all,K_all,V_all].  The
        # runtime QKVParallelLinear parameter is rank-local but keeps the same
        # three-way ordering, so a plain contiguous dim-0 slice is incorrect.
        if ".attn.qkv." in key and key.endswith((".weight", ".bias")):
            return "rank", "qwen_vision_qkv_local_reorder", 0, "F16"
        if key.endswith(".attn.proj.weight"):
            return "rank", "row_parallel_dim1", 1, "F16"
        if key.endswith((".linear_fc1.weight", ".linear_fc1.bias")):
            return "rank", "column_parallel_dim0", 0, "F16"
        if key.endswith(".linear_fc2.weight"):
            return "rank", "row_parallel_dim1", 1, "F16"
    if layer is not None:
        if key.endswith(("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")):
            return "rank", "qwen_gqa_column_dim0", 0, "F16"
        if key.endswith(("self_attn.o_proj.weight", "mlp.down_proj.weight")):
            return "rank", "row_parallel_dim1", 1, "F16"
        if key.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight")):
            return "rank", "column_parallel_dim0", 0, "F16"
    # Embeddings, norms, visual patch/position embeddings and metadata are
    # intentional shared files.  Every TP-linear visual parameter is handled
    # explicitly above so an unknown visual tensor cannot be silently sliced.
    return "common", "replicate", None, "F16" if source.dtype != "F32" else "F32"


def output_shape(source: SourceTensor, rule: str, dim: int | None) -> tuple[int, ...]:
    if rule == "dit_grouped_qkv_local_reorder":
        return (3 * 7 * 128, *source.shape[1:])
    if rule == "dit_fused_gate_up_local":
        return (2 * (14336 // TP_SIZE), *source.shape[1:])
    if rule == "qwen_vision_qkv_local_reorder":
        if not source.shape or source.shape[0] % (3 * TP_SIZE):
            raise RuntimeError(
                f"cannot TP{TP_SIZE} shard visual QKV shape {source.shape} as Q/K/V"
            )
        return (source.shape[0] // TP_SIZE, *source.shape[1:])
    return source.shape if dim is None else local_shape(source.shape, dim)


def build_plans(source_root: Path, components: list[str]) -> tuple[list[TensorPlan], list[dict]]:
    plans: list[TensorPlan] = []
    skipped: list[dict] = []
    for component in components:
        tensors = source_index(source_root / component, component)
        resolver = dit_rule if component == "transformer" else qwen_rule
        for key, source in tensors.items():
            destination, rule, dim, dtype = resolver(key, source)
            if rule.startswith("omit_"):
                skipped.append({"component": component, "key": key, "reason": rule})
                continue
            if destination == "common":
                plans.append(TensorPlan(component, key, f"common/{component}-common.safetensors", None, rule, source.shape, dtype, source))
                continue
            assert dim is not None
            shape = output_shape(source, rule, dim)
            for rank in range(TP_SIZE):
                plans.append(TensorPlan(component, key, f"rank{rank:02d}/{component}.safetensors", rank, rule, shape, dtype, source))
    return plans, skipped


def tensor_dtype(name: str) -> torch.dtype:
    return torch.float16 if name == "F16" else torch.float32


def chunks_for(plan: TensorPlan, source_root: Path, chunk_mib: int) -> Iterator[torch.Tensor]:
    """Yield CPU output chunks with only local source data materialized."""
    source_path = source_root / plan.component / plan.source.file
    bytes_per_row = max(1, int(torch.tensor(plan.source.shape[1:]).prod()) if len(plan.source.shape) > 1 else 1) * 2
    rows_per_chunk = max(1, (chunk_mib * 1024 * 1024) // max(bytes_per_row * 2, 1))
    target_dtype = tensor_dtype(plan.dtype)
    with safe_open(source_path, framework="pt", device="cpu") as handle:
        source = handle.get_slice(plan.source.key)
        def convert(value: torch.Tensor) -> torch.Tensor:
            return value.to(target_dtype).contiguous()
        if plan.rule == "replicate":
            rows = plan.source.shape[0] if plan.source.shape else 1
            for start in range(0, rows, rows_per_chunk):
                slices = [slice(start, min(rows, start + rows_per_chunk))] + [slice(None)] * (len(plan.source.shape) - 1)
                yield convert(source[tuple(slices)])
            return
        if plan.rule in {"column_parallel_dim0", "column_parallel_dim0_fp32", "qwen_gqa_column_dim0", "row_parallel_dim1"}:
            assert plan.rank is not None
            dim = 1 if plan.rule == "row_parallel_dim1" else 0
            local_shape(plan.source.shape, dim)
            full = plan.source.shape[dim]
            part = full // TP_SIZE
            for start in range(0, plan.source.shape[0], rows_per_chunk):
                slices = [slice(start, min(plan.source.shape[0], start + rows_per_chunk))] + [slice(None)] * (len(plan.source.shape) - 1)
                if dim == 0:
                    rank_start, rank_end = plan.rank * part, (plan.rank + 1) * part
                    begin, end = max(start, rank_start), min(start + rows_per_chunk, rank_end)
                    if begin >= end:
                        continue
                    slices[0] = slice(begin, end)
                else:
                    slices[1] = slice(plan.rank * part, (plan.rank + 1) * part)
                yield convert(source[tuple(slices)])
            return
        if plan.rule == "qwen_vision_qkv_local_reorder":
            assert plan.rank is not None
            if not plan.source.shape or plan.source.shape[0] % (3 * TP_SIZE):
                raise RuntimeError(
                    f"cannot TP{TP_SIZE} shard visual QKV shape "
                    f"{plan.source.shape} as Q/K/V"
                )
            projection = plan.source.shape[0] // 3
            local = projection // TP_SIZE
            for offset in (0, projection, 2 * projection):
                yield convert(
                    source[
                        offset + plan.rank * local : offset + (plan.rank + 1) * local
                    ]
                )
            return
        if plan.rule == "dit_grouped_qkv_local_reorder":
            assert plan.rank is not None
            grouped = source[plan.rank * 7 * 3 * 128:(plan.rank + 1) * 7 * 3 * 128]
            local = convert(grouped).reshape(7, 3, 128, *plan.source.shape[1:])
            for part in (local[:, 0], local[:, 1], local[:, 2]):
                yield part.reshape(-1, *plan.source.shape[1:]).contiguous()
            return
        if plan.rule == "dit_fused_gate_up_local":
            assert plan.rank is not None
            local = 14336 // TP_SIZE
            for offset in (0, 14336):
                yield convert(source[offset + plan.rank * local:offset + (plan.rank + 1) * local])
            return
    raise RuntimeError(f"unimplemented conversion rule: {plan.rule}")


def tensor_nbytes(shape: tuple[int, ...], dtype: str) -> int:
    values = 1
    for value in shape:
        values *= value
    return values * (2 if dtype == "F16" else 4)


def write_safetensors_file(path: Path, plans: list[TensorPlan], source_root: Path, chunk_mib: int) -> dict:
    """Stream one deterministic safetensors file without retaining its tensors."""
    offset = 0
    header: dict[str, dict] = {}
    for plan in sorted(plans, key=lambda item: item.key):
        size = tensor_nbytes(plan.shape, plan.dtype)
        header[plan.key] = {"dtype": plan.dtype, "shape": list(plan.shape), "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    temporary = path.with_suffix(path.suffix + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with temporary.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for plan in sorted(plans, key=lambda item: item.key):
            written = 0
            for tensor in chunks_for(plan, source_root, chunk_mib):
                if tensor.dtype != tensor_dtype(plan.dtype):
                    raise RuntimeError(f"incorrect conversion dtype for {plan.key}")
                raw = tensor.view(torch.uint8).numpy().tobytes()
                handle.write(raw)
                digest.update(raw)
                written += len(raw)
            expected = tensor_nbytes(plan.shape, plan.dtype)
            if written != expected:
                raise RuntimeError(f"incorrect output bytes for {plan.key}: {written} != {expected}")
        handle.flush()
        os.fsync(handle.fileno())
    with safe_open(temporary, framework="pt", device="cpu") as check:
        if sorted(check.keys()) != sorted(header):
            raise RuntimeError(f"safetensors verification failed for {temporary}")
        for plan in plans:
            view = check.get_slice(plan.key)
            if tuple(view.get_shape()) != plan.shape or view.get_dtype() != plan.dtype:
                raise RuntimeError(f"metadata verification failed for {plan.key}")
    os.replace(temporary, path)
    return {"bytes": path.stat().st_size, "payload_sha256": digest.hexdigest(), "sha256": sha256_file(path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--staging-parent",
        type=Path,
        default=None,
        help="Writable same-filesystem staging parent (for read-only source mounts).",
    )
    parser.add_argument("--components", nargs="+", choices=("text_encoder", "transformer"), default=["text_encoder", "transformer"])
    parser.add_argument("--tp-size", type=int, default=TP_SIZE)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", choices=("metadata", "full"), default="metadata")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.tp_size != TP_SIZE or not 1 <= args.chunk_mib <= 128:
        raise SystemExit("this converter requires --tp-size 8 and --chunk-mib in [1,128]")
    source_root = args.source_root.resolve()
    if not (source_root / "transformer").is_dir() or not (source_root / "text_encoder").is_dir():
        raise SystemExit(f"not an FL2VA source root: {source_root}")
    output = args.output.resolve()
    if output.exists():
        if (output / "manifest.json").is_file():
            raise SystemExit(f"completed output already exists and is immutable: {output}")
        raise SystemExit(f"refusing to overwrite incomplete output: {output}")
    plans, skipped = build_plans(source_root, args.components)
    grouped: dict[str, list[TensorPlan]] = {}
    for plan in plans:
        grouped.setdefault(plan.destination, []).append(plan)
    payload_bytes = sum(tensor_nbytes(plan.shape, plan.dtype) for plan in plans)
    report = {
        "schema_version": SCHEMA,
        "source_root": str(source_root),
        "tp_size": TP_SIZE,
        "components": args.components,
        "tensor_count": len(plans),
        "skipped_source_keys": skipped,
        "payload_bytes": payload_bytes,
        "outputs": {name: {"tensor_count": len(items), "payload_bytes": sum(tensor_nbytes(item.shape, item.dtype) for item in items)} for name, items in sorted(grouped.items())},
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    staging_parent = (
        args.staging_parent.resolve()
        if args.staging_parent is not None
        else output.parent
    )
    if not staging_parent.is_dir():
        raise SystemExit(f"staging parent does not exist: {staging_parent}")
    try:
        if os.stat(staging_parent).st_dev != os.stat(output.parent).st_dev:
            raise SystemExit(
                "--staging-parent must use the same filesystem as --output for atomic publish"
            )
    except FileNotFoundError:
        raise SystemExit(f"output parent does not exist: {output.parent}") from None
    staging = staging_parent / f".{output.name}.build-{os.getpid()}"
    if staging.exists():
        raise SystemExit(f"staging path exists: {staging}")
    staging.mkdir(mode=0o750)
    try:
        outputs = {}
        for relative, file_plans in sorted(grouped.items()):
            print(f"writing {relative}: {len(file_plans)} tensors", flush=True)
            outputs[relative] = write_safetensors_file(staging / relative, file_plans, source_root, args.chunk_mib)
        source_files = sorted({(plan.component, plan.source.file) for plan in plans})
        source_hashes = {f"{component}/{file}": sha256_file(source_root / component / file) for component, file in source_files}
        (staging / "source-hashes.json").write_text(json.dumps(source_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest = {**report, "state": "complete", "created_unix": time.time(), "outputs": outputs, "tensors": [asdict(plan) for plan in plans]}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, output)
    except BaseException:
        # Preserve incomplete output for forensic inspection; it is never
        # loadable because manifest.json is written only after verification.
        print(f"CONVERSION_FAILED_STAGING_RETAINED {staging}", file=sys.stderr)
        raise
    print(f"CONVERSION_COMPLETE {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
