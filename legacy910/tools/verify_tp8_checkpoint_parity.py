#!/usr/bin/env python3
"""Stream-verify a converted MiniMax-H3 TP8 checkpoint against its source.

The verifier replays the converter's exact slicing/reordering rules and
compares every selected destination element with the independently read source
element after the declared dtype conversion.  It never reconstructs a full
model tensor in memory and never initializes NPU or torch.distributed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open


REPO_ROOT = Path(__file__).resolve().parents[2]
CONVERTER_PATH = REPO_ROOT / "legacy910/tools/build_tp8_fp16_checkpoint.py"


def _load_converter():
    spec = importlib.util.spec_from_file_location("h3_tp8_converter_for_parity", CONVERTER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load converter: {CONVERTER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _plan_from_manifest(converter: Any, payload: dict[str, Any]):
    source_fields = {field.name for field in fields(converter.SourceTensor)}
    plan_fields = {field.name for field in fields(converter.TensorPlan)}
    source_payload = {key: value for key, value in payload["source"].items() if key in source_fields}
    source_payload["shape"] = tuple(source_payload["shape"])
    source = converter.SourceTensor(**source_payload)
    plan_payload = {key: value for key, value in payload.items() if key in plan_fields and key != "source"}
    plan_payload["shape"] = tuple(plan_payload["shape"])
    return converter.TensorPlan(source=source, **plan_payload)


def _write_report(path: Path | None, report: dict[str, Any]) -> None:
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_text(rendered, encoding="utf-8")
        os.replace(temporary, path)
    print(rendered, end="")


def verify(
    *,
    checkpoint_root: Path,
    source_root: Path | None = None,
    components: set[str] | None = None,
    key_pattern: str | None = None,
    ranks: set[int] | None = None,
    chunk_mib: int = 64,
    verify_hashes: bool = False,
    progress_every: int = 100,
) -> dict[str, Any]:
    converter = _load_converter()
    checkpoint_root = checkpoint_root.resolve()
    manifest_path = checkpoint_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("state") != "complete":
        raise RuntimeError(f"checkpoint is not complete: {manifest_path}")
    if manifest.get("schema_version") != converter.SCHEMA or manifest.get("tp_size") != converter.TP_SIZE:
        raise RuntimeError("manifest schema/tp_size does not match the pinned converter")
    resolved_source = (source_root or Path(manifest["source_root"])).resolve()
    matcher = re.compile(key_pattern) if key_pattern else None

    plans = []
    for payload in manifest.get("tensors", []):
        plan = _plan_from_manifest(converter, payload)
        if components is not None and plan.component not in components:
            continue
        if ranks is not None and plan.rank is not None and plan.rank not in ranks:
            continue
        if matcher is not None and matcher.search(plan.key) is None:
            continue
        plans.append(plan)
    if not plans:
        raise RuntimeError("selection matched no manifest tensors")

    grouped: dict[str, list[Any]] = {}
    for plan in plans:
        grouped.setdefault(plan.destination, []).append(plan)

    hash_failures: list[dict[str, Any]] = []
    if verify_hashes:
        for destination in sorted(grouped):
            expected = manifest["outputs"][destination]["sha256"]
            actual = _sha256(checkpoint_root / destination)
            if actual != expected:
                hash_failures.append({"destination": destination, "expected": expected, "actual": actual})

    compared_plans = 0
    compared_elements = 0
    compared_bytes = 0
    max_abs = 0.0
    failures: list[dict[str, Any]] = []
    rule_counts: dict[str, int] = {}

    for destination, destination_plans in sorted(grouped.items()):
        output_path = checkpoint_root / destination
        if not output_path.is_file():
            raise RuntimeError(f"missing destination file: {output_path}")
        with safe_open(output_path, framework="pt", device="cpu") as output:
            available = set(output.keys())
            for plan in sorted(destination_plans, key=lambda item: (item.key, -1 if item.rank is None else item.rank)):
                compared_plans += 1
                rule_counts[plan.rule] = rule_counts.get(plan.rule, 0) + 1
                if progress_every > 0 and compared_plans % progress_every == 0:
                    print(f"verified_plans={compared_plans}/{len(plans)}", file=sys.stderr, flush=True)
                if plan.key not in available:
                    failures.append({"destination": destination, "key": plan.key, "reason": "missing_key"})
                    continue
                actual_slice = output.get_slice(plan.key)
                if tuple(actual_slice.get_shape()) != plan.shape or actual_slice.get_dtype() != plan.dtype:
                    failures.append({
                        "destination": destination,
                        "key": plan.key,
                        "reason": "metadata_mismatch",
                        "expected_shape": list(plan.shape),
                        "actual_shape": list(actual_slice.get_shape()),
                        "expected_dtype": plan.dtype,
                        "actual_dtype": actual_slice.get_dtype(),
                    })
                    continue

                row_offset = 0
                scalar_actual = None
                if not plan.shape:
                    scalar_actual = actual_slice[()]
                for expected_chunk in converter.chunks_for(plan, resolved_source, chunk_mib):
                    if not plan.shape:
                        actual_chunk = scalar_actual
                    else:
                        rows = int(expected_chunk.shape[0])
                        actual_chunk = actual_slice[row_offset : row_offset + rows]
                        row_offset += rows
                    compared_elements += expected_chunk.numel()
                    compared_bytes += expected_chunk.numel() * expected_chunk.element_size()
                    if torch.equal(actual_chunk, expected_chunk):
                        continue
                    delta = (actual_chunk.float() - expected_chunk.float()).abs()
                    local_max = float(delta.max().item()) if delta.numel() else 0.0
                    max_abs = max(max_abs, local_max)
                    failures.append({
                        "destination": destination,
                        "key": plan.key,
                        "rank": plan.rank,
                        "rule": plan.rule,
                        "reason": "value_mismatch",
                        "row_offset": None if not plan.shape else row_offset - int(expected_chunk.shape[0]),
                        "max_abs": local_max,
                        "mean_abs": float(delta.mean().item()) if delta.numel() else 0.0,
                        "mismatch_elements": int(torch.count_nonzero(delta).item()),
                    })
                if plan.shape and row_offset != plan.shape[0]:
                    failures.append({
                        "destination": destination,
                        "key": plan.key,
                        "reason": "row_count_mismatch",
                        "expected_rows": plan.shape[0],
                        "actual_rows": row_offset,
                    })

    passed = not failures and not hash_failures
    return {
        "schema": "minimax-h3-tp8-checkpoint-parity/v1",
        "checkpoint_root": str(checkpoint_root),
        "source_root": str(resolved_source),
        "selection": {
            "components": sorted(components) if components else None,
            "key_pattern": key_pattern,
            "ranks": sorted(ranks) if ranks else None,
        },
        "selected_plans": len(plans),
        "compared_plans": compared_plans,
        "compared_elements": compared_elements,
        "compared_bytes": compared_bytes,
        "rule_counts": dict(sorted(rule_counts.items())),
        "max_abs": max_abs,
        "hashes_verified": verify_hashes,
        "hash_failures": hash_failures,
        "failures": failures,
        "passed": passed,
    }


def _parse_int_set(value: str | None) -> set[int] | None:
    if value is None:
        return None
    result = {int(item) for item in value.split(",") if item.strip()}
    if not result or any(item < 0 or item >= 8 for item in result):
        raise argparse.ArgumentTypeError("ranks must be a comma-separated subset of 0..7")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--components", nargs="+", choices=("text_encoder", "transformer"))
    parser.add_argument("--key-pattern", help="Regular expression matched against manifest tensor keys")
    parser.add_argument("--ranks", help="Comma-separated rank subset; common tensors are always included")
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.chunk_mib <= 128:
        parser.error("--chunk-mib must be in [1,128]")
    try:
        ranks = _parse_int_set(args.ranks)
        report = verify(
            checkpoint_root=args.checkpoint_root,
            source_root=args.source_root,
            components=set(args.components) if args.components else None,
            key_pattern=args.key_pattern,
            ranks=ranks,
            chunk_mib=args.chunk_mib,
            verify_hashes=args.verify_hashes,
            progress_every=args.progress_every,
        )
    except (RuntimeError, OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.exit(2, f"checkpoint parity failed to run: {error}\n")
    _write_report(args.output, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
