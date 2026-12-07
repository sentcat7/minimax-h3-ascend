#!/usr/bin/env python3
"""Validate and submit one official-quality first/last-frame FL2VA job.

The quality IR is deliberately stricter than the public API. It prevents an
expensive 50-forward run when anchor order, state timing, camera timing, or
official MiniMax-H3 quality parameters have drifted. Submission is single-shot
and uses the durable reservation record from ``replay_fl2va_once``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import unquote, urlsplit

import replay_fl2va_once as replay


SCHEMA = "minimax_h3.fl2va_quality_ir/v1"
EXPECTED_WIDTH = 768
EXPECTED_HEIGHT = 1344
EXPECTED_DURATION_SECONDS = 10.125
EXPECTED_FPS = 24
EXPECTED_STEPS = 50
EXPECTED_SIGMA_COUNT = 51
EXPECTED_TRANSFORMER_FORWARDS = 50
EXPECTED_FLOW_SHIFT = 12.0
EXPECTED_AUDIO_FLOW_SHIFT = 3.0
EXPECTED_SEED = 2101
MIN_STATE_HOLD_FRAMES = 10
EXPECTED_OUTPUT = {
    "width": EXPECTED_WIDTH,
    "height": EXPECTED_HEIGHT,
    "fps": EXPECTED_FPS,
    "frame_count": 243,
    "duration_seconds": EXPECTED_DURATION_SECONDS,
    "container": "mp4",
}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _as_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise replay.PayloadError(f"{field} must be a number")
    return float(value)


def validate_quality_ir(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise replay.PayloadError("quality IR must be a JSON object")
    ir = dict(value)
    expected_keys = {
        "schema",
        "duration_seconds",
        "fps",
        "conditions",
        "stages",
        "camera",
        "final_subject_frame_height_ratio",
        "num_inference_steps",
        "sigma_count",
        "transformer_forward_count",
        "flow_shift",
        "audio_flow_shift",
        "seed",
        "short_edge",
        "aspect_ratio",
    }
    if set(ir) != expected_keys:
        raise replay.PayloadError(
            f"quality IR fields must be exactly {sorted(expected_keys)}"
        )
    exact = {
        "schema": SCHEMA,
        "duration_seconds": EXPECTED_DURATION_SECONDS,
        "fps": EXPECTED_FPS,
        "conditions": [0, -1],
        "num_inference_steps": EXPECTED_STEPS,
        "sigma_count": EXPECTED_SIGMA_COUNT,
        "transformer_forward_count": EXPECTED_TRANSFORMER_FORWARDS,
        "flow_shift": EXPECTED_FLOW_SHIFT,
        "audio_flow_shift": EXPECTED_AUDIO_FLOW_SHIFT,
        "seed": EXPECTED_SEED,
        "short_edge": 768,
        "aspect_ratio": "9:16",
    }
    for field, expected in exact.items():
        if ir[field] != expected:
            raise replay.PayloadError(
                f"quality IR {field} must be {expected!r}, got {ir[field]!r}"
            )

    camera = ir["camera"]
    if not isinstance(camera, Mapping) or set(camera) != {
        "pullback_not_before_seconds"
    }:
        raise replay.PayloadError(
            "camera must contain only pullback_not_before_seconds"
        )
    if _as_number(
        camera["pullback_not_before_seconds"],
        "camera.pullback_not_before_seconds",
    ) < 8.9:
        raise replay.PayloadError("camera pull-back must not begin before 8.9s")

    final_ratio = _as_number(
        ir["final_subject_frame_height_ratio"],
        "final_subject_frame_height_ratio",
    )
    if not 0.25 <= final_ratio <= 0.35:
        raise replay.PayloadError(
            "final subject frame-height ratio must be within [0.25, 0.35]"
        )

    stages = ir["stages"]
    if not isinstance(stages, list) or len(stages) < 3:
        raise replay.PayloadError("stages must contain at least three states")
    normalized: list[dict[str, Any]] = []
    previous_transition = -1.0
    previous_segment = 0
    min_hold_seconds = MIN_STATE_HOLD_FRAMES / EXPECTED_FPS
    for index, raw in enumerate(stages):
        if not isinstance(raw, Mapping):
            raise replay.PayloadError(f"stages[{index}] must be an object")
        state = dict(raw)
        if set(state) != {
            "segment",
            "name",
            "transition_at",
            "locked_at",
            "hold_until",
        }:
            raise replay.PayloadError(
                f"stages[{index}] has unsupported or missing fields"
            )
        if not isinstance(state["name"], str) or not state["name"].strip():
            raise replay.PayloadError(f"stages[{index}].name must be non-empty")
        segment = state["segment"]
        if isinstance(segment, bool) or not isinstance(segment, int):
            raise replay.PayloadError(f"stages[{index}].segment must be an integer")
        if segment not in {1, 2, 3} or segment < previous_segment:
            raise replay.PayloadError("stage segments must progress monotonically 1->2->3")
        transition = _as_number(state["transition_at"], f"stages[{index}].transition_at")
        locked = _as_number(state["locked_at"], f"stages[{index}].locked_at")
        hold_until = _as_number(state["hold_until"], f"stages[{index}].hold_until")
        if transition <= previous_transition:
            raise replay.PayloadError("stage transition times must be strictly increasing")
        if not transition <= locked <= hold_until <= EXPECTED_DURATION_SECONDS:
            raise replay.PayloadError(f"stages[{index}] timing order is invalid")
        if hold_until - locked + 1e-9 < min_hold_seconds:
            raise replay.PayloadError(
                f"stages[{index}] must hold for at least {MIN_STATE_HOLD_FRAMES} frames"
            )
        normalized.append(state)
        previous_transition = transition
        previous_segment = segment

    if {state["segment"] for state in normalized} != {1, 2, 3}:
        raise replay.PayloadError("quality IR must use all three segments")
    for index, state in enumerate(normalized[:-1]):
        next_transition = float(normalized[index + 1]["transition_at"])
        if float(state["hold_until"]) > next_transition + 1e-9:
            raise replay.PayloadError(
                f"stages[{index}] hold overlaps the next transition"
            )
    return ir


def _png_dimensions(path: Path) -> tuple[int, int]:
    try:
        with path.open("rb") as stream:
            header = stream.read(24)
    except OSError as exc:
        raise replay.PayloadError(f"cannot read keyframe PNG {path}: {exc}") from exc
    if (
        len(header) != 24
        or header[:8] != _PNG_SIGNATURE
        or header[12:16] != b"IHDR"
    ):
        raise replay.PayloadError(f"keyframe is not a valid PNG: {path}")
    return tuple(int(item) for item in struct.unpack(">II", header[16:24]))


def _validate_keyframe_uri(uri: Any, *, label: str, verify_file: bool) -> None:
    if not isinstance(uri, str) or not uri:
        raise replay.PayloadError(f"{label} keyframe URI must be non-empty")
    parsed = urlsplit(uri)
    if (
        parsed.scheme != "file"
        or parsed.netloc not in ("", "localhost")
        or parsed.query
        or parsed.fragment
    ):
        raise replay.PayloadError(f"{label} keyframe must use a plain file:// URI")
    decoded_path = unquote(parsed.path)
    if os.name == "nt" and re.match(r"^/[A-Za-z]:/", decoded_path):
        decoded_path = decoded_path[1:]
    path = Path(decoded_path)
    if not path.is_absolute() or path.suffix.lower() != ".png":
        raise replay.PayloadError(
            f"{label} keyframe URI must resolve to an absolute PNG path"
        )
    if not verify_file:
        return
    if not path.is_file() or path.stat().st_size <= 0:
        raise replay.PayloadError(f"{label} keyframe is missing or empty: {path}")
    dimensions = _png_dimensions(path)
    if dimensions != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
        raise replay.PayloadError(
            f"{label} keyframe must be {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}, "
            f"got {dimensions[0]}x{dimensions[1]}: {path}"
        )


def build_payload(
    *, prompt: str, first_frame_uri: str, last_frame_uri: str
) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "task": "fl2va",
        "conditions": [
            {
                "type": "image",
                "uri": first_frame_uri,
                "role": "keyframe",
                "frame_index": 0,
            },
            {
                "type": "image",
                "uri": last_frame_uri,
                "role": "keyframe",
                "frame_index": -1,
            },
        ],
        "target": {
            "short_edge": 768,
            "aspect_ratio": "9:16",
            "duration_seconds": EXPECTED_DURATION_SECONDS,
        },
        "num_outputs_per_prompt": 1,
        "num_inference_steps": EXPECTED_STEPS,
        "flow_shift": EXPECTED_FLOW_SHIFT,
        "audio_flow_shift": EXPECTED_AUDIO_FLOW_SHIFT,
        "seed": EXPECTED_SEED,
    }


def validate_payload(
    payload: Mapping[str, Any],
    *,
    quality_ir: Mapping[str, Any],
    verify_file: bool = True,
) -> dict[str, Any]:
    validate_quality_ir(quality_ir)
    if not isinstance(payload, Mapping):
        raise replay.PayloadError("payload must be a JSON object")
    value = dict(payload)
    expected_keys = {
        "prompt",
        "task",
        "conditions",
        "target",
        "num_outputs_per_prompt",
        "num_inference_steps",
        "flow_shift",
        "audio_flow_shift",
        "seed",
    }
    if set(value) != expected_keys:
        raise replay.PayloadError(f"payload fields must be exactly {sorted(expected_keys)}")
    if not isinstance(value["prompt"], str) or not value["prompt"].strip():
        raise replay.PayloadError("prompt must be a non-empty string")
    if value["task"] != "fl2va":
        raise replay.PayloadError("task must be 'fl2va'")
    conditions = value["conditions"]
    if not isinstance(conditions, list) or len(conditions) != 2:
        raise replay.PayloadError("conditions must contain first and last keyframes")
    signature = []
    for index, condition in enumerate(conditions):
        if not isinstance(condition, Mapping):
            raise replay.PayloadError(f"conditions[{index}] must be an object")
        if set(condition) != {"type", "uri", "role", "frame_index"}:
            raise replay.PayloadError(f"conditions[{index}] fields are invalid")
        if condition["type"] != "image" or condition["role"] != "keyframe":
            raise replay.PayloadError(f"conditions[{index}] must be an image keyframe")
        signature.append(condition["frame_index"])
    if signature != [0, -1]:
        raise replay.PayloadError("condition frame indices must be exactly [0, -1]")
    _validate_keyframe_uri(conditions[0]["uri"], label="first", verify_file=verify_file)
    _validate_keyframe_uri(conditions[1]["uri"], label="last", verify_file=verify_file)
    exact = {
        "target": {
            "short_edge": 768,
            "aspect_ratio": "9:16",
            "duration_seconds": EXPECTED_DURATION_SECONDS,
        },
        "num_outputs_per_prompt": 1,
        "num_inference_steps": EXPECTED_STEPS,
        "flow_shift": EXPECTED_FLOW_SHIFT,
        "audio_flow_shift": EXPECTED_AUDIO_FLOW_SHIFT,
        "seed": EXPECTED_SEED,
    }
    for field, expected in exact.items():
        if value[field] != expected:
            raise replay.PayloadError(f"{field} must be {expected!r}, got {value[field]!r}")
    return value


def submit_and_record(
    *,
    base_url: str,
    payload: Mapping[str, Any],
    quality_ir: Mapping[str, Any],
    submission_id: str,
    record_path: Path,
    connect_timeout: float = 15.0,
    response_timeout: float = 300.0,
    verify_file: bool = True,
    post=replay._post,
) -> tuple[int, dict[str, Any]]:
    value = validate_payload(payload, quality_ir=quality_ir, verify_file=verify_file)
    ir = validate_quality_ir(quality_ir)
    record = {
        "schema": SCHEMA,
        "submission_id": submission_id,
        "server_request_id": None,
        "state": "reserved",
        "request_sent": False,
        "created_at": replay.utc_now(),
        "updated_at": replay.utc_now(),
        "endpoint": replay.endpoint_url(base_url),
        "payload_sha256": hashlib.sha256(replay.payload_bytes(value)).hexdigest(),
        "quality_ir_sha256": hashlib.sha256(replay.payload_bytes(ir)).hexdigest(),
        "payload": value,
        "quality_ir": ir,
        "expected_output": EXPECTED_OUTPUT,
        "http_status": None,
        "server_status": None,
        "server_output_path": None,
        "response": None,
        "error": None,
    }
    replay.reserve_record(record_path, record)
    record.update(state="connecting", updated_at=replay.utc_now())
    replay.update_record(record_path, record)
    try:
        status, response = replay.post_once(
            base_url=base_url,
            payload=value,
            submission_id=submission_id,
            connect_timeout=connect_timeout,
            response_timeout=response_timeout,
            post=post,
        )
    except replay.ReplayError as exc:
        record.update(
            state=exc.kind,
            request_sent=exc.request_sent,
            http_status=exc.http_status,
            response={"raw_body": exc.response_body} if exc.response_body is not None else None,
            error=str(exc),
            updated_at=replay.utc_now(),
        )
        replay.update_record(record_path, record)
        raise
    record.update(
        state="submitted",
        request_sent=True,
        server_request_id=response["id"],
        http_status=status,
        server_status=response["status"],
        server_output_path=response.get("file_path"),
        response=response,
        error=None,
        updated_at=replay.utc_now(),
    )
    replay.update_record(record_path, record)
    return status, response


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Validate and optionally POST one 50-forward first/last FL2VA quality job."
    )
    result.add_argument("--quality-ir", type=Path, required=True)
    result.add_argument("--prompt-file", type=Path, required=True)
    result.add_argument("--first-frame-uri", required=True)
    result.add_argument("--last-frame-uri", required=True)
    result.add_argument("--output-payload", type=Path, required=True)
    result.add_argument("--submit", action="store_true")
    result.add_argument("--base-url", default=replay.DEFAULT_BASE_URL)
    result.add_argument("--submission-id")
    result.add_argument("--record", type=Path)
    result.add_argument("--connect-timeout", type=float, default=15.0)
    result.add_argument("--response-timeout", type=float, default=300.0)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        quality_ir = json.loads(args.quality_ir.read_text(encoding="utf-8"))
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        payload = validate_payload(
            build_payload(
                prompt=prompt,
                first_frame_uri=args.first_frame_uri,
                last_frame_uri=args.last_frame_uri,
            ),
            quality_ir=quality_ir,
            verify_file=True,
        )
        args.output_payload.parent.mkdir(parents=True, exist_ok=True)
        args.output_payload.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if not args.submit:
            print(json.dumps({"validated": True, "payload": str(args.output_payload)}))
            return 0
        if not args.submission_id or args.record is None:
            raise replay.PayloadError("--submit requires --submission-id and --record")
        _, response = submit_and_record(
            base_url=args.base_url,
            payload=payload,
            quality_ir=quality_ir,
            submission_id=args.submission_id,
            record_path=args.record,
            connect_timeout=args.connect_timeout,
            response_timeout=args.response_timeout,
        )
    except (OSError, ValueError, replay.ReplayError) as exc:
        print(f"quality_submission_error: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "submission_id": args.submission_id,
                "server_request_id": response["id"],
                "status": response["status"],
                "record": str(args.record),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
