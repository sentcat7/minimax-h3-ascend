#!/usr/bin/env python3
"""Submit one production-shape, two-forward FL2VA snapshot request."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import replay_fl2va_once as replay
import submit_fl2va_quality_once as quality


SCHEMA = "minimax_h3.fl2va_dit_snapshot/v1"
SNAPSHOT_STEPS = 2


def build_snapshot_payload(
    payload: Mapping[str, Any],
    *,
    quality_ir: Mapping[str, Any],
    verify_file: bool = True,
) -> dict[str, Any]:
    """Validate the normal 50-forward contract before changing only steps."""
    normal = quality.validate_payload(
        payload,
        quality_ir=quality_ir,
        verify_file=verify_file,
    )
    value = json.loads(json.dumps(normal, ensure_ascii=False))
    value["num_inference_steps"] = SNAPSHOT_STEPS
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
    value = build_snapshot_payload(
        payload,
        quality_ir=quality_ir,
        verify_file=verify_file,
    )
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
        "payload": value,
        "quality_contract": {
            "canvas": "768x1344",
            "duration_seconds": quality.EXPECTED_DURATION_SECONDS,
            "conditions": [0, -1],
            "normal_transformer_forwards": quality.EXPECTED_TRANSFORMER_FORWARDS,
            "diagnostic_transformer_forwards": SNAPSHOT_STEPS,
            "seed": quality.EXPECTED_SEED,
            "flow_shift": quality.EXPECTED_FLOW_SHIFT,
            "audio_flow_shift": quality.EXPECTED_AUDIO_FLOW_SHIFT,
        },
        "http_status": None,
        "server_status": None,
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
            response=(
                {"raw_body": exc.response_body}
                if exc.response_body is not None
                else None
            ),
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
        response=response,
        error=None,
        updated_at=replay.utc_now(),
    )
    replay.update_record(record_path, record)
    return status, response


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-payload", type=Path, required=True)
    parser.add_argument("--quality-ir", type=Path, required=True)
    parser.add_argument("--submission-id", required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--base-url", default=replay.DEFAULT_BASE_URL)
    parser.add_argument("--connect-timeout", type=float, default=15.0)
    parser.add_argument("--response-timeout", type=float, default=300.0)
    args = parser.parse_args()
    try:
        payload = json.loads(args.base_payload.read_text(encoding="utf-8"))
        quality_ir = json.loads(args.quality_ir.read_text(encoding="utf-8"))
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
        print(f"snapshot_submission_error: {exc}")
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
