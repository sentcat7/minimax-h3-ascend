#!/usr/bin/env python3
"""Submit one deterministic MiniMax-H3 FL2VA request, with no retries.

The fixed SGLang API generates the canonical video job ID server-side.
``submission_id`` is a local audit identifier only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import unquote, urlsplit

import httpx

SCHEMA = "minimax_h3.fl2va_replay/v1"
ENDPOINT = "/v1/videos"
DEFAULT_BASE_URL = "http://127.0.0.1:51"
DEFAULT_FIRST_FRAME_URI = (
    "file:///data/h3/fixtures/r9-fl2va-first-frame-1344x768.png"
)
DEFAULT_PROMPT = (
    "Continue naturally from the supplied first frame, with synchronized "
    "ambient sound."
)
EXPECTED_OUTPUT = {
    "width": 1344,
    "height": 768,
    "fps": 24,
    "frame_count": 124,
    "duration_seconds": 124 / 24,
    "audio_sample_rate": 32000,
    "audio_channels": 2,
    "container": "mp4",
}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PostFunction = Callable[..., httpx.Response]


class ReplayError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        kind: str,
        request_sent: bool = False,
        http_status: int | None = None,
        response_body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.request_sent = request_sent
        self.http_status = http_status
        self.response_body = response_body


class PayloadError(ReplayError):
    def __init__(self, message: str) -> None:
        super().__init__(message, kind="payload_error")


class RecordExistsError(ReplayError):
    def __init__(self, path: Path) -> None:
        super().__init__(
            f"record already exists; refusing a second POST: {path}",
            kind="record_exists",
        )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_payload(first_frame_uri: str, *, prompt: str = DEFAULT_PROMPT) -> dict:
    # 5.0 requested seconds aligns to 124 frames (17n+5), delivered at 24 FPS.
    return {
        "prompt": prompt,
        "task": "fl2va",
        "conditions": [
            {
                "type": "image",
                "uri": first_frame_uri,
                "role": "keyframe",
                "frame_index": 0,
            }
        ],
        "target": {
            "short_edge": 768,
            "aspect_ratio": "16:9",
            "duration_seconds": 5.0,
        },
        "num_outputs_per_prompt": 1,
        "num_inference_steps": 2,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "seed": 2101,
    }


def payload_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _png_dimensions(path: Path) -> tuple[int, int]:
    try:
        header = path.read_bytes()[:24]
    except OSError as exc:
        raise PayloadError(f"cannot read first-frame PNG {path}: {exc}") from exc
    if (
        len(header) != 24
        or header[:8] != _PNG_SIGNATURE
        or header[12:16] != b"IHDR"
    ):
        raise PayloadError(f"first-frame material is not a valid PNG: {path}")
    return tuple(int(value) for value in struct.unpack(">II", header[16:24]))


def _validate_frame_uri(uri: Any, *, verify_file: bool) -> None:
    if not isinstance(uri, str) or not uri:
        raise PayloadError("conditions[0].uri must be a non-empty file:// URI")
    parsed = urlsplit(uri)
    if (
        parsed.scheme != "file"
        or parsed.netloc not in ("", "localhost")
        or parsed.query
        or parsed.fragment
    ):
        raise PayloadError(
            "conditions[0].uri must be a plain server-local file:// URI"
        )
    decoded_path = unquote(parsed.path)
    # pathlib does not recognize RFC 8089's /C:/... representation as a
    # Windows absolute path. Keep the Linux production path unchanged while
    # allowing the same safety validation to run in the Windows dev suite.
    if os.name == "nt" and re.match(r"^/[A-Za-z]:/", decoded_path):
        decoded_path = decoded_path[1:]
    path = Path(decoded_path)
    if not path.is_absolute() or path.suffix.lower() != ".png":
        raise PayloadError(
            "conditions[0].uri must resolve to an absolute PNG path"
        )
    if not verify_file:
        return
    if not path.is_file() or path.stat().st_size <= 0:
        raise PayloadError(f"first-frame PNG is missing or empty: {path}")
    width, height = _png_dimensions(path)
    if (width, height) != (1344, 768):
        raise PayloadError(
            f"first-frame PNG must be 1344x768, got {width}x{height}: {path}"
        )


def validate_payload(
    payload: Mapping[str, Any], *, verify_file: bool = True
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise PayloadError("payload must be a JSON object")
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
        raise PayloadError(
            f"payload fields must be exactly {sorted(expected_keys)}"
        )
    if not isinstance(value["prompt"], str) or not value["prompt"].strip():
        raise PayloadError("prompt must be a non-empty string")
    if value["task"] != "fl2va":
        raise PayloadError("task must be 'fl2va'")
    conditions = value["conditions"]
    if not isinstance(conditions, list) or len(conditions) != 1:
        raise PayloadError("conditions must contain one first-frame keyframe")
    condition = conditions[0]
    if not isinstance(condition, Mapping) or dict(condition) != {
        "type": "image",
        "uri": condition.get("uri") if isinstance(condition, Mapping) else None,
        "role": "keyframe",
        "frame_index": 0,
    }:
        raise PayloadError(
            "conditions[0] must be image/keyframe at frame_index 0"
        )
    _validate_frame_uri(condition["uri"], verify_file=verify_file)
    exact = {
        "target": {
            "short_edge": 768,
            "aspect_ratio": "16:9",
            "duration_seconds": 5.0,
        },
        "num_outputs_per_prompt": 1,
        "num_inference_steps": 2,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "seed": 2101,
    }
    for field, expected in exact.items():
        if value[field] != expected:
            raise PayloadError(
                f"{field} must be {expected!r}, got {value[field]!r}"
            )
    return value


def endpoint_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise PayloadError("base URL must be a bare http(s) origin")
    return f"{parsed.scheme}://{parsed.netloc}{ENDPOINT}"


def _post(
    url: str,
    *,
    content: bytes,
    headers: Mapping[str, str],
    connect_timeout: float,
    response_timeout: float,
) -> httpx.Response:
    timeout = httpx.Timeout(
        connect=connect_timeout,
        read=response_timeout,
        write=response_timeout,
        pool=connect_timeout,
    )
    with httpx.Client(
        timeout=timeout,
        transport=httpx.HTTPTransport(retries=0),
    ) as client:
        return client.post(url, content=content, headers=dict(headers))


def post_once(
    *,
    base_url: str,
    payload: Mapping[str, Any],
    submission_id: str,
    connect_timeout: float,
    response_timeout: float,
    post: PostFunction = _post,
) -> tuple[int, dict[str, Any]]:
    """Make exactly one POST. There is deliberately no retry loop."""

    if not _ID_RE.fullmatch(submission_id):
        raise PayloadError("submission_id contains unsupported characters")
    if connect_timeout <= 0 or response_timeout <= 0:
        raise PayloadError("timeouts must be positive")
    body = payload_bytes(payload)
    try:
        response = post(
            endpoint_url(base_url),
            content=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Content-Length": str(len(body)),
                "User-Agent": "minimax-h3-legacy910-replay/1",
                # Audit correlation only; SGLang returns its own job id.
                "X-H3-Replay-ID": submission_id,
            },
            connect_timeout=float(connect_timeout),
            response_timeout=float(response_timeout),
        )
    except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
        raise ReplayError(
            f"connect failure before POST completion: {exc}",
            kind="connect_failure",
        ) from exc
    except httpx.TransportError as exc:
        raise ReplayError(
            "POST outcome unknown after connection; no automatic retry",
            kind="outcome_unknown",
            request_sent=True,
        ) from exc

    text = response.text
    if len(response.content) > 1024 * 1024:
        raise ReplayError(
            "server response exceeds 1 MiB",
            kind="invalid_response",
            request_sent=True,
            http_status=response.status_code,
        )
    if not 200 <= response.status_code < 300:
        raise ReplayError(
            f"server rejected POST: HTTP {response.status_code}",
            kind="server_rejected",
            request_sent=True,
            http_status=response.status_code,
            response_body=text,
        )
    try:
        decoded = response.json()
    except ValueError as exc:
        raise ReplayError(
            "2xx server response is not JSON",
            kind="invalid_response",
            request_sent=True,
            http_status=response.status_code,
            response_body=text,
        ) from exc
    if (
        not isinstance(decoded, dict)
        or not isinstance(decoded.get("id"), str)
        or not decoded["id"]
        or not isinstance(decoded.get("status"), str)
        or not decoded["status"]
    ):
        raise ReplayError(
            "2xx response lacks a video id/status",
            kind="invalid_response",
            request_sent=True,
            http_status=response.status_code,
            response_body=text,
        )
    return response.status_code, decoded


def _write_json(stream, value: Mapping[str, Any]) -> None:
    json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())


def reserve_record(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            _write_json(stream, value)
    except FileExistsError as exc:
        raise RecordExistsError(path) from exc


def update_record(path: Path, value: Mapping[str, Any]) -> None:
    fd, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            _write_json(stream, value)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def submit_and_record(
    *,
    base_url: str,
    payload: Mapping[str, Any],
    submission_id: str,
    record_path: Path,
    connect_timeout: float = 15.0,
    response_timeout: float = 300.0,
    verify_file: bool = True,
    post: PostFunction = _post,
) -> tuple[int, dict[str, Any]]:
    value = validate_payload(payload, verify_file=verify_file)
    record = {
        "schema": SCHEMA,
        "submission_id": submission_id,
        "server_request_id": None,
        "state": "reserved",
        "request_sent": False,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "endpoint": endpoint_url(base_url),
        "payload_sha256": hashlib.sha256(payload_bytes(value)).hexdigest(),
        "payload": value,
        "expected_output": EXPECTED_OUTPUT,
        "http_status": None,
        "server_status": None,
        "server_output_path": None,
        "response": None,
        "error": None,
    }
    reserve_record(record_path, record)
    record.update(state="connecting", updated_at=utc_now())
    update_record(record_path, record)
    try:
        status, response = post_once(
            base_url=base_url,
            payload=value,
            submission_id=submission_id,
            connect_timeout=connect_timeout,
            response_timeout=response_timeout,
            post=post,
        )
    except ReplayError as exc:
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
            updated_at=utc_now(),
        )
        update_record(record_path, record)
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
        updated_at=utc_now(),
    )
    update_record(record_path, record)
    return status, response


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "POST one validated two-step FL2VA job. "
            "Never starts, restarts, probes, retries, polls, or downloads."
        )
    )
    result.add_argument("--base-url", default=DEFAULT_BASE_URL)
    result.add_argument("--first-frame-uri", default=DEFAULT_FIRST_FRAME_URI)
    result.add_argument("--prompt", default=DEFAULT_PROMPT)
    result.add_argument("--submission-id", required=True)
    result.add_argument("--record", type=Path, required=True)
    result.add_argument("--connect-timeout", type=float, default=15.0)
    result.add_argument("--response-timeout", type=float, default=300.0)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        _, response = submit_and_record(
            base_url=args.base_url,
            payload=build_payload(
                args.first_frame_uri, prompt=args.prompt
            ),
            submission_id=args.submission_id,
            record_path=args.record,
            connect_timeout=args.connect_timeout,
            response_timeout=args.response_timeout,
        )
    except ReplayError as exc:
        print(f"{exc.kind}: {exc}", file=sys.stderr)
        return {
            "payload_error": 2,
            "record_exists": 3,
            "connect_failure": 4,
            "server_rejected": 5,
            "outcome_unknown": 6,
            "invalid_response": 7,
        }.get(exc.kind, 8)

    print(
        json.dumps(
            {
                "submission_id": args.submission_id,
                "server_request_id": response["id"],
                "status": response["status"],
                "output_path": response.get("file_path"),
                "record": str(args.record),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
