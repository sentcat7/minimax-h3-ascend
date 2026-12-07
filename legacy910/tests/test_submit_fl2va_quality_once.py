from __future__ import annotations

import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path

import httpx
import pytest


TOOLS = Path(__file__).parents[1] / "tools"
replay_spec = importlib.util.spec_from_file_location(
    "replay_fl2va_once", TOOLS / "replay_fl2va_once.py"
)
assert replay_spec and replay_spec.loader
replay = importlib.util.module_from_spec(replay_spec)
sys.modules[replay_spec.name] = replay
replay_spec.loader.exec_module(replay)

quality_spec = importlib.util.spec_from_file_location(
    "submit_fl2va_quality_once", TOOLS / "submit_fl2va_quality_once.py"
)
assert quality_spec and quality_spec.loader
quality = importlib.util.module_from_spec(quality_spec)
sys.modules[quality_spec.name] = quality
quality_spec.loader.exec_module(quality)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def _write_png(path: Path, width: int = 768, height: int = 1344) -> None:
    row = b"\x00" + b"\x20\x40\x60" * width
    path.write_bytes(
        quality._PNG_SIGNATURE
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(row * height))
        + _chunk(b"IEND", b"")
    )


def _ir() -> dict:
    return {
        "schema": quality.SCHEMA,
        "duration_seconds": 10.125,
        "fps": 24,
        "conditions": [0, -1],
        "stages": [
            {"segment": 1, "name": "a", "transition_at": 0.0, "locked_at": 0.0, "hold_until": 0.5},
            {"segment": 2, "name": "b", "transition_at": 1.0, "locked_at": 1.1, "hold_until": 1.6},
            {"segment": 3, "name": "c", "transition_at": 2.0, "locked_at": 2.1, "hold_until": 10.125},
        ],
        "camera": {"pullback_not_before_seconds": 8.9},
        "final_subject_frame_height_ratio": 0.30,
        "num_inference_steps": 50,
        "sigma_count": 51,
        "transformer_forward_count": 50,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "seed": 2101,
        "short_edge": 768,
        "aspect_ratio": "9:16",
    }


def _payload(tmp_path: Path) -> dict:
    first = tmp_path / "first.png"
    last = tmp_path / "last.png"
    _write_png(first)
    _write_png(last)
    return quality.build_payload(
        prompt="three-segment exact state lock",
        first_frame_uri=first.as_uri(),
        last_frame_uri=last.as_uri(),
    )


def test_official_quality_contract_and_anchor_order(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    assert quality.validate_payload(payload, quality_ir=_ir()) == payload
    assert [item["frame_index"] for item in payload["conditions"]] == [0, -1]
    assert payload["num_inference_steps"] == 50
    assert payload["target"] == {
        "short_edge": 768,
        "aspect_ratio": "9:16",
        "duration_seconds": 10.125,
    }
    assert quality.EXPECTED_SIGMA_COUNT == 51
    assert quality.EXPECTED_TRANSFORMER_FORWARDS == 50


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda ir: ir.update(conditions=[-1, 0]), "conditions"),
        (lambda ir: ir.update(num_inference_steps=49), "num_inference_steps"),
        (lambda ir: ir["camera"].update(pullback_not_before_seconds=8.8), "8.9s"),
        (lambda ir: ir.update(final_subject_frame_height_ratio=0.20), "frame-height ratio"),
        (lambda ir: ir["stages"][0].update(hold_until=0.2), "at least 10 frames"),
    ],
)
def test_quality_ir_rejects_drift(mutate, message: str) -> None:
    ir = _ir()
    mutate(ir)
    with pytest.raises(replay.PayloadError, match=message):
        quality.validate_quality_ir(ir)


def test_payload_rejects_reversed_anchor_order(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["conditions"].reverse()
    with pytest.raises(replay.PayloadError, match=r"\[0, -1\]"):
        quality.validate_payload(payload, quality_ir=_ir())


def test_wrong_keyframe_shape_fails_closed(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    wrong = tmp_path / "wrong.png"
    _write_png(wrong, 768, 768)
    payload["conditions"][1]["uri"] = wrong.as_uri()
    with pytest.raises(replay.PayloadError, match="768x1344"):
        quality.validate_payload(payload, quality_ir=_ir())


class _Post:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, url: str, **kwargs) -> httpx.Response:
        self.calls.append((url, kwargs))
        return httpx.Response(200, json={"id": "quality-video", "status": "queued"})


def test_single_post_reservation_blocks_duplicate(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    post = _Post()
    record = tmp_path / "record.json"
    status, response = quality.submit_and_record(
        base_url="http://127.0.0.1:51",
        payload=payload,
        quality_ir=_ir(),
        submission_id="r40-quality-once",
        record_path=record,
        post=post,
    )
    assert status == 200
    assert response["id"] == "quality-video"
    assert len(post.calls) == 1
    saved = json.loads(record.read_text())
    assert saved["state"] == "submitted"
    assert saved["quality_ir"]["sigma_count"] == 51

    with pytest.raises(replay.RecordExistsError):
        quality.submit_and_record(
            base_url="http://127.0.0.1:51",
            payload=payload,
            quality_ir=_ir(),
            submission_id="r40-quality-once",
            record_path=record,
            post=_Post(),
        )
