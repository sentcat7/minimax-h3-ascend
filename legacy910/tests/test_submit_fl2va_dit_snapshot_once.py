from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


TOOLS = Path(__file__).parents[1] / "tools"
for name in ("replay_fl2va_once", "submit_fl2va_quality_once"):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

spec = importlib.util.spec_from_file_location(
    "submit_fl2va_dit_snapshot_once",
    TOOLS / "submit_fl2va_dit_snapshot_once.py",
)
assert spec is not None and spec.loader is not None
snapshot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snapshot)


def _ir() -> dict:
    return {
        "schema": "minimax_h3.fl2va_quality_ir/v1",
        "duration_seconds": 10.125,
        "fps": 24,
        "conditions": [0, -1],
        "stages": [
            {
                "segment": 1,
                "name": "a",
                "transition_at": 0.0,
                "locked_at": 0.0,
                "hold_until": 0.5,
            },
            {
                "segment": 2,
                "name": "b",
                "transition_at": 1.0,
                "locked_at": 1.1,
                "hold_until": 1.6,
            },
            {
                "segment": 3,
                "name": "c",
                "transition_at": 2.0,
                "locked_at": 2.1,
                "hold_until": 10.125,
            },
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


def _payload() -> dict:
    first_uri = (Path.cwd() / "first.png").resolve().as_uri()
    last_uri = (Path.cwd() / "last.png").resolve().as_uri()
    return {
        "prompt": "three-segment exact state lock",
        "task": "fl2va",
        "conditions": [
            {
                "type": "image",
                "uri": first_uri,
                "role": "keyframe",
                "frame_index": 0,
            },
            {
                "type": "image",
                "uri": last_uri,
                "role": "keyframe",
                "frame_index": -1,
            },
        ],
        "target": {
            "short_edge": 768,
            "aspect_ratio": "9:16",
            "duration_seconds": 10.125,
        },
        "num_outputs_per_prompt": 1,
        "num_inference_steps": 50,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "seed": 2101,
    }


def test_snapshot_payload_changes_only_forward_count() -> None:
    payload = _payload()
    result = snapshot.build_snapshot_payload(
        payload,
        quality_ir=_ir(),
        verify_file=False,
    )
    expected = json.loads(json.dumps(payload))
    expected["num_inference_steps"] = 2
    assert result == expected
    assert payload["num_inference_steps"] == 50
