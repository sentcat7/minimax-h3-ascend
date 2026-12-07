from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


TOOL = Path(__file__).parents[1] / "tools" / "compare_h3_dit_forward_snapshots.py"
SPEC = importlib.util.spec_from_file_location("compare_h3_dit_forward_snapshots", TOOL)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _write(directory: Path, request: str, rank: int, value: float) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    tensor = torch.tensor([value], dtype=torch.float32)
    torch.save(
        {
            "schema": MODULE.SCHEMA,
            "request_id": request,
            "rank": rank,
            "world_size": 1,
            "step": 0,
            "video_sigma": 1.0,
            "audio_sigma": 1.0,
            "forward_kwargs": {"x": tensor},
            "video_target_before": tensor,
            "audio_target_before": tensor,
            "raw_video_velocity": tensor,
            "raw_audio_velocity": tensor,
            "video_target_after": tensor,
            "audio_target_after": tensor,
        },
        directory / f"{request}.rank-{rank}.dit-forward.pt",
    )


def test_compare_snapshots_ignores_request_id_and_accepts_exact(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    _write(left, "baseline", 0, 1.0)
    _write(right, "candidate", 0, 1.0)
    report = MODULE.compare_directories(left, right, expected_world_size=1)
    assert report["exact"] is True


def test_compare_snapshots_reports_tensor_drift(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    _write(left, "baseline", 0, 1.0)
    _write(right, "candidate", 0, 2.0)
    report = MODULE.compare_directories(left, right, expected_world_size=1)
    assert report["exact"] is False
    assert report["ranks"]["0.dit-forward.pt"]["differences"]["forward_kwargs.x"]["max_abs"] == 1.0
