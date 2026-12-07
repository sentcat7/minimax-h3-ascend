from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch


MODULE_PATH = Path(__file__).parents[1] / "tools" / "replay_video_vae_ab.py"
SPEC = importlib.util.spec_from_file_location("replay_video_vae_ab", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_reverse_normalize_uses_channel_axis() -> None:
    latent = torch.ones(1, 24, 2, 3, 4)
    config = {"latents_mean": list(range(24)), "latents_std": [2.0] * 24}
    actual = MODULE.reverse_normalize(latent, config)
    assert actual.shape == latent.shape
    assert torch.equal(actual[:, 0], torch.full_like(actual[:, 0], 2.0))
    assert torch.equal(actual[:, 23], torch.full_like(actual[:, 23], 25.0))


def test_tensor_sha256_is_exact_and_requires_contiguous_cpu() -> None:
    tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    assert MODULE._tensor_sha256(tensor) == MODULE._tensor_sha256(tensor.clone())
    changed = tensor.clone()
    changed[1, 2, 3] += 1
    assert MODULE._tensor_sha256(tensor) != MODULE._tensor_sha256(changed)
    with pytest.raises(ValueError, match="contiguous CPU"):
        MODULE._tensor_sha256(tensor.transpose(0, 1))


def test_decode_parser_defaults_to_one_repeat_and_accepts_two(tmp_path: Path) -> None:
    base = [
        "decode",
        "--topology",
        "tp8",
        "--snapshot",
        str(tmp_path / "latent.pt"),
        "--component-dir",
        str(tmp_path / "vae"),
        "--output",
        str(tmp_path / "frames.pt"),
        "--report-dir",
        str(tmp_path / "reports"),
    ]
    assert MODULE.build_parser().parse_args(base).repeat == 1
    assert MODULE.build_parser().parse_args([*base, "--repeat", "2"]).repeat == 2


@pytest.mark.parametrize(
    ("length", "expected"),
    [(256, []), (768, [160, 336, 512]), (1344, [176, 352, 528, 704, 896, 1088])],
)
def test_tile_boundaries_match_released_split_plan(length: int, expected: list[int]) -> None:
    assert MODULE._tile_boundaries(length) == expected


def test_compare_exact_tensors_passes(tmp_path: Path) -> None:
    frames = torch.linspace(0, 1, 3 * 2 * 32 * 48).reshape(1, 3, 2, 32, 48)
    reference = tmp_path / "reference.pt"
    candidate = tmp_path / "candidate.pt"
    report = tmp_path / "report.json"
    torch.save({"frames": frames}, reference)
    torch.save({"frames": frames.clone()}, candidate)
    args = MODULE.build_parser().parse_args(
        [
            "compare",
            "--reference",
            str(reference),
            "--candidate",
            str(candidate),
            "--report",
            str(report),
        ]
    )
    assert MODULE.compare(args) == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["max_abs"] == 0
    assert payload["cosine"] == pytest.approx(1.0)
    assert payload["psnr_db"] == float("inf")
    assert payload["ssim_global"] == pytest.approx(1.0)


def test_component_config_rejects_wrong_channel_count(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"latents_mean": [0.0], "latents_std": [1.0]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="24 values"):
        MODULE._read_component_config(tmp_path)
