#!/usr/bin/env python3
"""Compare generated H3 audio latents with a clean Audio-VAE reference latent."""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def _tensor_stats(value: torch.Tensor) -> dict[str, object]:
    data = value.detach().float().cpu()
    return {
        "shape": list(data.shape),
        "finite": bool(torch.isfinite(data).all()),
        "min": float(data.min()),
        "max": float(data.max()),
        "mean": float(data.mean()),
        "std": float(data.std(unbiased=False)),
        "rms": float(torch.sqrt(data.square().mean())),
    }


def _lag1(value: torch.Tensor) -> float:
    flat = value.detach().float().cpu().reshape(-1, value.shape[-1])
    left = flat[:, :-1].reshape(-1)
    right = flat[:, 1:].reshape(-1)
    left = left - left.mean()
    right = right - right.mean()
    denom = float(torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right))
    return float(torch.dot(left, right) / denom) if denom > 0 else math.nan


def _channel_stats(value: torch.Tensor) -> dict[str, list[float]]:
    # Canonical latent is [audio_channel, latent_channel, time].
    data = value.detach().float().cpu()
    return {
        "mean": data.mean(dim=(0, 2)).tolist(),
        "std": data.std(dim=(0, 2), unbiased=False).tolist(),
        "rms": torch.sqrt(data.square().mean(dim=(0, 2))).tolist(),
    }


def _write_pcm16(path: Path, waveform: torch.Tensor, sample_rate: int) -> None:
    samples = waveform.detach().float().cpu()
    if samples.ndim == 3 and samples.shape[1] == 1:
        samples = samples[:, 0, :]
    if samples.ndim != 2:
        raise ValueError(f"expected [channels,samples], got {tuple(samples.shape)}")
    pcm = (samples.clamp(-1, 1).t() * 32767.0).round().to(torch.int16).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(int(samples.shape[0]))
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.tobytes())


def _load_model(component_dir: Path, device: str):
    # ReferenceEncodingStage uses the SGLang runtime model, whose legacy-910
    # attention path is patched. The model-package wrapper still calls SDPA in
    # its encoder and fails on d801 ("can not cast format when output is input").
    from safetensors.torch import load_file
    from sglang.multimodal_gen.configs.models.vaes.minimax_h3_audio import (
        MiniMaxH3AudioVAEConfig,
    )
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import (
        MiniMaxH3AudioVAE,
    )

    model = MiniMaxH3AudioVAE(MiniMaxH3AudioVAEConfig())
    model.load_state_dict(load_file(component_dir / "model.safetensors"), strict=True)
    return model.eval().to(device=device, dtype=torch.float32)


@torch.inference_mode()
def _encode_clean_reference(
    model, waveform: torch.Tensor, sample_rate: int, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    if sample_rate != 32000:
        import torchaudio

        waveform = torchaudio.functional.resample(waveform, sample_rate, 32000)
    if waveform.ndim != 2 or waveform.shape[0] != 2:
        raise ValueError(f"expected stereo waveform [2,S], got {tuple(waveform.shape)}")
    device = next(model.parameters()).device
    audio_data = model.preprocess(waveform.unsqueeze(1).to(device), 32000)
    encoded = model.encoder(audio_data)
    if bool(getattr(model, "attn_proj", False)):
        # Both the model-package and current SGLang native pre_block still use
        # NPU SDPA, which fails on legacy d801. This diagnostic keeps the
        # convolutional encoder on NPU but runs the small ~400-token attention
        # projection on CPU with the same weights/math.
        pre_block = model.pre_block.to("cpu")
        encoded = pre_block(encoded.transpose(1, 2).cpu()).transpose(1, 2)
    latent = model.mean_proj.to("cpu")(encoded.cpu()).float()
    if latent.ndim != 3:
        raise ValueError(f"expected 3D encoded latent, got {tuple(latent.shape)}")
    if latent.shape[1] != 32:
        if latent.shape[-1] != 32:
            raise ValueError(f"cannot canonicalize encoded latent {tuple(latent.shape)}")
        latent = latent.transpose(1, 2).contiguous()
    return ((latent - mean.cpu()) / std.cpu()).detach().cpu()


def _distribution_delta(generated: torch.Tensor, reference: torch.Tensor) -> dict[str, object]:
    generated_channels = _channel_stats(generated)
    reference_channels = _channel_stats(reference)
    mean_delta = torch.tensor(generated_channels["mean"]) - torch.tensor(
        reference_channels["mean"]
    )
    std_ratio = torch.tensor(generated_channels["std"]) / torch.tensor(
        reference_channels["std"]
    ).clamp_min(1e-12)
    overlap = min(int(generated.shape[-1]), int(reference.shape[-1]))
    generated_overlap = generated[..., :overlap].float().reshape(2, -1)
    reference_overlap = reference[..., :overlap].float().reshape(2, -1)
    channel_cosine = torch.nn.functional.cosine_similarity(
        generated_overlap, reference_overlap, dim=1
    )
    return {
        "latent_channel_mean_delta_rms": float(torch.sqrt(mean_delta.square().mean())),
        "latent_channel_std_ratio_median": float(std_ratio.median()),
        "latent_channel_std_ratio_min": float(std_ratio.min()),
        "latent_channel_std_ratio_max": float(std_ratio.max()),
        "overlap_time": overlap,
        "channel_cosine": channel_cosine.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--reference-wav", type=Path, required=True)
    parser.add_argument("--component-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--decode-roundtrip", action="store_true")
    args = parser.parse_args()

    import torchaudio

    artifact = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    generated = artifact["audio"]["tensor"].detach().float().cpu()
    if generated.ndim != 3 or tuple(generated.shape[:2]) != (2, 32):
        raise ValueError(f"expected generated latent [2,32,T], got {tuple(generated.shape)}")

    config = json.loads((args.component_dir / "config.json").read_text("utf-8"))
    mean = torch.tensor(config["latents_mean"], dtype=torch.float32).view(1, 32, 1)
    std = torch.tensor(config["latents_std"], dtype=torch.float32).view(1, 32, 1)
    waveform, sample_rate = torchaudio.load(str(args.reference_wav))

    torch.npu.set_device(args.device)
    model = _load_model(args.component_dir, args.device)
    reference = _encode_clean_reference(model, waveform, sample_rate, mean, std)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "minimax-h3-clean-audio-latent/v1",
            "source_wav": str(args.reference_wav),
            "sample_rate": 32000,
            "tensor": reference,
        },
        args.output_dir / "clean-reference.normalized-latent.pt",
    )

    report = {
        "schema": "minimax-h3-audio-latent-distribution/v1",
        "request_id": artifact.get("request_id"),
        "snapshot": str(args.snapshot),
        "reference_wav": str(args.reference_wav),
        "generated": {
            **_tensor_stats(generated),
            "lag1": _lag1(generated),
            "latent_channels": _channel_stats(generated),
        },
        "clean_reference": {
            **_tensor_stats(reference),
            "lag1": _lag1(reference),
            "latent_channels": _channel_stats(reference),
        },
        "distribution_delta": _distribution_delta(generated, reference),
        "roundtrip_waveform": None,
    }
    if args.decode_roundtrip:
        roundtrip = model.decode(
            reference.to(args.device) * std.to(args.device) + mean.to(args.device)
        )
        torch.npu.synchronize()
        _write_pcm16(args.output_dir / "clean-reference.roundtrip.wav", roundtrip, 32000)
        report["roundtrip_waveform"] = _tensor_stats(roundtrip)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), "utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
