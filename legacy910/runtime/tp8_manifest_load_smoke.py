"""Load one real MiniMax-H3 component from the completed TP8 manifest.

This is a load-only gate.  It initializes the externally owned HCCL WORLD,
attaches SGLang's TP/DiT/VAE coordinators, constructs the real native model,
streams common+rank-local safetensors, writes per-rank evidence, and exits
without running a synthetic or full-shape forward.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from torchrun_entry import RuntimeContext, bootstrap, get_control_group


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("text_encoder", "transformer"), required=True)
    parser.add_argument(
        "--model-root", default="/data/model/MiniMax-H3/FL2VA"
    )
    return parser.parse_args()


def _server_args():
    from sglang.multimodal_gen.runtime.server_args.server_args import (
        prepare_server_args,
        set_global_server_args,
    )

    args = prepare_server_args(
        [
            "--model-path",
            "/data/model/MiniMax-H3",
            "--model-variant",
            "fl2va",
            "--num-gpus",
            "8",
            "--dp-size",
            "1",
            "--tp-size",
            "8",
            "--sp-degree",
            "1",
            "--ulysses-degree",
            "1",
            "--ring-degree",
            "1",
            "--encoder-parallel",
            "fold",
            "--enable-cfg-parallel",
            "false",
            "--attention-backend",
            "ascend_910_exact",
        ]
    )
    set_global_server_args(args)
    return args


def _attach_sglang_groups() -> None:
    from sglang.multimodal_gen.runtime.distributed import parallel_state

    parallel_state.maybe_init_distributed_environment_and_model_parallel(
        tp_size=8,
        sp_size=1,
        cfg_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        dp_size=1,
        distributed_init_method="env://",
        dist_timeout=int(os.getenv("HCCL_EXEC_TIMEOUT", "1800")),
    )


def _load(component: str, model_root: Path, server_args):
    if component == "text_encoder":
        from sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader import (
            TextEncoderLoader,
        )

        loader = TextEncoderLoader()
        library = "transformers"
    else:
        from sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader import (
            TransformerLoader,
        )

        loader = TransformerLoader()
        library = "diffusers"
    model, memory_usage = loader.load(
        str(model_root / component), server_args, component, library
    )
    return model, float(memory_usage)


def _model_report(model, memory_usage: float) -> dict[str, object]:
    import torch

    state = model.state_dict(keep_vars=True)
    dtypes: dict[str, int] = {}
    total_bytes = 0
    meta = []
    for name, tensor in state.items():
        if tensor.is_meta:
            meta.append(name)
        dtype = str(tensor.dtype)
        dtypes[dtype] = dtypes.get(dtype, 0) + 1
        total_bytes += tensor.numel() * tensor.element_size()
    return {
        "state_key_count": len(state),
        "state_bytes": total_bytes,
        "state_dtypes": dtypes,
        "meta_keys": meta,
        "reported_memory_usage_gib": memory_usage,
        "npu_memory_allocated": int(torch.npu.memory_allocated()),
        "npu_memory_reserved": int(torch.npu.memory_reserved()),
    }


def _agree_failure(context: RuntimeContext, error: BaseException | None) -> bool:
    import torch
    import torch.distributed as dist

    flag = torch.tensor([1 if error is not None else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=get_control_group())
    return bool(flag.item())


def main() -> int:
    options = parse_args()
    context = bootstrap()
    import torch
    import torch.distributed as dist

    _attach_sglang_groups()
    args = _server_args()
    result_dir = Path(
        os.getenv(
            "H3_TP8_LOAD_SMOKE_DIR",
            f"/data/h3/outputs/tp8-load-smoke-{options.component}",
        )
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    error: BaseException | None = None
    model = None
    report: dict[str, object] = {}
    try:
        model, memory_usage = _load(options.component, Path(options.model_root), args)
        report = _model_report(model, memory_usage)
        if report["meta_keys"]:
            raise RuntimeError(f"manifest load left meta tensors: {report['meta_keys'][:8]}")
        if "torch.bfloat16" in report["state_dtypes"]:
            raise RuntimeError("manifest load left BF16 tensors")
        evidence = Path(os.environ["H3_TP8_LOAD_EVIDENCE_DIR"]) / (
            f"rank{context.rank}.{options.component}.json"
        )
        if not evidence.is_file():
            raise RuntimeError(f"manifest load evidence missing: {evidence}")
        report["load_evidence"] = str(evidence)
    except BaseException as exc:
        error = exc
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()

    globally_failed = _agree_failure(context, error)
    report.update(asdict(context))
    report["component"] = options.component
    report["globally_failed"] = globally_failed
    (result_dir / f"rank{context.rank}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if model is not None:
        del model
    gc.collect()
    torch.npu.empty_cache()
    dist.barrier()
    if globally_failed:
        raise RuntimeError(f"TP8 manifest load failed; see {result_dir}") from error
    if context.rank == 0:
        (result_dir / "SUCCESS").write_text(
            f"TP8 manifest load passed: {options.component}\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"legacy d801 TP8 manifest load smoke failed: {error}", file=sys.stderr)
        raise
