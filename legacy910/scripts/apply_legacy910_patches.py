"""Apply MiniMax-H3 legacy Ascend 910 patches onto a checked-out SGLang tree."""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

# H3_SGLANG_DIR: the checkout of the patched SGLang fork (the "vendor" tree).
# H3_PATCH_ROOT: this repo's legacy910 directory (defaults to it).
VENDOR = Path(os.environ.get("H3_SGLANG_DIR", "/opt/h3/src/minimax-h3-legacy-ascend910/vendor/sglang"))
PATCH_ROOT = Path(os.environ.get("H3_PATCH_ROOT", str(Path(__file__).resolve().parent.parent)))


def _copy_adapters() -> None:
    src_profile = PATCH_ROOT / "python/sglang/multimodal_gen/runtime/platforms/ascend_profile.py"
    src_attn = PATCH_ROOT / "python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_910_exact.py"
    src_attn_k1 = PATCH_ROOT / "python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_910_k1.py"
    src_tracker = PATCH_ROOT / "python/sglang/multimodal_gen/runtime/distributed/rank_work_tracker.py"
    src_numa = PATCH_ROOT / "python/sglang/multimodal_gen/runtime/distributed/numa_affinity.py"
    src_failure = PATCH_ROOT / "python/sglang/multimodal_gen/runtime/distributed/failure_protocol.py"
    src_manifest_loader = PATCH_ROOT / "python/sglang/multimodal_gen/runtime/loader/h3_tp8_manifest.py"
    dst_profile = VENDOR / "python/sglang/multimodal_gen/runtime/platforms/ascend_profile.py"
    dst_attn = VENDOR / "python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_910_exact.py"
    dst_attn_k1 = VENDOR / "python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_910_k1.py"
    dst_tracker = VENDOR / "python/sglang/multimodal_gen/runtime/distributed/rank_work_tracker.py"
    dst_numa = VENDOR / "python/sglang/multimodal_gen/runtime/distributed/numa_affinity.py"
    dst_failure = VENDOR / "python/sglang/multimodal_gen/runtime/distributed/failure_protocol.py"
    dst_manifest_loader = VENDOR / "python/sglang/multimodal_gen/runtime/loader/h3_tp8_manifest.py"
    dst_profile.parent.mkdir(parents=True, exist_ok=True)
    dst_attn.parent.mkdir(parents=True, exist_ok=True)
    dst_tracker.parent.mkdir(parents=True, exist_ok=True)
    dst_manifest_loader.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_profile, dst_profile)
    shutil.copyfile(src_attn, dst_attn)
    shutil.copyfile(src_attn_k1, dst_attn_k1)
    shutil.copyfile(src_tracker, dst_tracker)
    shutil.copyfile(src_numa, dst_numa)
    shutil.copyfile(src_failure, dst_failure)
    shutil.copyfile(src_manifest_loader, dst_manifest_loader)
    print("copied adapters")


def _find_enum_file() -> Path | None:
    for path in VENDOR.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "class AttentionBackendEnum" in text:
            return path
    return None


def _patch_enum(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if "ASCEND_910_EXACT" in text:
        print("enum already present", path)
        return
    patched, count = re.subn(
        r"(class AttentionBackendEnum\b.*?(?:\n    \w+ = enum\.auto\(\))+)",
        r"\1\n    ASCEND_910_EXACT = enum.auto()",
        text,
        count=1,
        flags=re.S,
    )
    if count != 1:
        raise SystemExit(f"failed to patch AttentionBackendEnum in {path}")
    path.write_text(patched, encoding="utf-8")
    print("patched enum", path)


def _patch_npu_selector() -> None:
    npu = None
    for path in VENDOR.rglob("npu.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "AttentionBackendEnum" in text or "selected_backend" in text:
            npu = path
            break
    print("npu_file", npu)
    if npu is None:
        raise SystemExit("npu.py backend selector not found")
    text = npu.read_text(encoding="utf-8")
    if "ASCEND_910_EXACT" in text:
        print("npu selector already present")
        return
    insert = '''
        if selected_backend == AttentionBackendEnum.ASCEND_910_EXACT:
            from sglang.multimodal_gen.runtime.platforms.ascend_profile import legacy_910_enabled
            if not legacy_910_enabled():
                raise RuntimeError("ascend_910_exact requires SGLANG_ASCEND_PROFILE=legacy_910_d801")
            return (
                "sglang.multimodal_gen.runtime.layers.attention.backends."
                "ascend_910_exact.Ascend910ExactBackend"
            )
'''
    if "if selected_backend ==" not in text:
        raise SystemExit(f"no selected_backend branch in {npu}")
    text = text.replace("if selected_backend ==", insert + "\n        if selected_backend ==", 1)
    npu.write_text(text, encoding="utf-8")
    print("patched npu selector", npu)


def _patch_h3_precision() -> None:
    cfg = None
    for path in VENDOR.rglob("minimax_h3.py"):
        if "pipeline_configs" in path.as_posix():
            cfg = path
            break
    print("cfg_file", cfg)
    if cfg is None:
        raise SystemExit("minimax_h3 pipeline config not found")
    text = cfg.read_text(encoding="utf-8")
    if "legacy_910_enabled" not in text:
        import_line = (
            "from sglang.multimodal_gen.runtime.platforms.ascend_profile import (\n"
            "    h3_runtime_dtype,\n"
            "    h3_runtime_dtype_name,\n"
            "    legacy_910_enabled,\n"
            ")\n"
        )
        if "import torch" in text:
            text = text.replace("import torch", "import torch\n" + import_line, 1)
        else:
            text = import_line + text
        text = text.replace("torch.bfloat16", "h3_runtime_dtype()")
        text = text.replace('"bf16"', "h3_runtime_dtype_name()")
        text = text.replace("'bf16'", "h3_runtime_dtype_name()")
        cfg.write_text(text, encoding="utf-8")
        print("patched minimax_h3 config")
    else:
        print("cfg already patched")


def _patch_h3_model_dtype() -> None:
    model = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not model.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {model}")
    text = model.read_text(encoding="utf-8")
    if "h3_runtime_dtype" not in text:
        marker = "from sglang.multimodal_gen.runtime.platforms import (\n"
        if marker not in text:
            raise SystemExit("MiniMax H3 platform import marker not found")
        text = text.replace(
            marker,
            "from sglang.multimodal_gen.runtime.platforms.ascend_profile import (\n"
            "    h3_runtime_dtype,\n"
            ")\n" + marker,
            1,
        )
    text, count = re.subn(
        r"_BF16_DTYPE = torch\.bfloat16",
        "_BF16_DTYPE = h3_runtime_dtype()",
        text,
        count=1,
    )
    if count not in (0, 1):
        raise SystemExit("unexpected MiniMax H3 dtype replacement count")
    model.write_text(text, encoding="utf-8")
    print("patched MiniMax H3 model dtype", model)


def _patch_rank_work_evidence() -> None:
    executor = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/executors/"
        "parallel_executor.py"
    )
    text_encoder = VENDOR / "python/sglang/multimodal_gen/runtime/models/encoders/qwen3vl.py"
    dit = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    communication = VENDOR / "python/sglang/multimodal_gen/runtime/distributed/communication_op.py"
    vae = VENDOR / "python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/klvae.py"
    attention = VENDOR / "python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_910_exact.py"
    for path in (executor, text_encoder, dit, communication, vae, attention):
        if not path.is_file():
            raise SystemExit(f"rank evidence hook target not found: {path}")

    def add_import(path: Path, marker: str) -> None:
        text = path.read_text(encoding="utf-8")
        if "get_rank_work_tracker" not in text:
            if marker not in text:
                raise SystemExit(f"rank tracker import marker not found: {path}")
            text = text.replace(
                marker,
                "from sglang.multimodal_gen.runtime.distributed.rank_work_tracker import (\n"
                "    get_rank_work_tracker,\n"
                ")\n" + marker,
                1,
            )
            path.write_text(text, encoding="utf-8")

    add_import(executor, "from sglang.multimodal_gen.runtime.distributed.parallel_state import (\n")
    text = executor.read_text(encoding="utf-8")
    old = """        use_nvtx = self._should_use_stage_nvtx(batch, server_args)\n\n        with self._component_residency_request(stages, batch, server_args):\n"""
    new = """        use_nvtx = self._should_use_stage_nvtx(batch, server_args)\n        tracker = get_rank_work_tracker()\n        if tracker.enabled() and isinstance(batch, list):\n            raise RuntimeError(\n                "H3 full-world participation proof requires batching_max_size=1"\n            )\n        tracker.begin_request(getattr(batch, "request_id", None))\n\n        with self._component_residency_request(stages, batch, server_args):\n"""
    if old in text:
        text = text.replace(old, new, 1)
        old_return = """                    torch.distributed.barrier()\n        return batch\n"""
        new_return = """                    torch.distributed.barrier()\n        tracker.finish_request(success=True)\n        return batch\n"""
        if old_return not in text:
            raise SystemExit("parallel executor return marker not found")
        text = text.replace(old_return, new_return, 1)
        executor.write_text(text, encoding="utf-8")

    add_import(text_encoder, "from sglang.multimodal_gen.runtime.distributed import (\n")
    text = text_encoder.read_text(encoding="utf-8")
    old = """        for layer_idx, decoder_layer in enumerate(self.layers):\n            hidden_states = decoder_layer(\n"""
    new = """        for layer_idx, decoder_layer in enumerate(self.layers):\n            get_rank_work_tracker().text_encoder_layer()\n            hidden_states = decoder_layer(\n"""
    if old in text:
        text_encoder.write_text(text.replace(old, new, 1), encoding="utf-8")

    add_import(dit, "from sglang.multimodal_gen.runtime.platforms import (\n")
    text = dit.read_text(encoding="utf-8")
    old = """        for index, block in enumerate(self.blocks):\n            hidden = block(\n"""
    new = """        for index, block in enumerate(self.blocks):\n            get_rank_work_tracker().dit_block()\n            hidden = block(\n"""
    if old in text:
        dit.write_text(text.replace(old, new, 1), encoding="utf-8")

    add_import(communication, "from sglang.multimodal_gen.runtime.distributed.parallel_state import (\n")
    text = communication.read_text(encoding="utf-8")
    replacements = {
        """    tp_group = tp_group or get_tp_group()\n    return tp_group.all_reduce(input_)\n""": """    tp_group = tp_group or get_tp_group()\n    get_rank_work_tracker().collective(input_)\n    return tp_group.all_reduce(input_)\n""",
        """    tp_group = tp_group or get_tp_group()\n    return tp_group.all_gather(input_, dim)\n""": """    tp_group = tp_group or get_tp_group()\n    get_rank_work_tracker().collective(input_)\n    return tp_group.all_gather(input_, dim)\n""",
        """    return get_sp_group().all_to_all_4D(input_, scatter_dim, gather_dim)\n""": """    get_rank_work_tracker().collective(input_)\n    return get_sp_group().all_to_all_4D(input_, scatter_dim, gather_dim)\n""",
        """    return get_sp_group().all_gather(input_, dim)\n""": """    get_rank_work_tracker().collective(input_)\n    return get_sp_group().all_gather(input_, dim)\n""",
        """    return get_sp_group().all_reduce(input_)\n""": """    get_rank_work_tracker().collective(input_)\n    return get_sp_group().all_reduce(input_)\n""",
    }
    for old, new in replacements.items():
        if old in text:
            text = text.replace(old, new, 1)
    communication.write_text(text, encoding="utf-8")

    add_import(vae, "from sglang.multimodal_gen.runtime.distributed")
    text = vae.read_text(encoding="utf-8")
    initial_state = """    def tiled_decode(self, z):\n        if self.parallel_tiling:  # Fast online decoding for large videos\n            tile_rank, tile_world_size = get_tile_parallel_state()\n        else:\n            tile_rank, tile_world_size = 0, 1\n\n"""
    guarded_state = """    def tiled_decode(self, z):\n        if self.parallel_tiling:  # Fast online decoding for large videos\n            tile_rank, tile_world_size = get_tile_parallel_state()\n        else:\n            tile_rank, tile_world_size = 0, 1\n        if get_rank_work_tracker().enabled() and tile_world_size != 8:\n            raise RuntimeError(\n                "H3 tile8 evidence requires video VAE decode group size 8, "\n                f"got {tile_world_size}"\n            )\n\n"""
    if initial_state in text:
        text = text.replace(initial_state, guarded_state, 1)
    old = """        decoded_tasks = self._run_tile_tasks(\n            z_tiles, local_tile_indices, self.decode, stack_tiling\n        )\n"""
    new = """        if get_rank_work_tracker().enabled() and not local_tile_indices:\n            raise RuntimeError("H3 tile8 evidence requires at least one VAE tile per rank")\n        local_pixels = sum(\n            z_tiles[index].shape[-2] * z_tiles[index].shape[-1]\n            for index in local_tile_indices\n        ) * self.vae_ratio * self.vae_ratio\n        get_rank_work_tracker().vae_tiles(len(local_tile_indices), local_pixels)\n        decoded_tasks = self._run_tile_tasks(\n            z_tiles, local_tile_indices, self.decode, stack_tiling\n        )\n"""
    if old in text:
        vae.write_text(text.replace(old, new, 1), encoding="utf-8")

    add_import(attention, "from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum\n")
    text = attention.read_text(encoding="utf-8")
    old = """        output = torch.zeros_like(query)\n        skip_h3_padding = os.getenv("H3_910_SKIP_PADDING_SUFFIX", "1") == "1"\n"""
    new = """        output = torch.zeros_like(query)\n        get_rank_work_tracker().packed_attention(query.shape[0])\n        skip_h3_padding = os.getenv("H3_910_SKIP_PADDING_SUFFIX", "1") == "1"\n"""
    if old in text:
        attention.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("patched request-scoped rank work evidence")


def _patch_fail_closed_executor() -> None:
    """Add stage-boundary failure agreement before later HCCL collectives."""
    executor = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/executors/"
        "parallel_executor.py"
    )
    if not executor.is_file():
        raise SystemExit(f"parallel executor not found: {executor}")
    text = executor.read_text(encoding="utf-8")
    import_marker = "from sglang.multimodal_gen.runtime.distributed.rank_work_tracker import (\n"
    failure_import = (
        "from sglang.multimodal_gen.runtime.distributed.failure_protocol import "
        "FailureProtocol\n"
    )
    if "FailureProtocol" not in text:
        if import_marker not in text:
            raise SystemExit("parallel executor failure-protocol import marker not found")
        text = text.replace(import_marker, failure_import + import_marker, 1)
    if "import os\n" not in text:
        text = text.replace("from typing import Any, Callable, List\n", "import os\nfrom typing import Any, Callable, List\n", 1)
    old = '''        tracker.begin_request(getattr(batch, "request_id", None))

        with self._component_residency_request(stages, batch, server_args):
            # TODO: decide when to gather on main when CFG_PARALLEL -> MAIN_RANK_ONLY
            for stage_index, stage in enumerate(stages):
                paradigm = stage.parallelism_type
'''
    new = '''        request_id = getattr(batch, "request_id", None) or "unknown-request"
        tracker.begin_request(request_id)
        failure = FailureProtocol(request_id) if tracker.enabled() else None

        with self._component_residency_request(stages, batch, server_args):
            # TODO: decide when to gather on main when CFG_PARALLEL -> MAIN_RANK_ONLY
            for stage_index, stage in enumerate(stages):
                stage_name = f"{stage_index}:{type(stage).__name__}"
                if failure is not None:
                    failure.checkpoint(stage_name)
                paradigm = stage.parallelism_type
'''
    if old in text:
        text = text.replace(old, new, 1)
    elif "failure.checkpoint(stage_name)" not in text:
        raise SystemExit("parallel executor stage-boundary marker not found")
    helper_marker = "    def _execute_stages(\n"
    helper = '''    def _run_fail_closed_replicated_stage(
        self,
        *,
        stage: PipelineStage,
        stage_index: int,
        stage_name: str,
        batch: Any,
        server_args: ServerArgs,
        run_stage: Callable,
        use_nvtx: bool,
        tracker,
        failure: FailureProtocol | None,
    ) -> Any:
        """Execute one H3 all-rank stage and agree before any later stage.

        The legacy H3 evidence mode permits only replicated stages.  A rank that
        raises records its local diagnosis, then joins the same HCCL MAX flag
        that healthy ranks reach at the next stage boundary.  It must not
        re-raise locally first: doing so would strand the other seven ranks in
        a later collective.
        """
        try:
            inject_stage = os.getenv("H3_FAILURE_INJECT_STAGE", "")
            inject_rank = int(os.getenv("H3_FAILURE_INJECT_RANK", "-1"))
            if inject_stage == stage_name and torch.distributed.get_rank() == inject_rank:
                raise RuntimeError(f"injected executor-stage failure at {stage_name}")
            tracker.stage_begin(stage_name)
            result = self._run_stage_with_executor_hooks(
                stage,
                stage_index,
                batch,
                server_args,
                run_stage,
                use_nvtx,
            )
            tracker.stage_end(stage_name)
            if failure is not None:
                # This is also the rendezvous for a peer that failed inside
                # the final replicated stage.  Waiting only at the next stage
                # strands healthy ranks when there is no next stage.
                failure.checkpoint(f"{stage_name}:complete")
            return result
        except Exception as error:
            tracker.stage_end(stage_name)
            if failure is None:
                tracker.abort_request(error)
                raise
            failure.record_exception(stage_name, error)
            tracker.abort_request(error)
            # Healthy ranks run the next loop's checkpoint.  This rank runs
            # the same all-reduce here; stage labels are diagnostics only.
            failure.checkpoint(f"{stage_name}:exception")
            raise AssertionError("failure checkpoint must raise")

'''
    if "def _run_fail_closed_replicated_stage(" not in text:
        if helper_marker not in text:
            raise SystemExit("parallel executor helper insertion marker not found")
        text = text.replace(helper_marker, helper + helper_marker, 1)

    terminal_old = '''            tracker.stage_end(stage_name)
            return result
'''
    terminal_new = '''            tracker.stage_end(stage_name)
            if failure is not None:
                # This is also the rendezvous for a peer that failed inside
                # the final replicated stage.  Waiting only at the next stage
                # strands healthy ranks when there is no next stage.
                failure.checkpoint(f"{stage_name}:complete")
            return result
'''
    if 'failure.checkpoint(f"{stage_name}:complete")' not in text:
        if text.count(terminal_old) != 1:
            raise SystemExit("parallel executor terminal rendezvous marker not found")
        text = text.replace(terminal_old, terminal_new, 1)

    replicated_old = '''                elif paradigm == StageParallelismType.REPLICATED:
                    batch = self._run_stage_with_executor_hooks(
                        stage,
                        stage_index,
                        batch,
                        server_args,
                        run_stage,
                        use_nvtx,
                    )
'''
    replicated_new = '''                elif paradigm == StageParallelismType.REPLICATED:
                    batch = self._run_fail_closed_replicated_stage(
                        stage=stage,
                        stage_index=stage_index,
                        stage_name=stage_name,
                        batch=batch,
                        server_args=server_args,
                        run_stage=run_stage,
                        use_nvtx=use_nvtx,
                        tracker=tracker,
                        failure=failure,
                    )
'''
    if replicated_old in text:
        text = text.replace(replicated_old, replicated_new, 1)
    elif "self._run_fail_closed_replicated_stage(" not in text:
        raise SystemExit("parallel executor replicated-stage marker not found")

    guard_marker = "                paradigm = stage.parallelism_type\n\n                if paradigm == StageParallelismType.MAIN_RANK_ONLY:\n"
    guard = '''                paradigm = stage.parallelism_type
                if failure is not None and paradigm != StageParallelismType.REPLICATED:
                    error = RuntimeError(
                        "legacy d801 H3 fail-closed execution requires every "
                        f"stage to be REPLICATED, got {paradigm} at {stage_name}"
                    )
                    failure.record_exception(stage_name, error)
                    tracker.abort_request(error)
                    failure.checkpoint(f"{stage_name}:unsupported-parallelism")
                    raise AssertionError("failure checkpoint must raise")

                if paradigm == StageParallelismType.MAIN_RANK_ONLY:
'''
    if guard_marker in text:
        text = text.replace(guard_marker, guard, 1)
    elif "legacy d801 H3 fail-closed execution requires every" not in text:
        raise SystemExit("parallel executor stage parallelism guard marker not found")

    executor.write_text(text, encoding="utf-8")
    print("patched fail-closed external torchrun stage agreement and exception capture")


def _normalize_rank_work_evidence() -> None:
    """Collapse stale duplicated hooks from pre-idempotent patch applications."""
    communication = VENDOR / "python/sglang/multimodal_gen/runtime/distributed/communication_op.py"
    vae = VENDOR / "python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/klvae.py"
    for path in (communication, vae):
        if not path.is_file():
            raise SystemExit(f"rank evidence normalization target not found: {path}")

    text = communication.read_text(encoding="utf-8")
    collective_functions = (
        "tensor_model_parallel_all_reduce",
        "tensor_model_parallel_all_gather",
        "sequence_model_parallel_all_to_all_4D",
        "sequence_model_parallel_all_gather",
        "sequence_model_parallel_all_reduce",
    )
    collective_pattern = re.compile(
        rf"(?ms)^def ({'|'.join(collective_functions)})\(.*?(?=^def |\Z)"
    )

    def normalize_collective(match: re.Match[str]) -> str:
        block = match.group(0)
        block = block.replace("    get_rank_work_tracker().collective(input_)\n", "")
        return block.replace(
            "    return ",
            "    get_rank_work_tracker().collective(input_)\n    return ",
            1,
        )

    text, collective_blocks = collective_pattern.subn(normalize_collective, text)
    communication.write_text(text, encoding="utf-8")

    text = vae.read_text(encoding="utf-8")
    vae_hook = """        if get_rank_work_tracker().enabled() and not local_tile_indices:
            raise RuntimeError("H3 tile8 evidence requires at least one VAE tile per rank")
        local_pixels = sum(
            z_tiles[index].shape[-2] * z_tiles[index].shape[-1]
            for index in local_tile_indices
        ) * self.vae_ratio * self.vae_ratio
        get_rank_work_tracker().vae_tiles(len(local_tile_indices), local_pixels)
"""
    text, vae_duplicates = re.subn(
        rf"(?:{re.escape(vae_hook)}){{2,}}",
        vae_hook,
        text,
    )
    vae.write_text(text, encoding="utf-8")
    print(
        "normalized rank work evidence hooks",
        {"collective_blocks": collective_blocks, "vae_blocks": vae_duplicates},
    )


def _patch_h3_import_cycle() -> None:
    config = VENDOR / "python/sglang/multimodal_gen/configs/pipeline_configs/minimax_h3.py"
    if not config.is_file():
        raise SystemExit(f"MiniMax H3 pipeline config not found: {config}")
    text = config.read_text(encoding="utf-8")
    selector_import = (
        "from sglang.multimodal_gen.runtime.layers.attention.selector import get_attn_backend\n"
    )
    if selector_import in text:
        text = text.replace(selector_import, "", 1)
    call = """        get_attn_backend(\n            self.dit_config.arch_config.attention_head_dim,\n"""
    if call in text and "from sglang.multimodal_gen.runtime.layers.attention.selector import get_attn_backend\n        get_attn_backend(" not in text:
        text = text.replace(
            call,
            """        from sglang.multimodal_gen.runtime.layers.attention.selector import (\n            get_attn_backend,\n        )\n\n        get_attn_backend(\n            self.dit_config.arch_config.attention_head_dim,\n""",
            1,
        )
    config.write_text(text, encoding="utf-8")
    print("patched MiniMax H3 lazy attention selector import", config)


def _patch_prepare_server_args() -> None:
    """Make the programmatic parser honor its argv rather than this process argv."""
    server_args = VENDOR / "python/sglang/multimodal_gen/runtime/server_args/server_args.py"
    if not server_args.is_file():
        raise SystemExit(f"server args implementation not found: {server_args}")
    text = server_args.read_text(encoding="utf-8")
    old = """    raw_args, unknown_args = parser.parse_known_args(argv)
    server_args = ServerArgs.from_cli_args(raw_args, unknown_args)
"""
    new = """    raw_args, unknown_args = parser.parse_known_args(argv)
    raw_args._sglang_explicit_arg_names = {
        token.split("=", 1)[0].replace("-", "_").lstrip("_")
        for token in argv
        if token.startswith("--")
    }
    server_args = ServerArgs.from_cli_args(raw_args, unknown_args)
"""
    if old in text:
        text = text.replace(old, new, 1)
    elif "raw_args._sglang_explicit_arg_names" not in text:
        raise SystemExit("prepare_server_args parser marker not found")
    server_args.write_text(text, encoding="utf-8")
    print("patched programmatic server args explicit argv tracking", server_args)


def _patch_h3_warmup_duration_source(text: str) -> str:
    patched_value = '"duration_seconds": float(server_args.warmup_duration_seconds),'
    if patched_value in text:
        return text
    marker = '"duration_seconds": 5.0,'
    if text.count(marker) != 1:
        raise RuntimeError(
            "expected exactly one MiniMax H3 synthetic warmup duration marker"
        )
    return text.replace(marker, patched_value, 1)


def _patch_h3_fl2va_warmup_profile_source(text: str) -> str:
    """Add an opt-in, real-shape FL2VA server-warmup profile.

    The upstream synthetic H3 warmup lowers the FL2VA partition to T2VA and
    therefore does not initialize keyframe encoding or the first/last packed
    layout.  Keep that behavior as the default and require explicit, readable
    assets before the production-shaped profile can be selected.
    """

    profile_marker = 'warmup_profile = os.environ.get("H3_WARMUP_PROFILE", "synthetic")'
    force_marker = 'req.extra.pop("h3_force_synthetic_warmup", False)'
    if force_marker in text:
        required = (
            '"H3_WARMUP_CONTEXT_IR_PATH"',
            '"H3_WARMUP_FIRST_FRAME_PATH"',
            '"H3_WARMUP_LAST_FRAME_PATH"',
            '"aspect_ratio": warmup_aspect_ratio,',
            'req.extra["h3_warmup_profile"] = warmup_profile',
            force_marker,
        )
        if not all(item in text for item in required):
            raise RuntimeError("partial MiniMax H3 FL2VA warmup profile patch")
        return text

    if profile_marker in text:
        if text.count(profile_marker) != 1:
            raise RuntimeError("MiniMax H3 warmup profile marker is ambiguous")
        text = text.replace(
            profile_marker,
            '''force_synthetic_warmup = bool(
            req.extra.pop("h3_force_synthetic_warmup", False)
        )
        warmup_profile = (
            "synthetic"
            if force_synthetic_warmup
            else os.environ.get("H3_WARMUP_PROFILE", "synthetic")
        )''',
            1,
        )
        required = (
            '"H3_WARMUP_CONTEXT_IR_PATH"',
            '"H3_WARMUP_FIRST_FRAME_PATH"',
            '"H3_WARMUP_LAST_FRAME_PATH"',
            '"aspect_ratio": warmup_aspect_ratio,',
            'req.extra["h3_warmup_profile"] = warmup_profile',
            force_marker,
        )
        if not all(item in text for item in required):
            raise RuntimeError("partial MiniMax H3 FL2VA warmup profile patch")
        return text

    import_marker = "import os\n"
    if text.count(import_marker) != 1:
        raise RuntimeError("expected exactly one MiniMax H3 os import marker")
    text = text.replace(import_marker, "import os\nfrom pathlib import Path\n", 1)

    old_partition = '''        if selected_partition == "ref2va":
            image_path = req.image_path
            if isinstance(image_path, list):
                if not image_path:
                    raise ValueError(
                        "MiniMax H3 Ref2VA synthetic warmup requires an image"
                    )
                image_path = image_path[0]
            if not isinstance(image_path, str) or not image_path:
                raise ValueError("MiniMax H3 Ref2VA synthetic warmup requires an image")
            task = "ref2va"
            conditions = [
                {
                    "type": "image",
                    "uri": image_path,
                    "role": "reference",
                }
            ]
        else:
            task = "t2va"
            conditions = []
'''
    new_partition = '''        force_synthetic_warmup = bool(
            req.extra.pop("h3_force_synthetic_warmup", False)
        )
        warmup_profile = (
            "synthetic"
            if force_synthetic_warmup
            else os.environ.get("H3_WARMUP_PROFILE", "synthetic")
        )
        warmup_profile = warmup_profile.strip().lower()
        if warmup_profile not in {"synthetic", "fl2va_context_ir"}:
            raise ValueError(
                "H3_WARMUP_PROFILE must be synthetic or fl2va_context_ir"
            )

        if warmup_profile == "fl2va_context_ir":
            if selected_partition != "fl2va":
                raise ValueError(
                    "fl2va_context_ir warmup requires the fl2va model partition"
                )

            def _required_warmup_file(env_name: str) -> Path:
                value = os.environ.get(env_name, "").strip()
                if not value:
                    raise ValueError(f"{env_name} is required for FL2VA warmup")
                path = Path(value).expanduser().resolve()
                if not path.is_file():
                    raise ValueError(f"{env_name} is not a readable file: {path}")
                return path

            prompt_path = _required_warmup_file("H3_WARMUP_CONTEXT_IR_PATH")
            first_path = _required_warmup_file("H3_WARMUP_FIRST_FRAME_PATH")
            last_path = _required_warmup_file("H3_WARMUP_LAST_FRAME_PATH")
            prompt = prompt_path.read_text(encoding="utf-8").strip()
            if not prompt:
                raise ValueError("H3 FL2VA warmup Context-IR must not be empty")
            req.prompt = prompt
            task = "fl2va"
            conditions = [
                {
                    "type": "image",
                    "uri": first_path.as_uri(),
                    "role": "keyframe",
                    "frame_index": 0,
                },
                {
                    "type": "image",
                    "uri": last_path.as_uri(),
                    "role": "keyframe",
                    "frame_index": -1,
                },
            ]
            req.extra["h3_warmup_profile"] = warmup_profile
        elif selected_partition == "ref2va":
            image_path = req.image_path
            if isinstance(image_path, list):
                if not image_path:
                    raise ValueError(
                        "MiniMax H3 Ref2VA synthetic warmup requires an image"
                    )
                image_path = image_path[0]
            if not isinstance(image_path, str) or not image_path:
                raise ValueError("MiniMax H3 Ref2VA synthetic warmup requires an image")
            task = "ref2va"
            conditions = [
                {
                    "type": "image",
                    "uri": image_path,
                    "role": "reference",
                }
            ]
        else:
            task = "t2va"
            conditions = []

        warmup_aspect_ratio = (
            "9:16"
            if warmup_profile == "fl2va_context_ir" and req.height > req.width
            else "16:9"
        )
'''
    if text.count(old_partition) != 1:
        raise RuntimeError(
            "expected exactly one MiniMax H3 synthetic warmup partition marker"
        )
    text = text.replace(old_partition, new_partition, 1)
    aspect_marker = '"aspect_ratio": "16:9",'
    if text.count(aspect_marker) != 1:
        raise RuntimeError(
            "expected exactly one MiniMax H3 synthetic warmup aspect marker"
        )
    return text.replace(
        aspect_marker,
        '"aspect_ratio": warmup_aspect_ratio,',
        1,
    )


def _patch_h3_two_phase_warmup_builder_source(text: str) -> str:
    """Prime base DiT operators before a memory-heavy FL2VA shape warmup."""

    marker = 'req.extra["h3_force_synthetic_warmup"] = True'
    if marker in text:
        required = (
            "from copy import copy, deepcopy",
            'os.environ.get("H3_WARMUP_PROFILE", "synthetic")',
            "for profile_req in profile_reqs:",
        )
        if not all(item in text for item in required):
            raise RuntimeError("partial MiniMax H3 two-phase warmup builder patch")
        return text

    import_marker = "from copy import copy\n"
    if text.count(import_marker) != 1:
        raise RuntimeError("expected MiniMax H3 warmup builder copy import marker")
    text = text.replace(
        import_marker,
        "import os\nfrom copy import copy, deepcopy\n",
        1,
    )

    old = '''            req.sampling_params.prepare_synthetic_warmup_request_for_queue(
                req, server_args
            )
            if return_warmup_result:
                req.extra["return_warmup_result"] = True
            if server_based_warmup:
                req.extra["server_based_warmup"] = True
            warmup_reqs.append(req)
'''
    new = '''            profile_reqs = [req]
            if (
                server_based_warmup
                and os.environ.get("H3_WARMUP_PROFILE", "synthetic")
                .strip()
                .lower()
                == "fl2va_context_ir"
            ):
                synthetic_req = deepcopy(req)
                synthetic_req.extra["h3_force_synthetic_warmup"] = True
                profile_reqs.insert(0, synthetic_req)

            for profile_req in profile_reqs:
                profile_req.sampling_params.prepare_synthetic_warmup_request_for_queue(
                    profile_req, server_args
                )
                if return_warmup_result:
                    profile_req.extra["return_warmup_result"] = True
                if server_based_warmup:
                    profile_req.extra["server_based_warmup"] = True
                warmup_reqs.append(profile_req)
'''
    if text.count(old) != 1:
        raise RuntimeError(
            "expected exactly one MiniMax H3 warmup builder append marker"
        )
    return text.replace(old, new, 1)


def _patch_h3_two_phase_warmup_builder() -> None:
    builder = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/warmup_request_builder.py"
    )
    if not builder.is_file():
        raise SystemExit(f"warmup request builder not found: {builder}")
    text = builder.read_text(encoding="utf-8")
    patched = _patch_h3_two_phase_warmup_builder_source(text)
    if patched == text:
        print("MiniMax H3 two-phase warmup builder already patched", builder)
        return
    builder.write_text(patched, encoding="utf-8")
    print("patched MiniMax H3 two-phase warmup builder", builder)


def _patch_h3_warmup_duration() -> None:
    sample = (
        VENDOR
        / "python/sglang/multimodal_gen/configs/sample/minimax_h3.py"
    )
    if not sample.is_file():
        raise SystemExit(f"MiniMax H3 sampling params not found: {sample}")
    text = sample.read_text(encoding="utf-8")
    patched = _patch_h3_warmup_duration_source(text)
    patched = _patch_h3_fl2va_warmup_profile_source(patched)
    if patched == text:
        print("MiniMax H3 warmup profile already patched", sample)
        return
    sample.write_text(patched, encoding="utf-8")
    print("patched MiniMax H3 warmup duration/profile", sample)


def _patch_registry_pipeline_cycle() -> None:
    """Break the registry -> pipelines_core package-initialization import cycle."""
    package_init = VENDOR / "python/sglang/multimodal_gen/runtime/pipelines_core/__init__.py"
    if not package_init.is_file():
        raise SystemExit(f"pipelines_core package init not found: {package_init}")
    text = package_init.read_text(encoding="utf-8")
    top_level_import = "from sglang.multimodal_gen.registry import get_model_info\n"
    if top_level_import in text:
        text = text.replace(top_level_import, "", 1)
    call = """        model_info = get_model_info(
            model_path,
"""
    local_import = """        from sglang.multimodal_gen.registry import get_model_info

        model_info = get_model_info(
            model_path,
"""
    if call in text:
        text = text.replace(call, local_import, 1)
    elif local_import not in text:
        raise SystemExit("pipelines_core get_model_info call marker not found")
    package_init.write_text(text, encoding="utf-8")
    print("patched registry/pipelines_core lazy get_model_info import", package_init)


def _patch_h3_full_world_guard() -> None:
    config = VENDOR / "python/sglang/multimodal_gen/configs/pipeline_configs/minimax_h3.py"
    if not config.is_file():
        raise SystemExit(f"MiniMax H3 pipeline config not found: {config}")
    text = config.read_text(encoding="utf-8")
    marker = """        # Reject known-inexact VAE modes before any large component download.\n        self.vae_config.resolved_parallel_decode_mode()\n"""
    guard = """        # Reject known-inexact VAE modes before any large component download.\n        self.vae_config.resolved_parallel_decode_mode()\n        if os.getenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "0") == "1":\n            topology = {\n                "num_gpus": server_args.num_gpus,\n                "dp_size": server_args.dp_size,\n                "tp_size": server_args.tp_size,\n                "sp_degree": server_args.sp_degree,\n                "ulysses_degree": server_args.ulysses_degree,\n                "ring_degree": server_args.ring_degree,\n                "cfg_parallel": server_args.enable_cfg_parallel,\n                "encoder_parallel": server_args.encoder_parallel,\n            }\n            expected = {\n                "num_gpus": 8, "dp_size": 1, "tp_size": 8,\n                "sp_degree": 1, "ulysses_degree": 1, "ring_degree": 1,\n                "cfg_parallel": False, "encoder_parallel": "fold",\n            }\n            mismatches = {\n                key: (topology[key], expected[key])\n                for key in expected\n                if topology[key] != expected[key]\n            }\n            if mismatches:\n                raise ValueError(\n                    "H3 full-world participation requires DP1/TP8/SP1, "\n                    "CFG disabled, and encoder-parallel=fold; "\n                    f"mismatches: {mismatches}"\n                )\n"""
    if "H3_REQUIRE_ALL_RANKS_ACTIVE" not in text:
        if marker not in text:
            raise SystemExit("MiniMax H3 validation guard marker not found")
        text = text.replace(marker, guard, 1)
        config.write_text(text, encoding="utf-8")
    print("patched MiniMax H3 full-world topology guard", config)


def _patch_h3_qwen3vl_fp16_bridge() -> None:
    """Route H3 Qwen3-VL visual inputs and DiT bridge through FP16 on d801."""
    encoder = VENDOR / "python/sglang/multimodal_gen/runtime/models/encoders/minimax_h3_qwen3vl.py"
    if not encoder.is_file():
        raise SystemExit(f"MiniMax H3 Qwen3-VL encoder not found: {encoder}")
    text = encoder.read_text(encoding="utf-8")
    import_line = (
        "from sglang.multimodal_gen.runtime.platforms.ascend_profile import "
        "h3_runtime_dtype\n"
    )
    if "h3_runtime_dtype" not in text:
        marker = "import torch\n"
        if marker not in text:
            raise SystemExit("Qwen3-VL encoder torch import marker not found")
        text = text.replace(marker, marker + import_line, 1)
    replacements = {
        "pixel_values.to(self.device, torch.bfloat16)": "pixel_values.to(self.device, h3_runtime_dtype())",
        "self.device, torch.bfloat16\n            )": "self.device, h3_runtime_dtype()\n            )",
        ".last_hidden_state[0].to(torch.bfloat16)": ".last_hidden_state[0].to(h3_runtime_dtype())",
    }
    for old, new in replacements.items():
        if old in text:
            text = text.replace(old, new, 1)
    if "torch.bfloat16" in text:
        raise SystemExit("unpatched H3 Qwen3-VL BF16 bridge remains")
    encoder.write_text(text, encoding="utf-8")
    print("patched H3 Qwen3-VL FP16 visual and hidden-state bridge")


_H3_VAE_CONV_IMPORT_MARKER = (
    "import torch.nn as nn\n"
    "import torch.nn.functional as F\n"
)
_H3_VAE_CONV_OLD_PAD = '''        x = F.pad(
            x,
            (self.padding[2], self.padding[2], self.padding[1], self.padding[1], 0, 0),
            mode=self.pad_mode,
        )
'''
_H3_VAE_CONV_NEW_PAD = '''        spatial_padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            0,
            0,
        )
        x = _legacy910_nd_for_spatial_reflect_pad(
            x, spatial_padding, self.pad_mode
        )
        x = F.pad(x, spatial_padding, mode=self.pad_mode)
'''
_H3_VAE_CONV_ND_HELPER = r'''


def _legacy910_nd_for_spatial_reflect_pad(x, padding, mode):
    """Cast only legacy-d801 NPU spatial reflect input to ACL ND."""
    padding = tuple(padding)
    if not (
        os.getenv("SGLANG_ASCEND_PROFILE") == "legacy_910_d801"
        and getattr(getattr(x, "device", None), "type", None) == "npu"
        and mode == "reflect"
        and len(padding) == 6
        and padding[4:] == (0, 0)
        and any(padding[:4])
    ):
        return x

    try:
        from sglang.srt.hardware_backend.npu.utils import (
            NPUACLFormat,
            npu_format_cast,
        )
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            "legacy d801 spatial reflection padding requires the SGLang "
            "NPU ACL-format helper"
        ) from error

    before = (tuple(x.shape), x.dtype, x.device)
    converted = npu_format_cast(x, NPUACLFormat.ACL_FORMAT_ND)
    if converted is None:
        raise RuntimeError("legacy d801 ACL ND format cast returned None")
    after = (tuple(converted.shape), converted.dtype, converted.device)
    if after != before:
        raise RuntimeError(
            "legacy d801 ACL ND format cast changed tensor metadata: "
            f"before={before}, after={after}"
        )
    return converted
'''
_H3_VAE_CONV_SUPER_PAD_OLD = '''            padding_mode=padding_mode,
        )
        padding_mode = "constant" if padding_mode == "zeros" else padding_mode
'''
_H3_VAE_CONV_SUPER_PAD_NEW = '''            # BaseConv3d owns all non-zero spatial/temporal padding below.
            # Keeping reflect here makes torch.nn.Conv3d call reflection_pad3d
            # even for the zero-padding 1x1 shortcut path on legacy d801.
            padding_mode="zeros",
        )
        padding_mode = "constant" if padding_mode == "zeros" else padding_mode
'''


def _patch_h3_vae_conv_source(text: str) -> str:
    """Patch the exact BaseConv3d spatial reflect call, or fail closed."""
    helper_count = text.count("def _legacy910_nd_for_spatial_reflect_pad(")
    call_count = text.count("x = _legacy910_nd_for_spatial_reflect_pad(")
    if helper_count or call_count:
        if helper_count != 1 or call_count != 1:
            raise RuntimeError(
                "partial or duplicate legacy d801 reflection-pad patch: "
                f"helper_count={helper_count}, call_count={call_count}"
            )
        if "import os\n" not in text:
            raise RuntimeError("legacy d801 reflection-pad patch is missing import os")
        if _H3_VAE_CONV_OLD_PAD in text:
            raise RuntimeError("legacy d801 reflection-pad old call remains")
    else:
        if text.count(_H3_VAE_CONV_OLD_PAD) != 1:
            raise RuntimeError(
                "expected exactly one BaseConv3d spatial F.pad source marker"
            )
        if text.count(_H3_VAE_CONV_IMPORT_MARKER) != 1:
            raise RuntimeError("MiniMax H3 VAE conv import marker changed")
        if "import os\n" not in text:
            text = text.replace(
                _H3_VAE_CONV_IMPORT_MARKER,
                "import os\n" + _H3_VAE_CONV_IMPORT_MARKER,
                1,
            )
        text = text.replace(
            _H3_VAE_CONV_IMPORT_MARKER,
            _H3_VAE_CONV_IMPORT_MARKER + _H3_VAE_CONV_ND_HELPER,
            1,
        )
        text = text.replace(_H3_VAE_CONV_OLD_PAD, _H3_VAE_CONV_NEW_PAD, 1)

    if _H3_VAE_CONV_SUPER_PAD_NEW in text:
        if _H3_VAE_CONV_SUPER_PAD_OLD in text:
            raise RuntimeError("BaseConv3d torch padding_mode old call remains")
    else:
        if text.count(_H3_VAE_CONV_SUPER_PAD_OLD) != 1:
            raise RuntimeError(
                "expected exactly one BaseConv3d torch padding_mode source marker"
            )
        text = text.replace(
            _H3_VAE_CONV_SUPER_PAD_OLD,
            _H3_VAE_CONV_SUPER_PAD_NEW,
            1,
        )
    if (
        text.count("def _legacy910_nd_for_spatial_reflect_pad(") != 1
        or text.count("x = _legacy910_nd_for_spatial_reflect_pad(") != 1
        or _H3_VAE_CONV_OLD_PAD in text
        or _H3_VAE_CONV_SUPER_PAD_NEW not in text
    ):
        raise RuntimeError("legacy d801 reflection-pad patch verification failed")
    return text


_H3_VAE_CNN_IMPORT_OLD = "from .conv import BaseConv3d\n"
_H3_VAE_CNN_IMPORT_NEW = (
    "from .conv import BaseConv3d, _legacy910_nd_for_spatial_reflect_pad\n"
)
_H3_VAE_CNN_OLD_PAD = '''            pad = (0, 1, 0, 1, 0, 0)
            x = F.pad(x, pad, mode=self.pad_mode)
'''
_H3_VAE_CNN_NEW_PAD = '''            pad = (0, 1, 0, 1, 0, 0)
            x = _legacy910_nd_for_spatial_reflect_pad(x, pad, self.pad_mode)
            x = F.pad(x, pad, mode=self.pad_mode)
'''


def _patch_h3_vae_downsample_source(text: str) -> str:
    """Patch Downsample3D's direct spatial reflect pad, or fail closed."""
    call_count = text.count(
        "x = _legacy910_nd_for_spatial_reflect_pad(x, pad, self.pad_mode)"
    )
    if call_count:
        if call_count != 1:
            raise RuntimeError(
                "duplicate legacy d801 VAE downsample reflection-pad patch: "
                f"call_count={call_count}"
            )
        if _H3_VAE_CNN_IMPORT_NEW not in text:
            raise RuntimeError(
                "legacy d801 VAE downsample patch is missing helper import"
            )
        if _H3_VAE_CNN_OLD_PAD in text:
            raise RuntimeError("legacy d801 VAE downsample old call remains")
        return text

    if text.count(_H3_VAE_CNN_OLD_PAD) != 1:
        raise RuntimeError(
            "expected exactly one Downsample3D spatial F.pad source marker"
        )
    if text.count(_H3_VAE_CNN_IMPORT_OLD) != 1:
        raise RuntimeError("MiniMax H3 VAE downsample import marker changed")
    text = text.replace(_H3_VAE_CNN_IMPORT_OLD, _H3_VAE_CNN_IMPORT_NEW, 1)
    text = text.replace(_H3_VAE_CNN_OLD_PAD, _H3_VAE_CNN_NEW_PAD, 1)
    if (
        text.count(
            "x = _legacy910_nd_for_spatial_reflect_pad(x, pad, self.pad_mode)"
        )
        != 1
        or _H3_VAE_CNN_OLD_PAD in text
    ):
        raise RuntimeError(
            "legacy d801 VAE downsample reflection-pad patch verification failed"
        )
    return text


def _patch_h3_vae_reflection_pad_nd() -> None:
    conv_path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/models/vaes/"
        "minimax_h3_video_vae/conv.py"
    )
    vae_cnn_path = conv_path.with_name("vae_cnn.py")
    for path in (conv_path, vae_cnn_path):
        if not path.is_file():
            raise SystemExit(f"MiniMax H3 VAE implementation not found: {path}")

    original = conv_path.read_text(encoding="utf-8")
    patched = _patch_h3_vae_conv_source(original)
    if patched != original:
        conv_path.write_text(patched, encoding="utf-8")
        print("patched legacy d801 VAE BaseConv3d reflection padding to ACL ND")
    else:
        print("legacy d801 VAE BaseConv3d reflection padding already patched")

    original = vae_cnn_path.read_text(encoding="utf-8")
    patched = _patch_h3_vae_downsample_source(original)
    if patched != original:
        vae_cnn_path.write_text(patched, encoding="utf-8")
        print("patched legacy d801 VAE Downsample3D reflection padding to ACL ND")
    else:
        print("legacy d801 VAE Downsample3D reflection padding already patched")


_H3_VAE_ATTENTION_IMPORT_MARKER = "from contextlib import nullcontext\n"
_H3_VAE_ATTENTION_SDPA_OLD = '''def _sdpa_attention(query, key, value):
    context = sdpa_kernel([SDPBackend.MATH]) if _FORCE_ROCM_MATH_SDPA else nullcontext()
    with context:
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
        ).transpose(1, 2)
'''
_H3_VAE_ATTENTION_SDPA_NEW = '''def _legacy910_vae_math_attention(query, key, value):
    """Exact non-causal FP16 attention for one bounded VAE decoder tile."""
    if query.dtype != torch.float16:
        raise RuntimeError(
            "legacy d801 VAE attention requires FP16 Q/K/V, "
            f"got {query.dtype}"
        )
    if query.shape != key.shape or query.shape != value.shape or query.ndim != 4:
        raise RuntimeError(
            "legacy d801 VAE attention requires equal [B,S,H,D] Q/K/V"
        )
    q = query.transpose(1, 2).contiguous()
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    scores = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    probabilities = torch.softmax(scores, dim=-1)
    return torch.matmul(probabilities, v).transpose(1, 2).contiguous()


def _sdpa_attention(query, key, value):
    if (
        os.getenv("SGLANG_ASCEND_PROFILE") == "legacy_910_d801"
        and query.device.type == "npu"
    ):
        return _legacy910_vae_math_attention(query, key, value)
    context = sdpa_kernel([SDPBackend.MATH]) if _FORCE_ROCM_MATH_SDPA else nullcontext()
    with context:
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
        ).transpose(1, 2)
'''


def _patch_h3_vae_attention_source(text: str) -> str:
    """Replace unsupported legacy-d801 NPU SDPA only for VAE tile attention."""
    helper_count = text.count("def _legacy910_vae_math_attention(")
    if helper_count:
        if helper_count != 1:
            raise RuntimeError(
                f"duplicate legacy d801 VAE math attention: {helper_count}"
            )
        if _H3_VAE_ATTENTION_SDPA_OLD in text:
            raise RuntimeError("legacy d801 VAE direct SDPA function remains")
        if _H3_VAE_ATTENTION_SDPA_NEW not in text or "import os\n" not in text:
            raise RuntimeError("partial legacy d801 VAE math attention patch")
        return text

    if text.count(_H3_VAE_ATTENTION_SDPA_OLD) != 1:
        raise RuntimeError("expected exactly one MiniMax H3 VAE SDPA marker")
    if "import os\n" not in text:
        if text.count(_H3_VAE_ATTENTION_IMPORT_MARKER) != 1:
            raise RuntimeError("MiniMax H3 VAE attention import marker changed")
        text = text.replace(
            _H3_VAE_ATTENTION_IMPORT_MARKER,
            _H3_VAE_ATTENTION_IMPORT_MARKER + "import os\n",
            1,
        )
    text = text.replace(
        _H3_VAE_ATTENTION_SDPA_OLD,
        _H3_VAE_ATTENTION_SDPA_NEW,
        1,
    )
    if (
        text.count("def _legacy910_vae_math_attention(") != 1
        or _H3_VAE_ATTENTION_SDPA_OLD in text
        or _H3_VAE_ATTENTION_SDPA_NEW not in text
    ):
        raise RuntimeError("legacy d801 VAE math attention patch verification failed")
    return text


def _patch_h3_vae_attention() -> None:
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/models/vaes/"
        "minimax_h3_video_vae/attention.py"
    )
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 VAE attention implementation not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_vae_attention_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched legacy d801 VAE tile attention away from unsupported NPU SDPA")
    else:
        print("legacy d801 VAE tile math attention already patched")


_H3_VAE_SWIGLU_IMPORT_MARKER = "import math\n"
_H3_VAE_SWIGLU_HELPER_MARKER = (
    "logger = logging.get_logger(__name__)  # pylint: disable=invalid-name\n"
)
_H3_VAE_SWIGLU_HELPER = '''


def _legacy910_vae_unfused_silu_and_mul(hidden_states):
    """Evaluate SwiGLU without dispatching the unsupported aclnnSwiGlu op."""
    if hidden_states.dtype != torch.float16:
        raise RuntimeError(
            "legacy d801 VAE SwiGLU requires FP16 input, "
            f"got {hidden_states.dtype}"
        )
    if hidden_states.ndim == 0 or hidden_states.shape[-1] % 2:
        raise RuntimeError(
            "legacy d801 VAE SwiGLU requires an even gated last dimension"
        )
    if not hidden_states.is_contiguous() or hidden_states.storage_offset() != 0:
        raise RuntimeError(
            "legacy d801 VAE SwiGLU requires contiguous zero-offset w1 output"
        )
    gate, value = hidden_states.chunk(2, dim=-1)
    sigmoid_gate = torch.ops.aten.sigmoid.default(gate)
    activated_gate = torch.ops.aten.mul.Tensor(gate, sigmoid_gate)
    output = torch.ops.aten.mul.Tensor(activated_gate, value)
    expected_shape = (*hidden_states.shape[:-1], hidden_states.shape[-1] // 2)
    if (
        tuple(output.shape) != expected_shape
        or output.dtype != hidden_states.dtype
        or output.device != hidden_states.device
        or not output.is_contiguous()
        or output.storage_offset() != 0
    ):
        raise RuntimeError(
            "legacy d801 VAE unfused SwiGLU changed tensor contract"
        )
    return output
'''
_H3_VAE_SWIGLU_FACTORY_OLD = '''        self.silu_and_mul = (
            SiluAndMul()
            if use_gated and activation_fn == "silu" and current_platform.is_npu()
            else None
        )
'''
_H3_VAE_SWIGLU_FACTORY_NEW = '''        self.silu_and_mul = (
            SiluAndMul()
            if (
                use_gated
                and activation_fn == "silu"
                and current_platform.is_npu()
                and os.getenv("SGLANG_ASCEND_PROFILE") != "legacy_910_d801"
            )
            else None
        )
'''
_H3_VAE_SWIGLU_COMPILE_OLD = '''        self._compile_forward_enabled = _env_flag(
            "MINIMAX_H3_VAE_DECODER_VIT_FF_TORCH_COMPILE", "0"
        )
'''
_H3_VAE_SWIGLU_COMPILE_NEW = '''        self._compile_forward_enabled = _env_flag(
            "MINIMAX_H3_VAE_DECODER_VIT_FF_TORCH_COMPILE", "0"
        ) and not (
            current_platform.is_npu()
            and os.getenv("SGLANG_ASCEND_PROFILE") == "legacy_910_d801"
        )
'''
_H3_VAE_SWIGLU_FORWARD_OLD = '''            elif self.silu_and_mul is not None:
                hidden_states = self.silu_and_mul(hidden_states)
            else:
                gate, hidden_states = hidden_states.chunk(2, dim=-1)
                hidden_states = self.act_fn(gate).mul_(hidden_states)
'''
_H3_VAE_SWIGLU_FORWARD_NEW = '''            elif (
                os.getenv("SGLANG_ASCEND_PROFILE") == "legacy_910_d801"
                and hidden_states.device.type == "npu"
                and isinstance(self.act_fn, nn.SiLU)
            ):
                hidden_states = _legacy910_vae_unfused_silu_and_mul(hidden_states)
            elif self.silu_and_mul is not None:
                hidden_states = self.silu_and_mul(hidden_states)
            else:
                gate, hidden_states = hidden_states.chunk(2, dim=-1)
                hidden_states = self.act_fn(gate).mul_(hidden_states)
'''


def _patch_h3_vae_swiglu_source(text: str) -> str:
    """Keep legacy d801 VAE ViT FFN away from unsupported aclnnSwiGlu."""
    helper_count = text.count("def _legacy910_vae_unfused_silu_and_mul(")
    if helper_count:
        if helper_count != 1:
            raise RuntimeError(
                f"duplicate legacy d801 VAE unfused SwiGLU helper: {helper_count}"
            )
        if (
            _H3_VAE_SWIGLU_FACTORY_OLD in text
            or _H3_VAE_SWIGLU_COMPILE_OLD in text
        ):
            raise RuntimeError("legacy d801 VAE fused SwiGLU source remains")
        if (
            "import os\n" not in text
            or text.count(_H3_VAE_SWIGLU_FACTORY_NEW) != 1
            or text.count(_H3_VAE_SWIGLU_COMPILE_NEW) != 1
            or text.count(_H3_VAE_SWIGLU_FORWARD_NEW) != 1
        ):
            raise RuntimeError("partial legacy d801 VAE unfused SwiGLU patch")
        return text

    markers = (
        (_H3_VAE_SWIGLU_FACTORY_OLD, "SiluAndMul factory"),
        (_H3_VAE_SWIGLU_COMPILE_OLD, "FeedForward compile flag"),
        (_H3_VAE_SWIGLU_FORWARD_OLD, "FeedForward fused call"),
        (_H3_VAE_SWIGLU_HELPER_MARKER, "module logger"),
    )
    for marker, label in markers:
        if text.count(marker) != 1:
            raise RuntimeError(
                f"expected exactly one MiniMax H3 VAE {label} source marker"
            )
    if "import os\n" not in text:
        if text.count(_H3_VAE_SWIGLU_IMPORT_MARKER) != 1:
            raise RuntimeError("MiniMax H3 VAE SwiGLU import marker changed")
        text = text.replace(
            _H3_VAE_SWIGLU_IMPORT_MARKER,
            _H3_VAE_SWIGLU_IMPORT_MARKER + "import os\n",
            1,
        )
    text = text.replace(
        _H3_VAE_SWIGLU_HELPER_MARKER,
        _H3_VAE_SWIGLU_HELPER_MARKER + _H3_VAE_SWIGLU_HELPER,
        1,
    )
    text = text.replace(
        _H3_VAE_SWIGLU_FACTORY_OLD, _H3_VAE_SWIGLU_FACTORY_NEW, 1
    )
    text = text.replace(
        _H3_VAE_SWIGLU_COMPILE_OLD, _H3_VAE_SWIGLU_COMPILE_NEW, 1
    )
    text = text.replace(
        _H3_VAE_SWIGLU_FORWARD_OLD, _H3_VAE_SWIGLU_FORWARD_NEW, 1
    )
    if (
        text.count("def _legacy910_vae_unfused_silu_and_mul(") != 1
        or text.count(_H3_VAE_SWIGLU_FACTORY_NEW) != 1
        or text.count(_H3_VAE_SWIGLU_COMPILE_NEW) != 1
        or text.count(_H3_VAE_SWIGLU_FORWARD_NEW) != 1
    ):
        raise RuntimeError("legacy d801 VAE unfused SwiGLU patch verification failed")
    return text


def _patch_h3_vae_swiglu() -> None:
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/models/vaes/"
        "minimax_h3_video_vae/base_module.py"
    )
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 VAE base module not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_vae_swiglu_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched legacy d801 VAE SwiGLU away from unsupported aclnnSwiGlu")
    else:
        print("legacy d801 VAE unfused SwiGLU already patched")


def _patch_h3_vae_decode_stack_tiling_source(text: str) -> str:
    """Allow decode tile batching without also batching visual encoding."""
    old = '''        stack_tiling = self.stack_tiling and not (
            self.training and getattr(self.decoder, "mask_enabled", False)
        )
'''
    new = '''        decode_stack_tiling_override = os.environ.get(
            "H3_VAE_DECODE_STACK_TILING"
        )
        if decode_stack_tiling_override is None:
            stack_tiling = self.stack_tiling
        else:
            normalized = decode_stack_tiling_override.strip().lower()
            if normalized in ("1", "true", "yes", "on"):
                stack_tiling = True
            elif normalized in ("0", "false", "no", "off"):
                stack_tiling = False
            else:
                raise ValueError(
                    "H3_VAE_DECODE_STACK_TILING must be a boolean value, got "
                    f"{decode_stack_tiling_override!r}"
                )
        stack_tiling = stack_tiling and not (
            self.training and getattr(self.decoder, "mask_enabled", False)
        )
'''
    if old in text:
        return text.replace(old, new, 1)
    if "H3_VAE_DECODE_STACK_TILING must be a boolean value" in text:
        return text
    raise RuntimeError("H3 VAE decode stack-tiling marker not found exactly once")


def _patch_h3_vae_stack_tiling() -> None:
    """Add independent opt-ins for encode and decode VAE tile batching."""
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/models/vaes/"
        "minimax_h3_video_vae/klvae.py"
    )
    text = path.read_text(encoding="utf-8")
    old = '        self.stack_tiling = kwargs.get("stack_tiling", False)\n'
    new = '''        configured_stack_tiling = bool(kwargs.get("stack_tiling", False))
        stack_tiling_override = os.environ.get("H3_VAE_STACK_TILING")
        if stack_tiling_override is None:
            self.stack_tiling = configured_stack_tiling
        else:
            normalized = stack_tiling_override.strip().lower()
            if normalized in ("1", "true", "yes", "on"):
                self.stack_tiling = True
            elif normalized in ("0", "false", "no", "off"):
                self.stack_tiling = False
            else:
                raise ValueError(
                    "H3_VAE_STACK_TILING must be a boolean value, got "
                    f"{stack_tiling_override!r}"
                )
'''
    if old in text:
        text = text.replace(old, new, 1)
        path.write_text(text, encoding="utf-8")
    elif "H3_VAE_STACK_TILING must be a boolean value" not in text:
        raise SystemExit("H3 VAE stack-tiling marker not found")
    old_runner = '''            tile_batch = torch.cat([tiles[idx] for idx in tile_indices], dim=0)
            output_batch = forward_fn(tile_batch)
            output_tiles = output_batch.unflatten(
                0, (len(tile_indices), sample_batch_size)
            ).unbind(dim=0)
            if cls_agg is not None:
                cls_agg.collect_stacked(len(tile_indices), sample_batch_size)
            return list(output_tiles)
'''
    new_runner = '''            raw_batch_limit = os.environ.get("H3_VAE_STACK_TILING_BATCH", "0")
            try:
                batch_limit = int(raw_batch_limit)
            except ValueError as exc:
                raise ValueError(
                    "H3_VAE_STACK_TILING_BATCH must be a non-negative integer"
                ) from exc
            if batch_limit < 0:
                raise ValueError(
                    "H3_VAE_STACK_TILING_BATCH must be a non-negative integer"
                )
            batch_limit = batch_limit or len(tile_indices)
            output_tiles = []
            for offset in range(0, len(tile_indices), batch_limit):
                chunk_indices = tile_indices[offset : offset + batch_limit]
                tile_batch = torch.cat(
                    [tiles[idx] for idx in chunk_indices], dim=0
                )
                output_batch = forward_fn(tile_batch)
                output_tiles.extend(
                    output_batch.unflatten(
                        0, (len(chunk_indices), sample_batch_size)
                    ).unbind(dim=0)
                )
                if cls_agg is not None:
                    cls_agg.collect_stacked(
                        len(chunk_indices), sample_batch_size
                    )
            return output_tiles
'''
    if old_runner in text:
        text = text.replace(old_runner, new_runner, 1)
    elif "H3_VAE_STACK_TILING_BATCH must be a non-negative integer" not in text:
        raise SystemExit("H3 VAE stack-tiling batch marker not found")
    text = _patch_h3_vae_decode_stack_tiling_source(text)
    path.write_text(text, encoding="utf-8")
    print("patched independent opt-in H3 VAE encode/decode stack tiling")


_H3_FINAL_LATENT_SNAPSHOT_HELPER = '''

def _maybe_save_h3_final_latents(
    batch: Req,
    visual_latent: torch.Tensor,
    audio_latent: torch.Tensor,
) -> None:
    """Persist the final, unpacked latents before either VAE runs.

    This is an opt-in diagnostic artifact for decode-only performance and
    quality work. Only rank 0 writes; the normal production path pays no CPU
    copy or filesystem cost when H3_SAVE_FINAL_LATENTS_DIR is unset.
    """
    output_root = os.environ.get("H3_SAVE_FINAL_LATENTS_DIR")
    if not output_root:
        return
    world_group = get_world_group() if model_parallel_is_initialized() else None
    if world_group is not None and world_group.rank_in_group != 0:
        return

    request_id = str(getattr(batch, "request_id", None) or "unknown-request")
    if request_id == "unknown-request":
        # Server startup runs multiple synthetic shapes without stable request
        # IDs. They must never collide with request-scoped diagnostic files.
        return
    safe_request_id = re.sub(r"[^A-Za-z0-9._-]+", "_", request_id).strip("._")
    if not safe_request_id:
        raise RuntimeError("H3 final latent request_id has no safe filename characters")
    output_dir = Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_dir / f"{safe_request_id}.final-latents.pt"
    if final_path.exists():
        raise RuntimeError(f"refusing to overwrite H3 final latent artifact {final_path}")

    extra = getattr(batch, "extra", None)
    canonical = None
    target_geometry = None
    if isinstance(extra, Mapping):
        canonical_value = extra.get(_MINIMAX_H3_CANONICAL_REQUEST_EXTRA_KEY)
        if isinstance(canonical_value, Mapping):
            canonical = dict(canonical_value)
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
            MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
        )

        state = extra.get(MINIMAX_H3_DENOISE_STATE_EXTRA_KEY)
        if isinstance(state, Mapping):
            target_geometry = {
                key: int(state[key])
                for key in ("latent_h", "latent_w")
                if key in state
            }

    artifact = {
        "schema": "minimax-h3-final-latents/v1",
        "request_id": request_id,
        "canonical_request": canonical,
        "target_geometry": target_geometry,
        "runtime": {
            "ascend_profile": os.environ.get("SGLANG_ASCEND_PROFILE"),
            "checkpoint_root": os.environ.get("H3_TP8_CHECKPOINT_ROOT"),
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        },
        "video": {
            "shape": tuple(visual_latent.shape),
            "dtype": str(visual_latent.dtype),
            "tensor": visual_latent.detach().to("cpu").clone(),
        },
        "audio": {
            "shape": tuple(audio_latent.shape),
            "dtype": str(audio_latent.dtype),
            "tensor": audio_latent.detach().to("cpu").clone(),
        },
    }
    temp_path = final_path.with_name(f".{final_path.name}.{os.getpid()}.part")
    try:
        torch.save(artifact, temp_path)
        os.replace(temp_path, final_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    print(f"[H3-LATENT-SNAPSHOT] saved {final_path}", flush=True)
'''


def _patch_h3_final_latent_snapshot_source(text: str) -> str:
    request_line = '''    request_id = str(getattr(batch, "request_id", None) or "unknown-request")
'''
    warmup_guard = request_line + '''    if request_id == "unknown-request":
        # Server startup runs multiple synthetic shapes without stable request
        # IDs. They must never collide with request-scoped diagnostic files.
        return
'''
    if "def _maybe_save_h3_final_latents(" in text and warmup_guard not in text:
        if text.count(request_line) != 1:
            raise RuntimeError("MiniMax H3 final latent request marker not found")
        text = text.replace(request_line, warmup_guard, 1)
    marker = '''        if audio_latent.ndim != 3:
            raise ValueError(
                "batch.audio_latents must be [audio_channel, latent_dim, T]"
            )
'''
    call = marker + '''        _maybe_save_h3_final_latents(
            batch, visual_latent, audio_latent
        )
'''
    if "def _maybe_save_h3_final_latents(" not in text:
        class_marker = "\n\nclass MiniMaxH3DecodingStage(DecodingStage):\n"
        if text.count(class_marker) != 1:
            raise RuntimeError("MiniMax H3 decoding stage class marker not found exactly once")
        text = text.replace(
            class_marker,
            _H3_FINAL_LATENT_SNAPSHOT_HELPER + class_marker,
            1,
        )
        for import_line, replacement in (
            ("import functools\n", "import functools\nimport os\nimport re\n"),
            ("from contextlib import nullcontext\n", "from contextlib import nullcontext\nfrom pathlib import Path\n"),
        ):
            if import_line not in text:
                raise RuntimeError(f"MiniMax H3 latent import marker missing: {import_line!r}")
            text = text.replace(import_line, replacement, 1)
    if call in text:
        return text
    if text.count(marker) != 1:
        raise RuntimeError("MiniMax H3 final latent call marker not found exactly once")
    return text.replace(marker, call, 1)


def _patch_h3_final_latent_snapshot() -> None:
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/stages/decoding.py"
    )
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 decoding stage not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_final_latent_snapshot_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 final latent snapshot")
    else:
        print("MiniMax H3 final latent snapshot already patched")


def _patch_h3_offload_copy_profiler_source(text: str) -> str:
    """Add an opt-in, synchronization-heavy measurement of layer H2D copies.

    This intentionally changes overlap while enabled, so it is a diagnostic
    run only. The default path adds one environment check per actual prefetch
    and performs no synchronize or logging.
    """
    start_marker = '''        if layer_idx not in self._consolidated_cpu_weights:
            return
        if self.copy_stream is not None:
'''
    start_new = '''        if layer_idx not in self._consolidated_cpu_weights:
            return
        h3_profile_started = None
        if os.environ.get("H3_OFFLOAD_COPY_PROFILE", "0") == "1":
            torch.get_device_module().synchronize()
            h3_profile_started = time.perf_counter()
        if self.copy_stream is not None:
'''
    end_marker = '''        self._gpu_layers.add(layer_idx)

    @torch.compiler.disable
    def release_layer'''
    end_new = '''        if h3_profile_started is not None:
            torch.get_device_module().synchronize()
            h3_profile_bytes = sum(
                tensor.numel() * tensor.element_size()
                for tensor in self._consolidated_cpu_weights[layer_idx].values()
            ) + sum(
                tensor.numel() * tensor.element_size()
                for tensor in self._strided_cpu_weights.get(layer_idx, {}).values()
            )
            h3_profile_ms = (time.perf_counter() - h3_profile_started) * 1000.0
            print(
                "[H3-OFFLOAD-COPY] "
                f"rank={os.environ.get('LOCAL_RANK', 'unknown')} "
                f"layer={layer_idx} bytes={h3_profile_bytes} "
                f"h2d_ms={h3_profile_ms:.6f}",
                flush=True,
            )
        self._gpu_layers.add(layer_idx)

    @torch.compiler.disable
    def release_layer'''
    if "[H3-OFFLOAD-COPY]" in text:
        return text
    if text.count(start_marker) != 1 or text.count(end_marker) != 1:
        raise RuntimeError("layerwise offload profiler markers not found exactly once")
    if "import os\n" not in text:
        if "import bisect\n" not in text:
            raise RuntimeError("layerwise offload import marker missing")
        text = text.replace("import bisect\n", "import bisect\nimport os\nimport time\n", 1)
    elif "import time\n" not in text:
        text = text.replace("import os\n", "import os\nimport time\n", 1)
    text = text.replace(start_marker, start_new, 1)
    return text.replace(end_marker, end_new, 1)


def _patch_h3_offload_copy_profiler() -> None:
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/managers/memory_managers/"
        "layerwise_offload.py"
    )
    if not path.is_file():
        raise SystemExit(f"layerwise offload manager not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_offload_copy_profiler_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in d801 layer H2D copy profiler")
    else:
        print("d801 layer H2D copy profiler already patched")


def _patch_h3_exact_gemm_layout_offload_source(text: str) -> str:
    """Store four exact H3 block weights transposed in the CPU offload bank."""
    marker = "_H3_910_EXACT_GEMM_LAYOUT_SPECS"
    if marker in text:
        required = (
            "_h3_910_exact_gemm_layout_weight",
            "_h3_910_exact_gemm_layout",
            "_h3_910_exact_gemm_layouts",
            "[H3-EXACT-GEMM-LAYOUT]",
        )
        if not all(item in text for item in required):
            raise RuntimeError("partial H3 exact GEMM offload patch detected")
        return text

    helper_anchor = "logger = init_logger(__name__)\n"
    helper = '''logger = init_logger(__name__)


_H3_910_EXACT_GEMM_LAYOUT_SPECS = {
    "attn.qkv_proj": (2688, 5376),
    "attn.out_proj": (5376, 896),
    "mlp.fc1": (3584, 5376),
    "mlp.fc2": (5376, 1792),
}


def _h3_910_exact_gemm_layout_weight(
    name: str, tensor: torch.Tensor
) -> tuple[torch.Tensor, bool]:
    if os.environ.get("H3_910_EXACT_GEMM_LAYOUT", "0") != "1":
        return tensor, False
    match = re.fullmatch(
        r"blocks\\.(?:[0-9]|[1-4][0-9])\\."
        r"(attn\\.(?:qkv_proj|out_proj)|mlp\\.(?:fc1|fc2))\\.weight",
        name,
    )
    if match is None:
        return tensor, False
    expected_shape = _H3_910_EXACT_GEMM_LAYOUT_SPECS[match.group(1)]
    if tuple(tensor.shape) != expected_shape:
        return tensor, False
    if (
        tensor.dim() != 2
        or tensor.dtype != torch.float16
        or not tensor.is_contiguous()
        or tensor.storage_offset() != 0
    ):
        raise RuntimeError(
            f"H3 exact GEMM source weight contract failed for {name}: "
            f"shape={tuple(tensor.shape)} dtype={tensor.dtype} "
            f"contiguous={tensor.is_contiguous()} offset={tensor.storage_offset()}"
        )
    return tensor.transpose(0, 1).contiguous(), True
'''
    init_old = '''    def _initialize_layer_weights(self) -> None:
        self._named_parameters = dict(self.model.named_parameters())
        self._named_buffers = dict(self.model.named_buffers())
'''
    init_new = '''    def _initialize_layer_weights(self) -> None:
        self._named_parameters = dict(self.model.named_parameters())
        self._named_buffers = dict(self.model.named_buffers())
        h3_exact_layout_count = 0
        self._h3_910_exact_gemm_layouts: dict[str, str] = {}
'''
    weight_old = '''                for name, weight in weights:
                    local_weight = self._to_local_tensor(weight)
                    if local_weight.is_contiguous():
                        contiguous_weights.append((name, weight, local_weight))
                        continue
'''
    weight_new = '''                for name, weight in weights:
                    local_weight = self._to_local_tensor(weight)
                    local_weight, h3_exact_layout = (
                        _h3_910_exact_gemm_layout_weight(name, local_weight)
                    )
                    if h3_exact_layout:
                        setattr(
                            weight,
                            "_h3_910_exact_gemm_layout",
                            "transposed_nd",
                        )
                        self._h3_910_exact_gemm_layouts[name] = "transposed_nd"
                        h3_exact_layout_count += 1
                    if local_weight.is_contiguous():
                        contiguous_weights.append((name, weight, local_weight))
                        continue
'''
    end_old = '''                self._consolidated_cpu_weights[layer_idx][dtype] = cpu_buffer

    def _finalize_initialization(self) -> None:
'''
    end_new = '''                self._consolidated_cpu_weights[layer_idx][dtype] = cpu_buffer

        if h3_exact_layout_count:
            logger.info(
                "[H3-EXACT-GEMM-LAYOUT] transposed_nd_weights=%d",
                h3_exact_layout_count,
            )

    def _finalize_initialization(self) -> None:
        if self._h3_910_exact_gemm_layouts:
            # Module.to() sits between CPU-bank initialization and this call.
            # Refresh the objects and reattach the durable layout contract in
            # case the backend replaced Parameter/DTensor wrappers.
            self._named_parameters = dict(self.model.named_parameters())
            for name, layout in self._h3_910_exact_gemm_layouts.items():
                setattr(
                    self.get_target_with_name(name),
                    "_h3_910_exact_gemm_layout",
                    layout,
                )
'''
    prefetch_old = '''            for name, meta in self._weight_metadata[layer_idx].items():
                target = self.get_target_with_name(name)
                if meta.get("preserve_strides", False):
'''
    prefetch_new = '''            for name, meta in self._weight_metadata[layer_idx].items():
                target = self.get_target_with_name(name)
                h3_exact_layout = self._h3_910_exact_gemm_layouts.get(name)
                if h3_exact_layout is not None:
                    setattr(
                        target,
                        "_h3_910_exact_gemm_layout",
                        h3_exact_layout,
                    )
                if meta.get("preserve_strides", False):
'''
    if text.count(helper_anchor) != 1:
        raise RuntimeError("H3 exact GEMM offload helper anchor not found exactly once")
    if text.count(init_old) != 1:
        raise RuntimeError("H3 exact GEMM offload init anchor not found exactly once")
    if text.count(weight_old) != 1:
        raise RuntimeError("H3 exact GEMM offload weight anchor not found exactly once")
    if text.count(end_old) != 1:
        raise RuntimeError("H3 exact GEMM offload end anchor not found exactly once")
    if text.count(prefetch_old) != 1:
        raise RuntimeError(
            "H3 exact GEMM offload prefetch anchor not found exactly once"
        )
    text = text.replace(helper_anchor, helper, 1)
    text = text.replace(init_old, init_new, 1)
    text = text.replace(weight_old, weight_new, 1)
    text = text.replace(end_old, end_new, 1)
    return text.replace(prefetch_old, prefetch_new, 1)


def _patch_h3_exact_gemm_layout_linear_source(text: str) -> str:
    """Dispatch prepared H3 block weights through exact transposed-ND matmul."""
    marker = "_h3_910_exact_gemm_matmul"
    if marker in text:
        required = (
            "_h3_910_exact_gemm_layout",
            "_H3_910_EXACT_GEMM_DISPATCH_COUNTS",
            "[H3-EXACT-GEMM-DISPATCH]",
            "h3_exact_output",
            "layout marker missing",
        )
        if not all(item in text for item in required):
            raise RuntimeError("partial H3 exact GEMM linear patch detected")
        return text

    import_anchor = "from abc import abstractmethod\n\nimport torch\n"
    import_new = "from abc import abstractmethod\n\nimport os\n\nimport torch\n"
    helper_anchor = "logger = init_logger(__name__)\n"
    helper = '''logger = init_logger(__name__)


_H3_910_EXACT_GEMM_TARGET_TYPES = {
    "attn.qkv_proj": "MergedColumnParallelLinear",
    "attn.out_proj": "RowParallelLinear",
    "mlp.fc1": "MergedColumnParallelLinear",
    "mlp.fc2": "RowParallelLinear",
}
_H3_910_EXACT_GEMM_DISPATCH_COUNTS: dict[tuple[int, str], int] = {}


def _h3_910_exact_gemm_target(prefix: str) -> tuple[str, str] | None:
    parts = prefix.split(".")
    if len(parts) != 4 or parts[0] != "blocks":
        return None
    try:
        block_idx = int(parts[1])
    except ValueError:
        return None
    key = ".".join(parts[2:])
    expected_type = _H3_910_EXACT_GEMM_TARGET_TYPES.get(key)
    if not 0 <= block_idx < 50 or expected_type is None:
        return None
    return key, expected_type


def _h3_910_exact_gemm_prefix(prefix: str) -> bool:
    return _h3_910_exact_gemm_target(prefix) is not None


def _h3_910_exact_gemm_matmul(
    layer: torch.nn.Module,
    input_: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    if os.environ.get("H3_910_EXACT_GEMM_LAYOUT", "0") != "1":
        return None
    prefix = getattr(layer, "prefix", "")
    target = _h3_910_exact_gemm_target(prefix)
    layout = getattr(layer.weight, "_h3_910_exact_gemm_layout", None)
    if target is None:
        if layout is not None:
            raise RuntimeError(
                "H3 exact GEMM layout attached to unexpected prefix: "
                f"{prefix!r}"
            )
        return None
    if layout is None:
        raise RuntimeError(
            f"H3 exact GEMM layout marker missing for {prefix!r}"
        )
    if layout != "transposed_nd":
        raise RuntimeError(f"unsupported H3 exact GEMM layout: {layout!r}")
    if bias is not None:
        raise RuntimeError("H3 exact GEMM layout requires bias-free linear")
    key, expected_type = target
    if type(layer).__name__ != expected_type:
        raise RuntimeError(
            "H3 exact GEMM layer type contract failed: "
            f"prefix={prefix!r} expected={expected_type} actual={type(layer).__name__}"
        )
    if (
        getattr(layer, "quant_config", None) is not None
        or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
    ):
        raise RuntimeError("H3 exact GEMM layout requires unquantized linear")
    expected_output = getattr(layer, "output_size_per_partition", None)
    if expected_output is None:
        expected_output = getattr(layer, "output_size", None)
    if expected_output is None:
        raise RuntimeError("H3 exact GEMM layout requires an output size")
    if expected_type == "MergedColumnParallelLinear":
        if getattr(layer, "gather_output", None) is not False:
            raise RuntimeError("H3 exact GEMM merged column requires gather_output=False")
        if sum(getattr(layer, "output_partition_sizes", ())) != expected_output:
            raise RuntimeError("H3 exact GEMM merged partition sizes are inconsistent")
    else:
        if (
            getattr(layer, "input_is_parallel", None) is not True
            or getattr(layer, "reduce_results", None) is not True
        ):
            raise RuntimeError(
                "H3 exact GEMM row parallel requires parallel input and reduction"
            )
    expected_weight_shape = (input_.shape[-1], expected_output)
    if (
        input_.dim() != 2
        or input_.dtype != torch.float16
        or not input_.is_contiguous()
        or input_.storage_offset() != 0
        or tuple(layer.weight.shape) != expected_weight_shape
        or layer.weight.dtype != torch.float16
        or not layer.weight.is_contiguous()
        or (layer.weight.storage_offset() * layer.weight.element_size()) % 32 != 0
        or layer.weight.device != input_.device
    ):
        raise RuntimeError(
            "H3 exact GEMM runtime contract failed: "
            f"prefix={getattr(layer, 'prefix', '')!r} "
            f"input_shape={tuple(input_.shape)} input_dtype={input_.dtype} "
            f"input_contiguous={input_.is_contiguous()} "
            f"input_offset={input_.storage_offset()} input_device={input_.device} "
            f"weight_shape={tuple(layer.weight.shape)} "
            f"expected_weight_shape={expected_weight_shape} "
            f"weight_dtype={layer.weight.dtype} "
            f"weight_contiguous={layer.weight.is_contiguous()} "
            f"weight_offset={layer.weight.storage_offset()} "
            f"weight_offset_bytes={layer.weight.storage_offset() * layer.weight.element_size()} "
            f"weight_device={layer.weight.device}"
        )
    output = torch.matmul(input_, layer.weight)
    expected_output_shape = (input_.shape[0], expected_output)
    if tuple(output.shape) != expected_output_shape:
        raise RuntimeError(
            "H3 exact GEMM output shape contract failed: "
            f"prefix={prefix!r} expected={expected_output_shape} "
            f"actual={tuple(output.shape)}"
        )
    counter_key = (int(input_.shape[0]), key)
    count = _H3_910_EXACT_GEMM_DISPATCH_COUNTS.get(counter_key, 0) + 1
    _H3_910_EXACT_GEMM_DISPATCH_COUNTS[counter_key] = count
    if count == 1 or count % 100 == 0:
        logger.info(
            "[H3-EXACT-GEMM-DISPATCH] rows=%d key=%s count=%d prefix=%s "
            "input_shape=%s weight_shape=%s",
            counter_key[0],
            key,
            count,
            prefix,
            tuple(input_.shape),
            tuple(layer.weight.shape),
        )
    return output
'''
    column_old = '''        assert self.quant_method is not None
        output_parallel = self.quant_method.apply(self, input_, bias)
        if self.gather_output:
'''
    column_new = '''        assert self.quant_method is not None
        h3_exact_output = _h3_910_exact_gemm_matmul(self, input_, bias)
        if h3_exact_output is None:
            output_parallel = self.quant_method.apply(self, input_, bias)
        else:
            output_parallel = h3_exact_output
        if self.gather_output:
'''
    row_old = '''        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        output_parallel = self.quant_method.apply(self, input_parallel, bias=bias_)
        if self.reduce_results and self.tp_size > 1:
'''
    row_new = '''        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        h3_exact_output = _h3_910_exact_gemm_matmul(
            self, input_parallel, bias_
        )
        if h3_exact_output is None:
            output_parallel = self.quant_method.apply(
                self, input_parallel, bias=bias_
            )
        else:
            output_parallel = h3_exact_output
        if self.reduce_results and self.tp_size > 1:
'''
    for description, old in (
        ("import", import_anchor),
        ("helper", helper_anchor),
        ("column", column_old),
        ("row", row_old),
    ):
        if text.count(old) != 1:
            raise RuntimeError(
                f"H3 exact GEMM linear {description} anchor not found exactly once"
            )
    text = text.replace(import_anchor, import_new, 1)
    text = text.replace(helper_anchor, helper, 1)
    text = text.replace(column_old, column_new, 1)
    return text.replace(row_old, row_new, 1)


def _patch_h3_exact_gemm_layout() -> None:
    offload_path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/managers/memory_managers/"
        "layerwise_offload.py"
    )
    linear_path = (
        VENDOR / "python/sglang/multimodal_gen/runtime/layers/linear.py"
    )
    for path, transform, label in (
        (
            offload_path,
            _patch_h3_exact_gemm_layout_offload_source,
            "H3 exact GEMM offload layout",
        ),
        (
            linear_path,
            _patch_h3_exact_gemm_layout_linear_source,
            "H3 exact GEMM diffusion linear dispatch",
        ),
    ):
        if not path.is_file():
            raise SystemExit(f"{label} source not found: {path}")
        original = path.read_text(encoding="utf-8")
        patched = transform(original)
        if patched != original:
            path.write_text(patched, encoding="utf-8")
            print("patched", label)
        else:
            print(label, "already patched")


def _patch_h3_usp_profile_source(text: str) -> str:
    """Add representative-block USP input/output segment profiling."""
    marker = 'tracker.profile_key(attention.prefix, "usp_input_all_to_all")'
    if marker in text:
        return text
    input_old = '''        q, k, v = _usp_input_all_to_all_packed_qkv(q, k, v)
'''
    input_new = '''        tracker = get_rank_work_tracker()
        with tracker.segment_timed(
            tracker.profile_key(attention.prefix, "usp_input_all_to_all")
        ):
            q, k, v = _usp_input_all_to_all_packed_qkv(q, k, v)
'''
    output_old = '''    if ulysses_active:
        out = _usp_output_all_to_all(out[None], head_dim=2)[0]
'''
    output_new = '''    if ulysses_active:
        with tracker.segment_timed(
            tracker.profile_key(attention.prefix, "usp_output_all_to_all")
        ):
            out = _usp_output_all_to_all(out[None], head_dim=2)[0]
'''
    if text.count(input_old) != 1 or text.count(output_old) != 1:
        raise RuntimeError("MiniMax H3 USP profiler markers not found exactly once")
    text = text.replace(input_old, input_new, 1)
    return text.replace(output_old, output_new, 1)


def _patch_h3_usp_profile() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_usp_profile_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 USP profiler")
    else:
        print("MiniMax H3 USP profiler already patched")


def _patch_h3_dit_step_context_source(text: str) -> str:
    """Thread the denoising step index into request-scoped DiT profiling."""
    marker = "get_rank_work_tracker().step_context(step_index)"
    if marker in text:
        return text
    import_line = (
        "from sglang.multimodal_gen.runtime.distributed.rank_work_tracker import (\n"
        "    get_rank_work_tracker,\n"
        ")\n"
    )
    import_marker = (
        "from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req\n"
    )
    if import_line not in text:
        if text.count(import_marker) != 1:
            raise RuntimeError("MiniMax H3 denoising step-context import marker missing")
        text = text.replace(import_marker, import_line + import_marker, 1)
    old = '''        with set_forward_context(
            current_timestep=step_index,
            attn_metadata=None,
            forward_batch=batch,
        ):
            runner = self._maybe_get_bcg_runner(model)
            if runner is None:
                return model(**call_kwargs)
            return self._bcg_run(runner, call_kwargs, model)
'''
    new = '''        with (
            set_forward_context(
                current_timestep=step_index,
                attn_metadata=None,
                forward_batch=batch,
            ),
            get_rank_work_tracker().step_context(step_index),
        ):
            runner = self._maybe_get_bcg_runner(model)
            if runner is None:
                return model(**call_kwargs)
            return self._bcg_run(runner, call_kwargs, model)
'''
    if text.count(old) != 1:
        raise RuntimeError("MiniMax H3 denoising step-context marker not found exactly once")
    return text.replace(old, new, 1)


def _patch_h3_dit_step_context() -> None:
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/stages/denoising.py"
    )
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 denoising stage not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_dit_step_context_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 denoising step context")
    else:
        print("MiniMax H3 denoising step context already patched")


def _patch_h3_denoise_hbm_gate_source(text: str) -> str:
    """Reject unsafe packed layouts before any rank enters the first DiT collective."""
    marker = '"h3.denoise_hbm_gate"'
    required = (
        "H3_910_DENOISE_HBM_GATE",
        "H3_910_DENOISE_WORKSPACE_BYTES",
        "H3_910_DENOISE_SAFETY_BYTES",
        "H3_910_DENOISE_MAX_PACKED_ROWS",
        "torch.npu.mem_get_info()",
        "get_tp_group().cpu_group",
        "dist.ReduceOp.MIN",
        "dist.ReduceOp.MAX",
        "_h3_denoise_hbm_gate(call_kwargs)",
    )
    if marker in text:
        if not all(item in text for item in required):
            raise RuntimeError("partial MiniMax H3 denoise HBM gate patch")
        return text

    import_marker = "from collections.abc import Mapping\n"
    if text.count(import_marker) != 1:
        raise RuntimeError("MiniMax H3 denoise HBM gate import marker missing")
    text = text.replace(import_marker, import_marker + "import os\n", 1)

    helper_marker = '''_REF2VA_VIDEO_CHAINS = {
'''
    helper = '''def _h3_denoise_gate_env_int(
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _h3_denoise_position_rows(
    call_kwargs: Mapping[str, Any],
    name: str,
) -> int:
    value = call_kwargs.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"MiniMax H3 denoise HBM gate requires {name}")
    positions = value.get("position_ids")
    if not isinstance(positions, torch.Tensor):
        raise ValueError(
            f"MiniMax H3 denoise HBM gate requires {name}.position_ids Tensor"
        )
    return int(positions.numel())


def _h3_denoise_hbm_gate(call_kwargs: Mapping[str, Any]) -> None:
    """Coordinate an exact packed-layout/HBM admission decision across TP ranks."""

    if os.getenv("H3_910_DENOISE_HBM_GATE", "0") != "1":
        return
    if not current_platform.is_npu():
        return

    import torch.distributed as dist

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_tp_group,
    )

    workspace_bytes = _h3_denoise_gate_env_int(
        "H3_910_DENOISE_WORKSPACE_BYTES",
        1685915136,
        minimum=1,
        maximum=8589934592,
    )
    safety_bytes = _h3_denoise_gate_env_int(
        "H3_910_DENOISE_SAFETY_BYTES",
        1073741824,
        minimum=0,
        maximum=8589934592,
    )
    max_packed_rows = _h3_denoise_gate_env_int(
        "H3_910_DENOISE_MAX_PACKED_ROWS",
        0,
        minimum=0,
        maximum=1048576,
    )
    required_free_bytes = workspace_bytes + safety_bytes

    local_error = ""
    seq_len = img_rows = audio_rows = text_rows = payload_bytes = 0
    free_bytes = total_bytes = allocated_bytes = reserved_bytes = -1
    try:
        x = call_kwargs.get("x")
        audio_x = call_kwargs.get("audio_x")
        prompt_embeds = call_kwargs.get("prompt_embeds")
        if not isinstance(x, torch.Tensor) or list(x.shape[:1]) != [1]:
            raise ValueError("x must be a batch-one Tensor")
        if x.ndim != 3 or int(x.shape[-1]) != 96:
            raise ValueError(f"x must have shape [1, packed_rows, 96], got {list(x.shape)}")
        if not isinstance(audio_x, torch.Tensor) or list(audio_x.shape[:1]) != [1]:
            raise ValueError("audio_x must be a batch-one Tensor")
        if audio_x.ndim != 3 or int(audio_x.shape[-1]) != 32:
            raise ValueError(
                f"audio_x must have shape [1, packed_rows, 32], got {list(audio_x.shape)}"
            )
        seq_len = int(x.shape[1])
        if seq_len <= 0 or int(audio_x.shape[1]) != seq_len:
            raise ValueError("x/audio_x packed row counts must match and be positive")
        img_rows = _h3_denoise_position_rows(call_kwargs, "img_pos_info")
        audio_rows = _h3_denoise_position_rows(call_kwargs, "audio_pos_info")
        text_rows = _h3_denoise_position_rows(call_kwargs, "text_pos_info")
        if text_rows + img_rows + audio_rows > seq_len:
            raise ValueError("text/image/audio rows exceed packed sequence length")
        if not isinstance(prompt_embeds, torch.Tensor):
            raise ValueError("prompt_embeds must be a Tensor")
        if prompt_embeds.ndim < 2 or int(prompt_embeds.shape[0]) != text_rows:
            raise ValueError("prompt_embeds rows must equal packed text rows")
        payload_bytes = sum(
            int(value.numel()) * int(value.element_size())
            for value in (x, audio_x, prompt_embeds)
        )
        memory_info = torch.npu.mem_get_info()
        if not isinstance(memory_info, (tuple, list)) or len(memory_info) != 2:
            raise RuntimeError("torch.npu.mem_get_info() returned an invalid value")
        free_bytes, total_bytes = (int(memory_info[0]), int(memory_info[1]))
        allocated_bytes = int(torch.npu.memory_allocated())
        reserved_bytes = int(torch.npu.memory_reserved())
        if min(free_bytes, total_bytes, allocated_bytes, reserved_bytes) < 0:
            raise RuntimeError("NPU allocator telemetry returned a negative value")
        if free_bytes > total_bytes:
            raise RuntimeError("NPU allocator free bytes exceed total bytes")
    except Exception as exc:  # all ranks must still reach the Gloo consensus
        local_error = f"{type(exc).__name__}: {exc}"

    local_ok = not local_error
    if local_ok and free_bytes < required_free_bytes:
        local_ok = False
        local_error = (
            f"free HBM {free_bytes} is below required {required_free_bytes}"
        )
    if local_ok and max_packed_rows and seq_len > max_packed_rows:
        local_ok = False
        local_error = f"packed rows {seq_len} exceed limit {max_packed_rows}"

    minimums = torch.tensor(
        [
            1 if local_ok else 0,
            free_bytes,
            total_bytes,
            seq_len,
            img_rows,
            audio_rows,
            text_rows,
        ],
        dtype=torch.int64,
        device="cpu",
    )
    maximums = minimums.clone()
    if not dist.is_available() or not dist.is_initialized():
        if int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise RuntimeError("denoise HBM gate requires initialized distributed state")
    elif dist.get_world_size() > 1:
        control_group = get_tp_group().cpu_group
        if control_group is None:
            raise RuntimeError("denoise HBM gate requires the TP Gloo control group")
        dist.all_reduce(minimums, op=dist.ReduceOp.MIN, group=control_group)
        dist.all_reduce(maximums, op=dist.ReduceOp.MAX, group=control_group)

    layout_matches = bool(torch.equal(minimums[3:], maximums[3:]))
    collective_ok = bool(int(minimums[0].item())) and layout_matches
    diagnostic = {
        "schema": "minimax-h3-denoise-hbm-gate/v1",
        "accepted": collective_ok,
        "local_error": local_error or None,
        "required_free_bytes": required_free_bytes,
        "workspace_bytes": workspace_bytes,
        "safety_bytes": safety_bytes,
        "max_packed_rows": max_packed_rows,
        "min_free_bytes": int(minimums[1].item()),
        "max_free_bytes": int(maximums[1].item()),
        "total_bytes": int(minimums[2].item()),
        "packed_rows": seq_len,
        "image_rows": img_rows,
        "audio_rows": audio_rows,
        "text_rows": text_rows,
        "payload_bytes": payload_bytes,
        "allocated_bytes": allocated_bytes,
        "reserved_bytes": reserved_bytes,
        "layout_matches_all_ranks": layout_matches,
    }
    get_rank_work_tracker().diagnostic("h3.denoise_hbm_gate", diagnostic)
    if not collective_ok:
        detail = local_error or "another TP rank rejected the request"
        if not layout_matches:
            detail = "packed layout differs across TP ranks"
        raise RuntimeError(f"MiniMax H3 denoise HBM admission rejected: {detail}")


_REF2VA_VIDEO_CHAINS = {
'''
    if text.count(helper_marker) != 1:
        raise RuntimeError("MiniMax H3 denoise HBM gate helper marker missing")
    text = text.replace(helper_marker, helper, 1)

    call_marker = '''        with (
            set_forward_context(
'''
    call_with_gate = '''        if step_index == 0:
            _h3_denoise_hbm_gate(call_kwargs)

        with (
            set_forward_context(
'''
    if text.count(call_marker) != 1:
        raise RuntimeError("MiniMax H3 denoise HBM gate call marker missing")
    return text.replace(call_marker, call_with_gate, 1)


def _patch_h3_denoise_hbm_gate() -> None:
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/stages/denoising.py"
    )
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 denoising stage not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_denoise_hbm_gate_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched MiniMax H3 denoise HBM admission gate")
    else:
        print("MiniMax H3 denoise HBM admission gate already patched")


def _patch_h3_denoise_boundary_trace_source(text: str) -> str:
    """Add an opt-in rank-0 digest trace around the Euler denoise boundary."""
    marker = '"h3.denoise_boundary_trace"'
    if marker in text:
        required = (
            "H3_DENOISE_BOUNDARY_TRACE",
            "H3_DENOISE_BOUNDARY_TRACE_STEPS",
            "_h3_boundary_tensor_digest",
            '"video_velocity"',
            '"video_target_after"',
        )
        if not all(item in text for item in required):
            raise RuntimeError("partial MiniMax H3 denoise boundary trace patch")
        return text

    import_marker = "import os\n"
    if text.count(import_marker) != 1:
        raise RuntimeError("MiniMax H3 denoise trace import marker not found")
    text = text.replace(import_marker, "import hashlib\nimport os\n", 1)

    helper_marker = '''
@torch.inference_mode()
def _minimax_h3_update_target_rows_(
'''
    helper = '''
def _h3_boundary_tensor_digest(tensor: torch.Tensor | None) -> dict[str, Any] | None:
    """Return an exact content digest plus compact numerical context.

    This helper is reached only by the explicit boundary-trace diagnostic.  It
    deliberately copies the complete tensor to CPU so two requests can be
    separated at the first mathematical boundary rather than by loose moments.
    """
    if tensor is None:
        return None
    value = tensor.detach().to(device="cpu").contiguous()
    payload = value.view(torch.uint8).numpy().tobytes()
    result = _diagnostic_tensor_stats(tensor)
    result.update(
        {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "numel": int(tensor.numel()),
            "nbytes": len(payload),
        }
    )
    return result


@torch.inference_mode()
def _minimax_h3_update_target_rows_(
'''
    if text.count(helper_marker) != 1:
        raise RuntimeError("MiniMax H3 denoise trace helper marker not found")
    text = text.replace(helper_marker, "\n" + helper, 1)

    loop_marker = '''    for step in range(num_steps):
        step_cm = step_profiler(step) if step_profiler is not None else nullcontext()
'''
    loop_with_trace = '''    boundary_trace = None
    boundary_trace_steps = 0
    if (
        os.getenv("H3_DENOISE_BOUNDARY_TRACE", "0") == "1"
        and int(os.getenv("RANK", "0")) == 0
    ):
        raw_trace_steps = os.getenv("H3_DENOISE_BOUNDARY_TRACE_STEPS", "2")
        if not raw_trace_steps.isdigit() or int(raw_trace_steps) <= 0:
            raise ValueError(
                "H3_DENOISE_BOUNDARY_TRACE_STEPS must be a positive integer"
            )
        boundary_trace_steps = min(int(raw_trace_steps), num_steps)
        boundary_trace = {
            "schema": "minimax-h3-denoise-boundary-trace/v1",
            "trace_steps": boundary_trace_steps,
            "video_sigmas": [float(value) for value in sigmas_video],
            "audio_sigmas": [float(value) for value in sigmas_audio],
            "initial_video_input": _h3_boundary_tensor_digest(initial_video_rows),
            "initial_audio_input": _h3_boundary_tensor_digest(initial_audio_rows),
            "keyframe_cond_rows": _h3_boundary_tensor_digest(cond_anchor),
            "audio_ref_rows": _h3_boundary_tensor_digest(audio_anchor),
            "video_rows_before_step0": _h3_boundary_tensor_digest(video_rows),
            "audio_rows_before_step0": _h3_boundary_tensor_digest(audio_rows),
            "steps": [],
        }

    for step in range(num_steps):
        step_cm = step_profiler(step) if step_profiler is not None else nullcontext()
'''
    if text.count(loop_marker) != 1:
        raise RuntimeError("MiniMax H3 denoise trace loop marker not found")
    text = text.replace(loop_marker, loop_with_trace, 1)

    velocity_marker = '''                audio_velocity_stats = (
                    _diagnostic_tensor_stats(mv_audio_t)
                    if audio_telemetry is not None
                    else None
                )

                video_target = video_rows[video_target_slice]
'''
    velocity_with_trace = '''                audio_velocity_stats = (
                    _diagnostic_tensor_stats(mv_audio_t)
                    if audio_telemetry is not None
                    else None
                )
                boundary_step = None
                if boundary_trace is not None and step < boundary_trace_steps:
                    boundary_step = {
                        "step": int(step),
                        "video_sigma": float(s_v),
                        "audio_sigma": float(s_a),
                        "video_target_before": _h3_boundary_tensor_digest(
                            video_rows[video_target_slice]
                        ),
                        "audio_target_before": _h3_boundary_tensor_digest(
                            audio_rows[audio_target_slice]
                        ),
                        "video_velocity": _h3_boundary_tensor_digest(mv_video_t),
                        "audio_velocity": _h3_boundary_tensor_digest(mv_audio_t),
                    }

                video_target = video_rows[video_target_slice]
'''
    if text.count(velocity_marker) != 1:
        raise RuntimeError("MiniMax H3 denoise trace velocity marker not found")
    text = text.replace(velocity_marker, velocity_with_trace, 1)

    after_marker = '''                if audio_telemetry is not None:
                    audio_telemetry["steps"].append(
                        {
                            "step": int(step),
                            "video_sigma": float(s_v),
                            "audio_sigma": float(s_a),
                            "audio_velocity": audio_velocity_stats,
                            "audio_target_after": _diagnostic_tensor_stats(audio_target),
                        }
                    )
            if on_step is not None:
'''
    after_with_trace = '''                if audio_telemetry is not None:
                    audio_telemetry["steps"].append(
                        {
                            "step": int(step),
                            "video_sigma": float(s_v),
                            "audio_sigma": float(s_a),
                            "audio_velocity": audio_velocity_stats,
                            "audio_target_after": _diagnostic_tensor_stats(audio_target),
                        }
                    )
                if boundary_step is not None:
                    boundary_step["video_target_after"] = (
                        _h3_boundary_tensor_digest(video_target)
                    )
                    boundary_step["audio_target_after"] = (
                        _h3_boundary_tensor_digest(audio_target)
                    )
                    boundary_trace["steps"].append(boundary_step)
            if on_step is not None:
'''
    if text.count(after_marker) != 1:
        raise RuntimeError("MiniMax H3 denoise trace scheduler marker not found")
    text = text.replace(after_marker, after_with_trace, 1)

    return_marker = '''    return video_rows, audio_rows
'''
    return_with_trace = '''    if boundary_trace is not None:
        boundary_trace["final_video_target"] = _h3_boundary_tensor_digest(
            video_rows[video_target_slice]
        )
        boundary_trace["final_audio_target"] = _h3_boundary_tensor_digest(
            audio_rows[audio_target_slice]
        )
        get_rank_work_tracker().diagnostic(
            "h3.denoise_boundary_trace",
            boundary_trace,
        )
    return video_rows, audio_rows
'''
    if text.count(return_marker) != 1:
        raise RuntimeError("MiniMax H3 denoise trace return marker not found")
    return text.replace(return_marker, return_with_trace, 1)


def _patch_h3_denoise_boundary_trace() -> None:
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/denoise_loop.py"
    )
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 denoise loop not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_denoise_boundary_trace_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 denoise boundary trace")
    else:
        print("MiniMax H3 denoise boundary trace already patched")


def _patch_h3_dit_forward_snapshot_source(text: str) -> str:
    """Add an opt-in, per-rank exact tensor snapshot around one DiT step."""
    marker = '"minimax-h3-dit-forward-snapshot/v1"'
    if marker in text:
        required = (
            "H3_DIT_FORWARD_SNAPSHOT_DIR",
            "H3_DIT_FORWARD_SNAPSHOT_STEP",
            "_h3_write_forward_snapshot",
            '"raw_video_velocity"',
            '"video_target_after"',
            "allow_forward_snapshot",
            "snapshot_request_id",
        )
        if not all(item in text for item in required):
            raise RuntimeError("partial MiniMax H3 DiT forward snapshot patch")
        return text

    import_marker = "from contextlib import AbstractContextManager, nullcontext\n"
    if text.count(import_marker) != 1:
        raise RuntimeError("MiniMax H3 DiT snapshot import marker not found")
    text = text.replace(
        import_marker,
        import_marker + "from pathlib import Path\n",
        1,
    )

    helper_marker = '''
@torch.inference_mode()
def _minimax_h3_update_target_rows_(
'''
    helper = '''
def _h3_snapshot_cpu_clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True).contiguous()
    if isinstance(value, dict):
        return {str(key): _h3_snapshot_cpu_clone(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_h3_snapshot_cpu_clone(item) for item in value)
    if isinstance(value, list):
        return [_h3_snapshot_cpu_clone(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _h3_write_forward_snapshot(
    *,
    output_dir: str,
    request_id: str,
    rank: int,
    payload: dict[str, Any],
) -> None:
    safe_request_id = "".join(
        char if char.isalnum() or char in "-_." else "_" for char in request_id
    ) or "unknown-request"
    root = Path(output_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{safe_request_id}.rank-{rank}.dit-forward.pt"
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


@torch.inference_mode()
def _minimax_h3_update_target_rows_(
'''
    if text.count(helper_marker) != 1:
        raise RuntimeError("MiniMax H3 DiT snapshot helper marker not found")
    text = text.replace(helper_marker, "\n" + helper, 1)

    signature_marker = '''    on_step: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
    step_profiler: Callable[[int], AbstractContextManager] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
'''
    signature_with_snapshot = '''    on_step: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
    step_profiler: Callable[[int], AbstractContextManager] | None = None,
    snapshot_request_id: str = "unknown-request",
    allow_forward_snapshot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
'''
    if text.count(signature_marker) != 1:
        raise RuntimeError("MiniMax H3 DiT snapshot signature marker not found")
    text = text.replace(signature_marker, signature_with_snapshot, 1)

    loop_marker = '''    for step in range(num_steps):
        step_cm = step_profiler(step) if step_profiler is not None else nullcontext()
'''
    loop_with_snapshot = '''    snapshot_dir = os.getenv("H3_DIT_FORWARD_SNAPSHOT_DIR", "").strip()
    raw_snapshot_step = os.getenv("H3_DIT_FORWARD_SNAPSHOT_STEP", "0")
    if raw_snapshot_step.startswith("-") or not raw_snapshot_step.isdigit():
        raise ValueError("H3_DIT_FORWARD_SNAPSHOT_STEP must be a non-negative integer")
    snapshot_step = int(raw_snapshot_step)
    snapshot_enabled = bool(snapshot_dir and allow_forward_snapshot)
    snapshot_rank = int(os.getenv("RANK", "0"))
    snapshot_world_size = int(os.getenv("WORLD_SIZE", "1"))

    for step in range(num_steps):
        step_cm = step_profiler(step) if step_profiler is not None else nullcontext()
'''
    if text.count(loop_marker) != 1:
        raise RuntimeError("MiniMax H3 DiT snapshot loop marker not found")
    text = text.replace(loop_marker, loop_with_snapshot, 1)

    kwargs_marker = '''            fk = positive.forward_kwargs(
                video_rows=video_rows,
                audio_rows=audio_rows,
                step_timesteps=timestep_plan[step],
            )
            with torch.inference_mode():
'''
    kwargs_with_snapshot = '''            fk = positive.forward_kwargs(
                video_rows=video_rows,
                audio_rows=audio_rows,
                step_timesteps=timestep_plan[step],
            )
            forward_snapshot = None
            if snapshot_enabled and step == snapshot_step:
                snapshot_keys = tuple(sorted(fk))
                forward_snapshot = {
                    "schema": "minimax-h3-dit-forward-snapshot/v1",
                    "request_id": str(snapshot_request_id),
                    "rank": snapshot_rank,
                    "world_size": snapshot_world_size,
                    "step": int(step),
                    "video_sigma": float(s_v),
                    "audio_sigma": float(s_a),
                    "forward_kwargs": _h3_snapshot_cpu_clone(
                        {key: fk[key] for key in snapshot_keys}
                    ),
                    "video_target_before": _h3_snapshot_cpu_clone(
                        video_rows[video_target_slice]
                    ),
                    "audio_target_before": _h3_snapshot_cpu_clone(
                        audio_rows[audio_target_slice]
                    ),
                }
            with torch.inference_mode():
'''
    if text.count(kwargs_marker) != 1:
        raise RuntimeError("MiniMax H3 DiT snapshot kwargs marker not found")
    text = text.replace(kwargs_marker, kwargs_with_snapshot, 1)

    velocity_marker = '''                mv_video_t = v_video.float()
                mv_audio_t = v_audio[audio_target_slice].float()
                # The in-place scheduler update reuses both velocity tensors
'''
    velocity_with_snapshot = '''                mv_video_t = v_video.float()
                mv_audio_t = v_audio[audio_target_slice].float()
                if forward_snapshot is not None:
                    forward_snapshot["raw_video_velocity"] = (
                        _h3_snapshot_cpu_clone(mv_video_t)
                    )
                    forward_snapshot["raw_audio_velocity"] = (
                        _h3_snapshot_cpu_clone(mv_audio_t)
                    )
                # The in-place scheduler update reuses both velocity tensors
'''
    if text.count(velocity_marker) != 1:
        raise RuntimeError("MiniMax H3 DiT snapshot velocity marker not found")
    text = text.replace(velocity_marker, velocity_with_snapshot, 1)

    after_marker = '''                if audio_telemetry is not None:
                    audio_telemetry["steps"].append(
                        {
                            "step": int(step),
                            "video_sigma": float(s_v),
                            "audio_sigma": float(s_a),
                            "audio_velocity": audio_velocity_stats,
                            "audio_target_after": _diagnostic_tensor_stats(audio_target),
                        }
                    )
'''
    after_with_snapshot = after_marker + '''                if forward_snapshot is not None:
                    forward_snapshot["video_target_after"] = (
                        _h3_snapshot_cpu_clone(video_target)
                    )
                    forward_snapshot["audio_target_after"] = (
                        _h3_snapshot_cpu_clone(audio_target)
                    )
                    _h3_write_forward_snapshot(
                        output_dir=snapshot_dir,
                        request_id=str(snapshot_request_id),
                        rank=snapshot_rank,
                        payload=forward_snapshot,
                    )
'''
    if text.count(after_marker) != 1:
        raise RuntimeError("MiniMax H3 DiT snapshot scheduler marker not found")
    text = text.replace(after_marker, after_with_snapshot, 1)
    return text


def _patch_h3_dit_snapshot_stage_source(text: str) -> str:
    marker = "allow_forward_snapshot=not batch.is_warmup"
    if marker in text:
        if "snapshot_request_id=str(batch.request_id)" not in text:
            raise RuntimeError("partial MiniMax H3 DiT snapshot stage patch")
        return text
    call_marker = '''                    step_profiler=partial(
                        self._profile_denoising_step,
                        batch=batch,
                    ),
                )
'''
    call_with_snapshot = '''                    step_profiler=partial(
                        self._profile_denoising_step,
                        batch=batch,
                    ),
                    snapshot_request_id=str(batch.request_id),
                    allow_forward_snapshot=not batch.is_warmup,
                )
'''
    if text.count(call_marker) != 1:
        raise RuntimeError("MiniMax H3 DiT snapshot stage call marker not found")
    return text.replace(call_marker, call_with_snapshot, 1)


def _patch_h3_dit_forward_snapshot() -> None:
    loop_path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/denoise_loop.py"
    )
    stage_path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/stages/denoising.py"
    )
    if not loop_path.is_file() or not stage_path.is_file():
        raise SystemExit("MiniMax H3 DiT snapshot target sources not found")
    loop_original = loop_path.read_text(encoding="utf-8")
    stage_original = stage_path.read_text(encoding="utf-8")
    loop_patched = _patch_h3_dit_forward_snapshot_source(loop_original)
    stage_patched = _patch_h3_dit_snapshot_stage_source(stage_original)
    if loop_patched != loop_original:
        loop_path.write_text(loop_patched, encoding="utf-8")
    if stage_patched != stage_original:
        stage_path.write_text(stage_patched, encoding="utf-8")
    if loop_patched != loop_original or stage_patched != stage_original:
        print("patched opt-in MiniMax H3 per-rank DiT forward snapshot")
    else:
        print("MiniMax H3 per-rank DiT forward snapshot already patched")


def _patch_h3_dit_outer_step_profile_source(text: str) -> str:
    """Add step0/step1 timing beside the existing aggregate outer segments."""
    marker = 'tracker.step_timed("dit.output_postprocess")'
    if marker in text:
        return text
    replacements = (
        (
            '        with tracker.host_timed("dit.embed_total"), tracker.timed("dit.embed_total"):\n',
            '''        with (
            tracker.host_timed("dit.embed_total"),
            tracker.timed("dit.embed_total"),
            tracker.step_timed("dit.embed_total"),
        ):
''',
        ),
        (
            '        with tracker.host_timed("dit.final_layer"), tracker.timed("dit.final_layer"):\n',
            '''        with (
            tracker.host_timed("dit.final_layer"),
            tracker.timed("dit.final_layer"),
            tracker.step_timed("dit.final_layer"),
        ):
''',
        ),
        (
            '''        with tracker.host_timed("dit.output_postprocess"), tracker.timed(
            "dit.output_postprocess"
        ):
''',
            '''        with (
            tracker.host_timed("dit.output_postprocess"),
            tracker.timed("dit.output_postprocess"),
            tracker.step_timed("dit.output_postprocess"),
        ):
''',
        ),
    )
    for old, new in replacements:
        if text.count(old) != 1:
            raise RuntimeError("MiniMax H3 outer step-profile marker not found exactly once")
        text = text.replace(old, new, 1)
    return text


def _patch_h3_block_gap_profile_source(text: str) -> str:
    """Split representative DiT block norm/modulation/residual time exactly."""
    marker = 'tracker.profile_key(self.prefix, "gate_mlp")'
    if marker in text:
        return text

    old = '''        if adaln_params is None:
            if self.adaln_proj is None:
                raise ValueError("MiniMax H3 AdaLN cache parameters are required")
            adaln_params = self.adaln_proj(adaln_input)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_params
        # Cache-DiT retains the inputs to its Fn and Mn block ranges. Only the
        # first gated residual writes to that tensor; the second one operates on
        # a block-local buffer.
        residual_dtype = (
            _FP32_DTYPE if _use_legacy910_fp32_residual() else _BF16_DTYPE
        )
        residual = x.to(dtype=residual_dtype, copy=False)
        h = self.norm1(residual)
        h = _modulate_scale_shift(
            h, shift_msa, scale_msa, combined_indices, dtype=_BF16_DTYPE
        )
        h = self.attn(
            h,
            rope_cache=rope_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
        )
        x = _modulate_gate(
            residual,
            gate_msa,
            h,
            combined_indices,
            dtype=residual_dtype,
            allow_inplace=not self.preserve_input_for_cache_dit,
        )

        residual = x
        h = self.norm2(x)
        h = _modulate_scale_shift(
            h, shift_mlp, scale_mlp, combined_indices, dtype=_BF16_DTYPE
        )
        h = self.mlp(h)
        # `residual` is block-local here (see above), so this stays in-place
        # even while Cache-DiT is attached.
        return _modulate_gate(
            residual,
            gate_mlp,
            h,
            combined_indices,
            dtype=residual_dtype,
        )
'''
    new = '''        tracker = get_rank_work_tracker()
        with tracker.timed(tracker.profile_key(self.prefix, "adaln_proj")):
            if adaln_params is None:
                if self.adaln_proj is None:
                    raise ValueError("MiniMax H3 AdaLN cache parameters are required")
                adaln_params = self.adaln_proj(adaln_input)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_params
        # Cache-DiT retains the inputs to its Fn and Mn block ranges. Only the
        # first gated residual writes to that tensor; the second one operates on
        # a block-local buffer.
        residual_dtype = (
            _FP32_DTYPE if _use_legacy910_fp32_residual() else _BF16_DTYPE
        )
        with tracker.timed(tracker.profile_key(self.prefix, "residual_cast")):
            residual = x.to(dtype=residual_dtype, copy=False)
        with tracker.timed(tracker.profile_key(self.prefix, "norm1")):
            h = self.norm1(residual)
        with tracker.timed(tracker.profile_key(self.prefix, "modulate_msa")):
            h = _modulate_scale_shift(
                h, shift_msa, scale_msa, combined_indices, dtype=_BF16_DTYPE
            )
        h = self.attn(
            h,
            rope_cache=rope_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
        )
        with tracker.timed(tracker.profile_key(self.prefix, "gate_msa")):
            x = _modulate_gate(
                residual,
                gate_msa,
                h,
                combined_indices,
                dtype=residual_dtype,
                allow_inplace=not self.preserve_input_for_cache_dit,
            )

        residual = x
        with tracker.timed(tracker.profile_key(self.prefix, "norm2")):
            h = self.norm2(x)
        with tracker.timed(tracker.profile_key(self.prefix, "modulate_mlp")):
            h = _modulate_scale_shift(
                h, shift_mlp, scale_mlp, combined_indices, dtype=_BF16_DTYPE
            )
        h = self.mlp(h)
        # `residual` is block-local here (see above), so this stays in-place
        # even while Cache-DiT is attached.
        with tracker.timed(tracker.profile_key(self.prefix, "gate_mlp")):
            out = _modulate_gate(
                residual,
                gate_mlp,
                h,
                combined_indices,
                dtype=residual_dtype,
            )
        return out
'''
    if text.count(old) != 1:
        raise RuntimeError("MiniMax H3 block-gap profiler marker not found exactly once")
    return text.replace(old, new, 1)


def _patch_h3_block_gap_profile() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_block_gap_profile_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 block-gap profiler")
    else:
        print("MiniMax H3 block-gap profiler already patched")


def _patch_h3_modulation_inner_profile_source(text: str) -> str:
    """Add opt-in inner timings without changing the default eager expression."""
    if "H3_910_MODULATION_PROFILE" in text:
        return text

    constant_marker = "_FP32_DTYPE = torch.float32\n"
    if text.count(constant_marker) != 1:
        raise RuntimeError("MiniMax H3 modulation profile dtype marker not found exactly once")
    text = text.replace(
        constant_marker,
        constant_marker + '_MODULATION_PROFILE_ENV = "H3_910_MODULATION_PROFILE"\n',
        1,
    )

    function_marker = "def _modulate_scale_shift(\n"
    helper_source = '''def _modulation_profile_enabled() -> bool:
    return os.getenv(_MODULATION_PROFILE_ENV, "0") == "1"


def _tensor_profile_contract(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "stride": list(tensor.stride()),
        "storage_offset": int(tensor.storage_offset()),
        "contiguous": bool(tensor.is_contiguous()),
    }


def _indices_profile_contract(indices: torch.Tensor) -> dict[str, Any]:
    host = indices.detach().reshape(-1).to(device="cpu")
    count = int(host.numel())
    if count == 0:
        return {
            **_tensor_profile_contract(indices),
            "count": 0,
            "min": None,
            "max": None,
            "unique_count": 0,
            "unique_values": [],
            "unique_counts": [],
            "contiguous_run_count": 0,
            "run_length_min": 0,
            "run_length_max": 0,
        }

    unique_values, unique_counts = torch.unique(
        host, sorted=True, return_counts=True
    )
    changes = torch.nonzero(host[1:] != host[:-1], as_tuple=False).reshape(-1) + 1
    boundaries = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64),
            changes.to(dtype=torch.int64),
            torch.tensor([count], dtype=torch.int64),
        )
    )
    run_lengths = boundaries[1:] - boundaries[:-1]
    return {
        **_tensor_profile_contract(indices),
        "count": count,
        "min": int(host.min().item()),
        "max": int(host.max().item()),
        "unique_count": int(unique_values.numel()),
        "unique_values": [int(value) for value in unique_values.tolist()],
        "unique_counts": [int(value) for value in unique_counts.tolist()],
        "contiguous_run_count": int(run_lengths.numel()),
        "run_length_min": int(run_lengths.min().item()),
        "run_length_max": int(run_lengths.max().item()),
    }


def _record_modulation_profile_contract(
    profile_prefix: str,
    *,
    tensors: dict[str, torch.Tensor],
    indices: torch.Tensor,
    output_dtype: torch.dtype,
) -> None:
    tracker = get_rank_work_tracker()
    tracker.diagnostic_once_factory(
        "h3.modulation.indices",
        lambda: _indices_profile_contract(indices),
    )
    tracker.diagnostic_once(
        f"{profile_prefix}.contract",
        {
            "output_dtype": str(output_dtype),
            "tensors": {
                name: _tensor_profile_contract(tensor)
                for name, tensor in tensors.items()
            },
        },
    )


def _modulation_profile_key(profile_prefix: str, operation: str) -> str | None:
    if not _modulation_profile_enabled():
        return None
    return f"{profile_prefix}.{operation}"


'''
    if text.count(function_marker) != 1:
        raise RuntimeError("MiniMax H3 modulation profile function marker not found exactly once")
    text = text.replace(function_marker, helper_source + function_marker, 1)

    replacements = (
        (
            '''    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Apply indexed affine modulation, reusing disposable CUDA BF16 input."""
''',
            '''    *,
    dtype: torch.dtype,
    profile_prefix: str | None = None,
) -> torch.Tensor:
    """Apply indexed affine modulation, reusing disposable CUDA BF16 input."""
''',
            "scale-shift signature",
        ),
        (
            '''    return (
        x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    ).to(dtype)


def _modulate_gate(
''',
            '''    if not _modulation_profile_enabled() or profile_prefix is None:
        return (
            x * (1.0 + scale.index_select(0, indices))
            + shift.index_select(0, indices)
        ).to(dtype)

    tracker = get_rank_work_tracker()
    _record_modulation_profile_contract(
        profile_prefix,
        tensors={"x": x, "shift": shift, "scale": scale},
        indices=indices,
        output_dtype=dtype,
    )
    with tracker.step_timed(
        _modulation_profile_key(profile_prefix, "scale_index_select")
    ):
        selected_scale = scale.index_select(0, indices)
    with tracker.step_timed(_modulation_profile_key(profile_prefix, "one_plus_scale")):
        factor = 1.0 + selected_scale
    # Keep the profiled expression's peak lifetime aligned with the compact
    # eager expression.  At production T/H, each retained FP16/BF16 temporary
    # is hundreds of MiB and can otherwise make diagnostics OOM by itself.
    del selected_scale
    with tracker.step_timed(_modulation_profile_key(profile_prefix, "x_multiply")):
        output = x * factor
    del factor
    with tracker.step_timed(
        _modulation_profile_key(profile_prefix, "shift_index_select")
    ):
        selected_shift = shift.index_select(0, indices)
    with tracker.step_timed(_modulation_profile_key(profile_prefix, "shift_add")):
        output = output + selected_shift
    with tracker.step_timed(_modulation_profile_key(profile_prefix, "final_cast")):
        return output.to(dtype)


def _modulate_gate(
''',
            "scale-shift fallback",
        ),
        (
            '''    *,
    dtype: torch.dtype,
    allow_inplace: bool = True,
) -> torch.Tensor:
''',
            '''    *,
    dtype: torch.dtype,
    allow_inplace: bool = True,
    profile_prefix: str | None = None,
) -> torch.Tensor:
''',
            "gate signature",
        ),
        (
            '''    return (x + gate.index_select(0, indices) * other).to(dtype)


def _silu_mul(
''',
            '''    if not _modulation_profile_enabled() or profile_prefix is None:
        return (x + gate.index_select(0, indices) * other).to(dtype)

    tracker = get_rank_work_tracker()
    _record_modulation_profile_contract(
        profile_prefix,
        tensors={"x": x, "gate": gate, "other": other},
        indices=indices,
        output_dtype=dtype,
    )
    with tracker.step_timed(
        _modulation_profile_key(profile_prefix, "gate_index_select")
    ):
        selected_gate = gate.index_select(0, indices)
    with tracker.step_timed(_modulation_profile_key(profile_prefix, "gate_multiply")):
        branch = selected_gate * other
    del selected_gate
    with tracker.step_timed(_modulation_profile_key(profile_prefix, "residual_add")):
        output = x + branch
    with tracker.step_timed(_modulation_profile_key(profile_prefix, "final_cast")):
        return output.to(dtype)


def _silu_mul(
''',
            "gate fallback",
        ),
        (
            '''            h = _modulate_scale_shift(
                h, shift_msa, scale_msa, combined_indices, dtype=_BF16_DTYPE
            )
''',
            '''            h = _modulate_scale_shift(
                h,
                shift_msa,
                scale_msa,
                combined_indices,
                dtype=_BF16_DTYPE,
                profile_prefix=tracker.profile_key(self.prefix, "modulate_msa"),
            )
''',
            "modulate_msa call",
        ),
        (
            '''                dtype=residual_dtype,
                allow_inplace=not self.preserve_input_for_cache_dit,
            )
''',
            '''                dtype=residual_dtype,
                allow_inplace=not self.preserve_input_for_cache_dit,
                profile_prefix=tracker.profile_key(self.prefix, "gate_msa"),
            )
''',
            "gate_msa call",
        ),
        (
            '''            h = _modulate_scale_shift(
                h, shift_mlp, scale_mlp, combined_indices, dtype=_BF16_DTYPE
            )
''',
            '''            h = _modulate_scale_shift(
                h,
                shift_mlp,
                scale_mlp,
                combined_indices,
                dtype=_BF16_DTYPE,
                profile_prefix=tracker.profile_key(self.prefix, "modulate_mlp"),
            )
''',
            "modulate_mlp call",
        ),
        (
            '''                h,
                combined_indices,
                dtype=residual_dtype,
            )
''',
            '''                h,
                combined_indices,
                dtype=residual_dtype,
                profile_prefix=tracker.profile_key(self.prefix, "gate_mlp"),
            )
''',
            "gate_mlp call",
        ),
    )
    for old, new, label in replacements:
        if text.count(old) != 1:
            raise RuntimeError(
                f"MiniMax H3 modulation profile {label} marker not found exactly once"
            )
        text = text.replace(old, new, 1)
    return text


def _patch_h3_modulation_inner_profile() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_modulation_inner_profile_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 modulation inner profiler")
    else:
        print("MiniMax H3 modulation inner profiler already patched")


def _patch_h3_modulation_custom_op_source(text: str) -> str:
    """Wire the gated legacy d801 production TIK operators into MiniMax-H3."""
    if "H3_910_MODULATION_CUSTOM_OP" in text:
        return text

    def replace_one(old: str, new: str, label: str) -> None:
        nonlocal text
        if text.count(old) != 1:
            raise RuntimeError(
                f"MiniMax H3 modulation custom-op {label} marker not found exactly once"
            )
        text = text.replace(old, new, 1)

    constant = '_MODULATION_PROFILE_ENV = "H3_910_MODULATION_PROFILE"\n'
    replace_one(
        constant,
        constant
        + '''_MODULATION_CUSTOM_OP_ENV = "H3_910_MODULATION_CUSTOM_OP"
_MODULATION_CUSTOM_OP_LIBRARY_ENV = "H3_ASCEND910_MODULATION_LIBRARY"
_MODULATION_PRODUCTION_TOKENS = 78336
_MODULATION_PRODUCTION_HIDDEN = 5376
_MODULATION_PRODUCTION_PARAM_ROWS = 9
_MODULATION_PRODUCTION_PADDED_TOKENS = 78480
_modulation_custom_op_library_loaded = False
''',
        "constants",
    )

    helper_marker = "def _rotate_half(x: torch.Tensor) -> torch.Tensor:\n"
    helper_source = '''def _legacy910_modulation_custom_op_enabled() -> bool:
    return os.getenv(_MODULATION_CUSTOM_OP_ENV, "0") == "1"


def _load_legacy910_modulation_custom_op() -> None:
    """Load the isolated production modulation bridge exactly once per rank."""
    global _modulation_custom_op_library_loaded
    if _modulation_custom_op_library_loaded:
        return
    if os.getenv("SGLANG_ASCEND_PROFILE") != "legacy_910_d801":
        raise RuntimeError(
            "H3_910_MODULATION_CUSTOM_OP is only valid for legacy_910_d801"
        )
    if _BF16_DTYPE != torch.float16 or not _use_legacy910_fp32_residual():
        raise RuntimeError(
            "legacy d801 modulation custom op requires FP16 compute and "
            "H3_910_FP32_RESIDUAL=1"
        )
    library = os.getenv(_MODULATION_CUSTOM_OP_LIBRARY_ENV, "")
    if not library or not os.path.isfile(library):
        raise RuntimeError(
            f"{_MODULATION_CUSTOM_OP_LIBRARY_ENV} must name the compiled "
            "legacy d801 modulation extension"
        )
    torch.ops.load_library(library)
    _modulation_custom_op_library_loaded = True
    logger.info("Loaded legacy d801 modulation custom op from %s", library)


def _pack_legacy910_modulation_params(
    params: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Materialize tiny AdaLN tables for the static nine-row TIK ABI.

    FL2VA has one to three unique timesteps per denoise forward, so each
    three-modality parameter table legally contains 3, 6, or 9 rows.  The
    combined indices are constructed from that same timestep plan and never
    address rows beyond the source table.  Appending unreachable zero rows
    therefore preserves every lookup while keeping the proven static kernel.
    """
    if not _legacy910_modulation_custom_op_enabled():
        return params
    packed = []
    for param in params:
        if (
            param.ndim == 2
            and tuple(param.shape[1:]) == (_MODULATION_PRODUCTION_HIDDEN,)
            and int(param.shape[0]) in (3, 6)
        ):
            padded = param.new_zeros(
                (
                    _MODULATION_PRODUCTION_PARAM_ROWS,
                    _MODULATION_PRODUCTION_HIDDEN,
                )
            )
            padded[: param.shape[0]].copy_(param)
            packed.append(padded)
        else:
            packed.append(param.clone(memory_format=torch.contiguous_format))
    return tuple(packed)


def _prepare_legacy910_modulation_indices(indices: torch.Tensor) -> torch.Tensor:
    """Pad one request-static index pattern for the 30-core production kernel."""
    _load_legacy910_modulation_custom_op()
    if (
        indices.device.type != "npu"
        or indices.dtype != torch.int32
        or tuple(indices.shape) != (_MODULATION_PRODUCTION_TOKENS,)
        or not indices.is_contiguous()
        or indices.storage_offset() != 0
    ):
        raise RuntimeError(
            "legacy d801 modulation indices must be contiguous int32 "
            f"[{_MODULATION_PRODUCTION_TOKENS}] with storage_offset=0; got "
            f"shape={list(indices.shape)}, dtype={indices.dtype}, "
            f"device={indices.device}, stride={list(indices.stride())}, "
            f"storage_offset={indices.storage_offset()}"
        )
    padded = torch.zeros(
        (_MODULATION_PRODUCTION_PADDED_TOKENS,),
        dtype=torch.int32,
        device=indices.device,
    )
    padded[:_MODULATION_PRODUCTION_TOKENS].copy_(indices)
    return padded


def _require_legacy910_modulation_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
) -> None:
    if (
        tensor.device.type != "npu"
        or tensor.dtype != dtype
        or tuple(tensor.shape) != shape
        or not tensor.is_contiguous()
        or tensor.storage_offset() != 0
    ):
        raise RuntimeError(
            f"legacy d801 modulation {name} contract mismatch: "
            f"shape={list(tensor.shape)}, dtype={tensor.dtype}, "
            f"device={tensor.device}, stride={list(tensor.stride())}, "
            f"storage_offset={tensor.storage_offset()}"
        )


'''
    replace_one(helper_marker, helper_source + helper_marker, "helpers")

    replace_one(
        '''    dtype: torch.dtype,
    profile_prefix: str | None = None,
) -> torch.Tensor:
    """Apply indexed affine modulation, reusing disposable CUDA BF16 input."""
''',
        '''    dtype: torch.dtype,
    profile_prefix: str | None = None,
    legacy910_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply indexed affine modulation, reusing disposable CUDA BF16 input."""
''',
        "affine signature",
    )
    affine_marker = '''    ):
        return indexed_scale_shift_bf16_(x, shift, scale, indices)
    if not _modulation_profile_enabled() or profile_prefix is None:
'''
    affine_custom = '''    ):
        return indexed_scale_shift_bf16_(x, shift, scale, indices)
    if (
        _legacy910_modulation_custom_op_enabled()
        and legacy910_indices is not None
        and tuple(x.shape)
        == (_MODULATION_PRODUCTION_TOKENS, _MODULATION_PRODUCTION_HIDDEN)
    ):
        _load_legacy910_modulation_custom_op()
        _require_legacy910_modulation_tensor(
            x,
            name="x",
            dtype=torch.float32,
            shape=(_MODULATION_PRODUCTION_TOKENS, _MODULATION_PRODUCTION_HIDDEN),
        )
        for name, tensor in (("scale", scale), ("shift", shift)):
            _require_legacy910_modulation_tensor(
                tensor,
                name=name,
                dtype=torch.float16,
                shape=(
                    _MODULATION_PRODUCTION_PARAM_ROWS,
                    _MODULATION_PRODUCTION_HIDDEN,
                ),
            )
        _require_legacy910_modulation_tensor(
            legacy910_indices,
            name="indices",
            dtype=torch.int32,
            shape=(_MODULATION_PRODUCTION_PADDED_TOKENS,),
        )
        if dtype != torch.float16:
            raise RuntimeError(
                "legacy d801 modulation affine output must remain FP16"
            )
        return torch.ops.h3_legacy910.modulate_affine_production(
            x, scale, shift, legacy910_indices
        )
    if not _modulation_profile_enabled() or profile_prefix is None:
'''
    replace_one(affine_marker, affine_custom, "affine dispatch")

    replace_one(
        '''    allow_inplace: bool = True,
    profile_prefix: str | None = None,
) -> torch.Tensor:
''',
        '''    allow_inplace: bool = True,
    profile_prefix: str | None = None,
    legacy910_indices: torch.Tensor | None = None,
) -> torch.Tensor:
''',
        "gate signature",
    )
    gate_marker = '''        if allow_inplace:
            return indexed_gate_bf16_(x, gate, other, indices)
        return indexed_gate_bf16(x, gate, other, indices)
    if not _modulation_profile_enabled() or profile_prefix is None:
'''
    gate_custom = '''        if allow_inplace:
            return indexed_gate_bf16_(x, gate, other, indices)
        return indexed_gate_bf16(x, gate, other, indices)
    if (
        _legacy910_modulation_custom_op_enabled()
        and legacy910_indices is not None
        and tuple(x.shape)
        == (_MODULATION_PRODUCTION_TOKENS, _MODULATION_PRODUCTION_HIDDEN)
    ):
        _load_legacy910_modulation_custom_op()
        _require_legacy910_modulation_tensor(
            x,
            name="residual",
            dtype=torch.float32,
            shape=(_MODULATION_PRODUCTION_TOKENS, _MODULATION_PRODUCTION_HIDDEN),
        )
        _require_legacy910_modulation_tensor(
            gate,
            name="gate",
            dtype=torch.float16,
            shape=(
                _MODULATION_PRODUCTION_PARAM_ROWS,
                _MODULATION_PRODUCTION_HIDDEN,
            ),
        )
        _require_legacy910_modulation_tensor(
            other,
            name="other",
            dtype=torch.float16,
            shape=(_MODULATION_PRODUCTION_TOKENS, _MODULATION_PRODUCTION_HIDDEN),
        )
        _require_legacy910_modulation_tensor(
            legacy910_indices,
            name="indices",
            dtype=torch.int32,
            shape=(_MODULATION_PRODUCTION_PADDED_TOKENS,),
        )
        if dtype != torch.float32:
            raise RuntimeError(
                "legacy d801 gated residual output must remain FP32"
            )
        return torch.ops.h3_legacy910.gate_residual_production(
            x, gate, other, legacy910_indices
        )
    if not _modulation_profile_enabled() or profile_prefix is None:
'''
    replace_one(gate_marker, gate_custom, "gate dispatch")

    replace_one(
        '''        x = x.view(m * self.modality_num, self.expand_ratio * self.hidden_size)
        return tuple(x.chunk(self.expand_ratio, dim=-1))
''',
        '''        x = x.view(m * self.modality_num, self.expand_ratio * self.hidden_size)
        return _pack_legacy910_modulation_params(
            tuple(x.chunk(self.expand_ratio, dim=-1))
        )
''',
        "projected parameter packing",
    )
    replace_one(
        '''        params = self.block_params[cache_plan_index, :num_timesteps, index]
        params = params.reshape(-1, 6, self.hidden_size)
        return tuple(params.unbind(dim=1))
''',
        '''        params = self.block_params[cache_plan_index, :num_timesteps, index]
        params = params.reshape(-1, 6, self.hidden_size)
        return _pack_legacy910_modulation_params(tuple(params.unbind(dim=1)))
''',
        "cached parameter packing",
    )
    replace_one(
        '''        ring_active: bool = False,
        adaln_params: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
''',
        '''        ring_active: bool = False,
        adaln_params: tuple[torch.Tensor, ...] | None = None,
        legacy910_modulation_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
''',
        "block signature",
    )
    replace_one(
        '''        tracker = get_rank_work_tracker()
        with tracker.timed(tracker.profile_key(self.prefix, "adaln_proj")):
''',
        '''        tracker = get_rank_work_tracker()
        if (
            _legacy910_modulation_custom_op_enabled()
            and tuple(x.shape)
            == (_MODULATION_PRODUCTION_TOKENS, _MODULATION_PRODUCTION_HIDDEN)
            and legacy910_modulation_indices is None
        ):
            raise RuntimeError(
                "legacy d801 MiniMaxH3DiTBlock requires padded request indices "
                "for the production modulation custom op"
            )
        with tracker.timed(tracker.profile_key(self.prefix, "adaln_proj")):
''',
        "block production indices guard",
    )
    for old, new, label in (
        (
            '''                profile_prefix=tracker.profile_key(self.prefix, "modulate_msa"),
''',
            '''                profile_prefix=tracker.profile_key(self.prefix, "modulate_msa"),
                legacy910_indices=legacy910_modulation_indices,
''',
            "modulate msa indices",
        ),
        (
            '''                profile_prefix=tracker.profile_key(self.prefix, "gate_msa"),
''',
            '''                profile_prefix=tracker.profile_key(self.prefix, "gate_msa"),
                legacy910_indices=legacy910_modulation_indices,
''',
            "gate msa indices",
        ),
        (
            '''                profile_prefix=tracker.profile_key(self.prefix, "modulate_mlp"),
''',
            '''                profile_prefix=tracker.profile_key(self.prefix, "modulate_mlp"),
                legacy910_indices=legacy910_modulation_indices,
''',
            "modulate mlp indices",
        ),
        (
            '''                profile_prefix=tracker.profile_key(self.prefix, "gate_mlp"),
''',
            '''                profile_prefix=tracker.profile_key(self.prefix, "gate_mlp"),
                legacy910_indices=legacy910_modulation_indices,
''',
            "gate mlp indices",
        ),
    ):
        replace_one(old, new, label)

    init_marker = '''        self._resolved_attention_backend: AttentionBackendEnum | None = None
        self._mark_missing_params_required()

    def set_cache_dit_input_preservation(self, enabled: bool) -> None:
'''
    init_custom = '''        # Request timestep planning reuses one block_combined tensor per row
        # pattern. Keep the 576-byte padded form alongside that source tensor
        # so all 50 forwards reuse it without a per-step D2H scan or copy.
        self._legacy910_modulation_indices_cache: dict[
            int, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._resolved_attention_backend: AttentionBackendEnum | None = None
        self._mark_missing_params_required()

    def _legacy910_modulation_indices(
        self, indices: torch.Tensor
    ) -> torch.Tensor | None:
        if not _legacy910_modulation_custom_op_enabled():
            return None
        # The current TIK ABI is intentionally static and has only been
        # proven for the R44 production row count.  Other valid H3 shapes
        # (including the forced-synthetic warmup) must retain the original
        # eager expression instead of turning an opt-in optimization into a
        # service-wide shape restriction.
        if tuple(indices.shape) != (_MODULATION_PRODUCTION_TOKENS,):
            return None
        cache_key = id(indices)
        cached = self._legacy910_modulation_indices_cache.get(cache_key)
        if cached is not None and cached[0] is indices:
            return cached[1]
        if len(self._legacy910_modulation_indices_cache) >= 16:
            self._legacy910_modulation_indices_cache.clear()
        padded = _prepare_legacy910_modulation_indices(indices)
        self._legacy910_modulation_indices_cache[cache_key] = (indices, padded)
        return padded

    def set_cache_dit_input_preservation(self, enabled: bool) -> None:
'''
    replace_one(init_marker, init_custom, "model cache")

    combined_marker = '''            block_combined = torch.add(
                block_token_tags,
                block_inverse,
                alpha=MINIMAX_H3_ADALN_MODALITY_NUM,
            )
        if audio_parity_payload is not None:
'''
    combined_custom = '''            block_combined = torch.add(
                block_token_tags,
                block_inverse,
                alpha=MINIMAX_H3_ADALN_MODALITY_NUM,
            )
        legacy910_modulation_indices = self._legacy910_modulation_indices(
            block_combined
        )
        if audio_parity_payload is not None:
'''
    replace_one(combined_marker, combined_custom, "request index cache")
    replace_one(
        '''                        else block_adaln_params[index]
                    ),
                )
''',
        '''                        else block_adaln_params[index]
                    ),
                    legacy910_modulation_indices=legacy910_modulation_indices,
                )
''',
        "block dispatch",
    )

    return text


def _patch_h3_modulation_custom_op() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_modulation_custom_op_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 legacy d801 modulation custom op")
    else:
        print("MiniMax H3 legacy d801 modulation custom op already patched")


def _patch_h3_dit_outer_step_profile() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_dit_outer_step_profile_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 outer step profiler")
    else:
        print("MiniMax H3 outer step profiler already patched")


def _patch_h3_embed_step_profile_source(text: str) -> str:
    """Split the steady-state embed envelope without changing its math."""
    marker = 'tracker.step_timed("dit.embed.positions_to_device")'
    if marker in text:
        return text

    tracker_marker = '''        Returns (decoder_input [S_local, H] bf16, t_emb [M, t_dim] fp32).
        """
'''
    tracker_new = tracker_marker + "        tracker = get_rank_work_tracker()\n"
    if text.count(tracker_marker) != 1:
        raise RuntimeError("MiniMax H3 embed tracker marker not found exactly once")
    text = text.replace(tracker_marker, tracker_new, 1)

    def wrap_block(
        source: str,
        start_marker: str,
        end_marker: str,
        name: str,
    ) -> str:
        if source.count(start_marker) != 1 or source.count(end_marker) != 1:
            raise RuntimeError(
                f"MiniMax H3 embed segment marker drifted for {name}"
            )
        start = source.index(start_marker)
        end = source.index(end_marker, start)
        block = source[start:end]
        indented = "".join(
            ("    " + line) if line.strip() else line
            for line in block.splitlines(keepends=True)
        )
        wrapped = f'        with tracker.step_timed("{name}"):\n{indented}'
        return source[:start] + wrapped + source[end:]

    for start_marker, end_marker, name in (
        (
            "        # BCG pads the prompt tensor only to stabilize its input signature.\n",
            "\n\n        local_seq_len = row_stop - row_start\n",
            "dit.embed.text_prepare",
        ),
        (
            "        local_seq_len = row_stop - row_start\n",
            "\n\n        write_rows = embeddings.index_copy_ if trusted_layout else embeddings.index_add_\n",
            "dit.embed.layout_alloc",
        ),
        (
            "        write_rows = embeddings.index_copy_ if trusted_layout else embeddings.index_add_\n",
            "\n\n        # latent embedders stay fp32; only rows owned by this SP rank are\n",
            "dit.embed.text_scatter",
        ),
        (
            "        if img_row_ids.numel():\n",
            "\n\n        if audio_row_ids.numel():\n",
            "dit.embed.video",
        ),
        (
            "        if audio_row_ids.numel():\n",
            "\n\n        t_emb = self._time_embedding(unique_timesteps)\n",
            "dit.embed.audio",
        ),
    ):
        text = wrap_block(text, start_marker, end_marker, name)

    timestep_old = "        t_emb = self._time_embedding(unique_timesteps)\n"
    timestep_new = '''        with tracker.step_timed("dit.embed.timestep"):
            t_emb = self._time_embedding(unique_timesteps)
'''
    if text.count(timestep_old) != 1:
        raise RuntimeError("MiniMax H3 embed timestep marker not found exactly once")
    text = text.replace(timestep_old, timestep_new, 1)

    outer_old = '''            self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
            img_pos = img_pos.to(device)
            audio_pos = audio_pos.to(device)
            text_pos = text_pos.to(device)
'''
    outer_new = '''            with tracker.step_timed("dit.embed.materialize_weights"):
                self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
            with tracker.step_timed("dit.embed.positions_to_device"):
                img_pos = img_pos.to(device)
                audio_pos = audio_pos.to(device)
                text_pos = text_pos.to(device)
'''
    if text.count(outer_old) != 1:
        raise RuntimeError("MiniMax H3 embed outer marker not found exactly once")
    return text.replace(outer_old, outer_new, 1)


def _patch_h3_embed_step_profile() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_embed_step_profile_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 embed step profiler")
    else:
        print("MiniMax H3 embed step profiler already patched")


def _patch_h3_video_projection_profile_source(text: str) -> str:
    """Expose the video projection GEMM/gather split without changing math."""
    final_marker = 'tracker.step_timed("dit.embed.video.scatter_only")'
    if final_marker in text:
        return text

    previous_cast_scatter = '''                with tracker.step_timed("dit.embed.video.cast_scatter"):
                    write_rows(
                        0,
                        img_row_ids,
                        video_embed.to(_BF16_DTYPE),
                    )
'''
    if text.count(previous_cast_scatter) == 1:
        split_cast_scatter = '''                with tracker.step_timed("dit.embed.video.cast_only"):
                    video_embed_runtime = video_embed.to(_BF16_DTYPE)
                with tracker.step_timed("dit.embed.video.scatter_only"):
                    write_rows(
                        0,
                        img_row_ids,
                        video_embed_runtime,
                    )
                del video_embed_runtime
'''
        return text.replace(previous_cast_scatter, split_cast_scatter, 1)

    marker = 'tracker.step_timed("dit.embed.video.tp_all_gather")'
    if marker in text:
        raise RuntimeError(
            "MiniMax H3 video projection cast/scatter marker not found exactly once"
        )

    projection_old = '''        self.video_patch_proj = ColumnParallelLinear(
            arch.latents_dim
            * arch.patch_size[0]
            * arch.patch_size[1]
            * arch.patch_size[2],
            arch.hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix="video_patch_proj",
        )
'''
    projection_new = '''        self.video_patch_proj = ColumnParallelLinear(
            arch.latents_dim
            * arch.patch_size[0]
            * arch.patch_size[1]
            * arch.patch_size[2],
            arch.hidden_size,
            bias=True,
            # Gather explicitly in _embed so the legacy d801 profiler can
            # separate the local FP32 GEMM from the large TP activation
            # collective without changing either operation or its order.
            gather_output=False,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix="video_patch_proj",
        )
'''
    if text.count(projection_old) != 1:
        raise RuntimeError(
            "MiniMax H3 video projection constructor marker not found exactly once"
        )
    text = text.replace(projection_old, projection_new, 1)

    forward_old_multiline = '''        with tracker.step_timed("dit.embed.video"):
            if img_row_ids.numel():
                x_rows = (
                    x.view(-1, x.shape[-1])
                    .index_select(0, img_global_ids)
                    .to(_FP32_DTYPE)
                )
                video_embed, _ = self.video_patch_proj(x_rows)
                write_rows(
                    0,
                    img_row_ids,
                    video_embed.to(_BF16_DTYPE),
                )
'''
    forward_old_compact = '''        with tracker.step_timed("dit.embed.video"):
            if img_row_ids.numel():
                x_rows = (
                    x.view(-1, x.shape[-1]).index_select(0, img_global_ids).to(_FP32_DTYPE)
                )
                video_embed, _ = self.video_patch_proj(x_rows)
                write_rows(
                    0,
                    img_row_ids,
                    video_embed.to(_BF16_DTYPE),
                )
'''
    forward_new = '''        with tracker.step_timed("dit.embed.video"):
            if img_row_ids.numel():
                with tracker.step_timed("dit.embed.video.prepare_rows"):
                    x_rows = (
                        x.view(-1, x.shape[-1])
                        .index_select(0, img_global_ids)
                        .to(_FP32_DTYPE)
                    )
                with tracker.step_timed("dit.embed.video.local_gemm"):
                    video_embed_local, _ = self.video_patch_proj(x_rows)
                with tracker.step_timed("dit.embed.video.tp_all_gather"):
                    video_embed = tensor_model_parallel_all_gather(
                        video_embed_local,
                        tp_group=self.video_patch_proj.tp_group,
                    )
                with tracker.step_timed("dit.embed.video.cast_only"):
                    video_embed_runtime = video_embed.to(_BF16_DTYPE)
                with tracker.step_timed("dit.embed.video.scatter_only"):
                    write_rows(
                        0,
                        img_row_ids,
                        video_embed_runtime,
                    )
                del video_embed_runtime
'''
    forward_matches = [
        candidate
        for candidate in (forward_old_multiline, forward_old_compact)
        if text.count(candidate) == 1
    ]
    if len(forward_matches) != 1:
        raise RuntimeError(
            "MiniMax H3 video projection forward marker not found exactly once"
        )
    return text.replace(forward_matches[0], forward_new, 1)


def _patch_h3_video_projection_profile() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_video_projection_profile_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 video projection profiler")
    else:
        print("MiniMax H3 video projection profiler already patched")


def _patch_h3_contiguous_video_layout_source(text: str) -> str:
    """Prove one or more ordered contiguous video row segments on the host."""
    if '"img_row_slices"' in text:
        return text

    local_ids_old = '''    def local_ids(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        source_ids = torch.nonzero(
            (pos >= row_start) & (pos < row_stop),
            as_tuple=False,
        ).view(-1)
        return source_ids.to(device), pos.index_select(0, source_ids).to(device)
'''
    local_rows_single = '''    def local_rows(
        pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        source_ids = torch.nonzero(
            (pos >= row_start) & (pos < row_stop),
            as_tuple=False,
        ).view(-1)
        global_ids = pos.index_select(0, source_ids)
        row_ids = global_ids - row_start
        slice_start = -1
        slice_stop = -1
        row_count = int(row_ids.numel())
        if row_count:
            candidate_start = int(row_ids[0].item())
            candidate_stop = candidate_start + row_count
            expected = torch.arange(
                candidate_start,
                candidate_stop,
                dtype=row_ids.dtype,
                device=row_ids.device,
            )
            if torch.equal(row_ids, expected):
                slice_start = candidate_start
                slice_stop = candidate_stop
        return global_ids.to(device), row_ids.to(device), slice_start, slice_stop
'''
    local_rows_new = '''    def local_rows(
        pos: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[tuple[int, int, int, int], ...],
    ]:
        source_ids = torch.nonzero(
            (pos >= row_start) & (pos < row_stop),
            as_tuple=False,
        ).view(-1)
        global_ids = pos.index_select(0, source_ids)
        row_ids = global_ids - row_start
        row_count = int(row_ids.numel())
        row_slices: tuple[tuple[int, int, int, int], ...] = ()
        if row_count:
            if row_count == 1:
                boundaries: list[int] = []
                strictly_increasing = True
            else:
                deltas = row_ids[1:] - row_ids[:-1]
                strictly_increasing = not bool((deltas <= 0).any().item())
                boundaries = (
                    (torch.nonzero(deltas != 1, as_tuple=False).view(-1) + 1)
                    .cpu()
                    .tolist()
                    if strictly_increasing
                    else []
                )
            if strictly_increasing:
                source_starts = [0, *boundaries]
                source_stops = [*boundaries, row_count]
                row_slices = tuple(
                    (
                        source_start,
                        source_stop,
                        int(row_ids[source_start].item()),
                        int(row_ids[source_stop - 1].item()) + 1,
                    )
                    for source_start, source_stop in zip(
                        source_starts, source_stops, strict=True
                    )
                )
        return global_ids.to(device), row_ids.to(device), row_slices
'''
    if text.count(local_ids_old) == 1:
        text = text.replace(local_ids_old, local_rows_new, 1)
    elif text.count(local_rows_single) == 1:
        text = text.replace(local_rows_single, local_rows_new, 1)
    else:
        raise RuntimeError("MiniMax H3 contiguous video local-ids marker not found")

    layout_old = '''    _, img_global_ids = local_ids(img_pos)
    _, audio_global_ids = local_ids(audio_pos)
    return {
        "text_source_start": text_source_start,
        "text_source_stop": text_source_stop,
        "img_global_ids": img_global_ids,
        "img_row_ids": img_global_ids - row_start,
        "audio_global_ids": audio_global_ids,
        "audio_row_ids": audio_global_ids - row_start,
    }
'''
    layout_single = '''    img_global_ids, img_row_ids, img_slice_start, img_slice_stop = local_rows(img_pos)
    audio_global_ids, audio_row_ids, _, _ = local_rows(audio_pos)
    if img_slice_start >= 0:
        text_rows = text_source_stop - text_source_start
        img_global_start = row_start + img_slice_start
        img_global_stop = row_start + img_slice_stop
        overlaps_text = img_slice_start < text_rows
        overlaps_audio = bool(
            (
                (audio_pos >= img_global_start)
                & (audio_pos < img_global_stop)
            ).any().item()
        )
        if overlaps_text or overlaps_audio:
            img_slice_start = -1
            img_slice_stop = -1
    return {
        "text_source_start": text_source_start,
        "text_source_stop": text_source_stop,
        "img_global_ids": img_global_ids,
        "img_row_ids": img_row_ids,
        "img_row_slice_start": img_slice_start,
        "img_row_slice_stop": img_slice_stop,
        "audio_global_ids": audio_global_ids,
        "audio_row_ids": audio_row_ids,
    }
'''
    layout_new = '''    img_global_ids, img_row_ids, img_row_slices = local_rows(img_pos)
    audio_global_ids, audio_row_ids, _ = local_rows(audio_pos)
    if img_row_slices:
        text_rows = text_source_stop - text_source_start
        for _, _, slice_start, slice_stop in img_row_slices:
            img_global_start = row_start + slice_start
            img_global_stop = row_start + slice_stop
            overlaps_text = slice_start < text_rows
            overlaps_audio = bool(
                (
                    (audio_pos >= img_global_start)
                    & (audio_pos < img_global_stop)
                ).any().item()
            )
            if overlaps_text or overlaps_audio:
                img_row_slices = ()
                break
    img_slice_start = img_row_slices[0][2] if len(img_row_slices) == 1 else -1
    img_slice_stop = img_row_slices[0][3] if len(img_row_slices) == 1 else -1
    return {
        "text_source_start": text_source_start,
        "text_source_stop": text_source_stop,
        "img_global_ids": img_global_ids,
        "img_row_ids": img_row_ids,
        "img_row_slices": img_row_slices,
        "img_row_slice_start": img_slice_start,
        "img_row_slice_stop": img_slice_stop,
        "audio_global_ids": audio_global_ids,
        "audio_row_ids": audio_row_ids,
    }
'''
    if text.count(layout_old) == 1:
        return text.replace(layout_old, layout_new, 1)
    if text.count(layout_single) == 1:
        return text.replace(layout_single, layout_new, 1)
    else:
        raise RuntimeError("MiniMax H3 contiguous video layout marker not found")


def _patch_h3_video_slice_copy_source(text: str) -> str:
    """Use slice copy for host-proven ordered contiguous row segments."""
    if "img_row_slices: tuple" in text:
        return text

    layout_if_old = '''            if local_embedding_layout is None:
'''
    layout_if_single = '''            img_row_slice_start = -1
            img_row_slice_stop = -1
            if local_embedding_layout is None:
'''
    layout_if_new = '''            img_row_slice_start = -1
            img_row_slice_stop = -1
            img_row_slices: tuple[tuple[int, int, int, int], ...] = ()
            if local_embedding_layout is None:
'''
    if text.count(layout_if_single) == 1:
        text = text.replace(layout_if_single, layout_if_new, 1)
    elif text.count(layout_if_old) == 1:
        text = text.replace(layout_if_old, layout_if_new, 1)
    else:
        raise RuntimeError("MiniMax H3 video slice default marker not found")

    layout_values_old = '''                img_global_ids = local_embedding_layout["img_global_ids"]
                img_row_ids = local_embedding_layout["img_row_ids"]
                audio_global_ids = local_embedding_layout["audio_global_ids"]
                audio_row_ids = local_embedding_layout["audio_row_ids"]
'''
    layout_values_single = '''                img_global_ids = local_embedding_layout["img_global_ids"]
                img_row_ids = local_embedding_layout["img_row_ids"]
                img_row_slice_start = int(
                    local_embedding_layout.get("img_row_slice_start", -1)
                )
                img_row_slice_stop = int(
                    local_embedding_layout.get("img_row_slice_stop", -1)
                )
                audio_global_ids = local_embedding_layout["audio_global_ids"]
                audio_row_ids = local_embedding_layout["audio_row_ids"]

            use_video_slice_copy = (
                trusted_layout
                and os.getenv("H3_910_VIDEO_EMBED_SLICE_COPY", "0") == "1"
                and img_row_slice_start >= 0
                and img_row_slice_stop - img_row_slice_start
                == int(img_row_ids.numel())
            )
            tracker.diagnostic_once(
                "dit.embed.video.scatter_layout",
                {
                    "trusted_layout": trusted_layout,
                    "contiguous": img_row_slice_start >= 0,
                    "slice_copy_enabled": use_video_slice_copy,
                    "row_count": int(img_row_ids.numel()),
                    "slice_start": img_row_slice_start,
                    "slice_stop": img_row_slice_stop,
                },
            )
'''
    layout_values_new = '''                img_global_ids = local_embedding_layout["img_global_ids"]
                img_row_ids = local_embedding_layout["img_row_ids"]
                img_row_slices = tuple(
                    tuple(int(value) for value in item)
                    for item in local_embedding_layout.get("img_row_slices", ())
                )
                img_row_slice_start = int(
                    local_embedding_layout.get("img_row_slice_start", -1)
                )
                img_row_slice_stop = int(
                    local_embedding_layout.get("img_row_slice_stop", -1)
                )
                audio_global_ids = local_embedding_layout["audio_global_ids"]
                audio_row_ids = local_embedding_layout["audio_row_ids"]

            use_video_slice_copy = (
                trusted_layout
                and os.getenv("H3_910_VIDEO_EMBED_SLICE_COPY", "0") == "1"
                and bool(img_row_slices)
                and sum(item[1] - item[0] for item in img_row_slices)
                == int(img_row_ids.numel())
            )
            tracker.diagnostic_once(
                "dit.embed.video.scatter_layout",
                {
                    "trusted_layout": trusted_layout,
                    "contiguous": img_row_slice_start >= 0,
                    "segment_count": len(img_row_slices),
                    "segmented": len(img_row_slices) > 1,
                    "slice_copy_enabled": use_video_slice_copy,
                    "row_count": int(img_row_ids.numel()),
                    "slice_start": img_row_slice_start,
                    "slice_stop": img_row_slice_stop,
                    "slices": [list(item) for item in img_row_slices],
                },
            )
'''
    if text.count(layout_values_single) == 1:
        text = text.replace(layout_values_single, layout_values_new, 1)
    elif text.count(layout_values_old) == 1:
        text = text.replace(layout_values_old, layout_values_new, 1)
    else:
        raise RuntimeError("MiniMax H3 video slice layout-values marker not found")

    scatter_old = '''                with tracker.step_timed("dit.embed.video.scatter_only"):
                    write_rows(
                        0,
                        img_row_ids,
                        video_embed_runtime,
                    )
'''
    scatter_single = '''                with tracker.step_timed("dit.embed.video.scatter_only"):
                    if use_video_slice_copy:
                        embeddings[
                            img_row_slice_start:img_row_slice_stop
                        ].copy_(video_embed_runtime)
                    else:
                        write_rows(
                            0,
                            img_row_ids,
                            video_embed_runtime,
                        )
'''
    scatter_new = '''                with tracker.step_timed("dit.embed.video.scatter_only"):
                    if use_video_slice_copy:
                        for (
                            source_start,
                            source_stop,
                            slice_start,
                            slice_stop,
                        ) in img_row_slices:
                            embeddings[slice_start:slice_stop].copy_(
                                video_embed_runtime[source_start:source_stop]
                            )
                    else:
                        write_rows(
                            0,
                            img_row_ids,
                            video_embed_runtime,
                        )
'''
    if text.count(scatter_single) == 1:
        return text.replace(scatter_single, scatter_new, 1)
    if text.count(scatter_old) == 1:
        return text.replace(scatter_old, scatter_new, 1)
    else:
        raise RuntimeError("MiniMax H3 video slice scatter marker not found")


def _patch_h3_video_slice_copy() -> None:
    denoise_path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/denoise_loop.py"
    )
    model_path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    denoise_original = denoise_path.read_text(encoding="utf-8")
    model_original = model_path.read_text(encoding="utf-8")
    denoise_patched = _patch_h3_contiguous_video_layout_source(denoise_original)
    model_patched = _patch_h3_video_slice_copy_source(model_original)
    if denoise_patched != denoise_original:
        denoise_path.write_text(denoise_patched, encoding="utf-8")
    if model_patched != model_original:
        model_path.write_text(model_patched, encoding="utf-8")
    if denoise_patched != denoise_original or model_patched != model_original:
        print("patched opt-in MiniMax H3 contiguous video slice copy")
    else:
        print("MiniMax H3 contiguous video slice copy already patched")


def _patch_h3_audio_slice_layout_source(text: str) -> str:
    """Extend the host-proven packed-row layout to audio segments."""
    if '"audio_row_slices"' in text:
        required = (
            "audio_global_ids, audio_row_ids, audio_row_slices = local_rows(audio_pos)",
            "overlaps_video",
        )
        if not all(item in text for item in required):
            raise RuntimeError("partial MiniMax H3 audio slice layout patch")
        return text

    audio_rows_old = "    audio_global_ids, audio_row_ids, _ = local_rows(audio_pos)\n"
    audio_rows_new = (
        "    audio_global_ids, audio_row_ids, audio_row_slices = "
        "local_rows(audio_pos)\n"
    )
    if text.count(audio_rows_old) != 1:
        raise RuntimeError("MiniMax H3 audio slice local-rows marker not found")
    text = text.replace(audio_rows_old, audio_rows_new, 1)

    validation_marker = '''    img_slice_start = img_row_slices[0][2] if len(img_row_slices) == 1 else -1
'''
    validation = '''    if audio_row_slices:
        text_rows = text_source_stop - text_source_start
        for _, _, slice_start, slice_stop in audio_row_slices:
            audio_global_start = row_start + slice_start
            audio_global_stop = row_start + slice_stop
            overlaps_text = slice_start < text_rows
            overlaps_video = bool(
                (
                    (img_pos >= audio_global_start)
                    & (img_pos < audio_global_stop)
                ).any().item()
            )
            if overlaps_text or overlaps_video:
                audio_row_slices = ()
                break
    img_slice_start = img_row_slices[0][2] if len(img_row_slices) == 1 else -1
'''
    if text.count(validation_marker) != 1:
        raise RuntimeError("MiniMax H3 audio slice validation marker not found")
    text = text.replace(validation_marker, validation, 1)

    return_marker = '''        "audio_global_ids": audio_global_ids,
        "audio_row_ids": audio_row_ids,
'''
    return_new = '''        "audio_global_ids": audio_global_ids,
        "audio_row_ids": audio_row_ids,
        "audio_row_slices": audio_row_slices,
'''
    if text.count(return_marker) != 1:
        raise RuntimeError("MiniMax H3 audio slice return marker not found")
    return text.replace(return_marker, return_new, 1)


def _patch_h3_audio_slice_copy_source(text: str) -> str:
    """Use exact slice copies for host-proven ordered audio row segments."""
    if "H3_910_AUDIO_EMBED_SLICE_COPY" in text:
        required = (
            "audio_row_slices: tuple",
            '"dit.embed.audio.scatter_layout"',
            "audio_embed_runtime[source_start:source_stop]",
        )
        if not all(item in text for item in required):
            raise RuntimeError("partial MiniMax H3 audio slice copy patch")
        return text

    defaults_old = '''            img_row_slices: tuple[tuple[int, int, int, int], ...] = ()
            if local_embedding_layout is None:
'''
    defaults_new = '''            img_row_slices: tuple[tuple[int, int, int, int], ...] = ()
            audio_row_slices: tuple[tuple[int, int, int, int], ...] = ()
            if local_embedding_layout is None:
'''
    if text.count(defaults_old) != 1:
        raise RuntimeError("MiniMax H3 audio slice default marker not found")
    text = text.replace(defaults_old, defaults_new, 1)

    values_old = '''                audio_global_ids = local_embedding_layout["audio_global_ids"]
                audio_row_ids = local_embedding_layout["audio_row_ids"]

            use_video_slice_copy = (
'''
    values_new = '''                audio_global_ids = local_embedding_layout["audio_global_ids"]
                audio_row_ids = local_embedding_layout["audio_row_ids"]
                audio_row_slices = tuple(
                    tuple(int(value) for value in item)
                    for item in local_embedding_layout.get("audio_row_slices", ())
                )

            use_video_slice_copy = (
'''
    if text.count(values_old) != 1:
        raise RuntimeError("MiniMax H3 audio slice layout-values marker not found")
    text = text.replace(values_old, values_new, 1)

    diagnostic_marker = '''            tracker.diagnostic_once(
                "dit.embed.video.scatter_layout",
                {
                    "trusted_layout": trusted_layout,
                    "contiguous": img_row_slice_start >= 0,
                    "segment_count": len(img_row_slices),
                    "segmented": len(img_row_slices) > 1,
                    "slice_copy_enabled": use_video_slice_copy,
                    "row_count": int(img_row_ids.numel()),
                    "slice_start": img_row_slice_start,
                    "slice_stop": img_row_slice_stop,
                    "slices": [list(item) for item in img_row_slices],
                },
            )

        with tracker.step_timed("dit.embed.text_scatter"):
'''
    diagnostic_new = '''            tracker.diagnostic_once(
                "dit.embed.video.scatter_layout",
                {
                    "trusted_layout": trusted_layout,
                    "contiguous": img_row_slice_start >= 0,
                    "segment_count": len(img_row_slices),
                    "segmented": len(img_row_slices) > 1,
                    "slice_copy_enabled": use_video_slice_copy,
                    "row_count": int(img_row_ids.numel()),
                    "slice_start": img_row_slice_start,
                    "slice_stop": img_row_slice_stop,
                    "slices": [list(item) for item in img_row_slices],
                },
            )
            use_audio_slice_copy = (
                trusted_layout
                and os.getenv("H3_910_AUDIO_EMBED_SLICE_COPY", "0") == "1"
                and bool(audio_row_slices)
                and sum(item[1] - item[0] for item in audio_row_slices)
                == int(audio_row_ids.numel())
            )
            tracker.diagnostic_once(
                "dit.embed.audio.scatter_layout",
                {
                    "trusted_layout": trusted_layout,
                    "segment_count": len(audio_row_slices),
                    "segmented": len(audio_row_slices) > 1,
                    "slice_copy_enabled": use_audio_slice_copy,
                    "row_count": int(audio_row_ids.numel()),
                    "slices": [list(item) for item in audio_row_slices],
                },
            )

        with tracker.step_timed("dit.embed.text_scatter"):
'''
    if text.count(diagnostic_marker) != 1:
        raise RuntimeError("MiniMax H3 audio slice diagnostic marker not found")
    text = text.replace(diagnostic_marker, diagnostic_new, 1)

    audio_old = '''        with tracker.step_timed("dit.embed.audio"):
            if audio_row_ids.numel():
                audio_rows = (
                    audio_x.view(-1, audio_x.shape[-1])
                    .index_select(0, audio_global_ids)
                    .to(_FP32_DTYPE)
                )
                audio_embed, _ = self.audio_patch_proj(audio_rows)
                write_rows(
                    0,
                    audio_row_ids,
                    audio_embed.to(_BF16_DTYPE),
                )
'''
    audio_new = '''        with tracker.step_timed("dit.embed.audio"):
            if audio_row_ids.numel():
                audio_rows = (
                    audio_x.view(-1, audio_x.shape[-1])
                    .index_select(0, audio_global_ids)
                    .to(_FP32_DTYPE)
                )
                audio_embed, _ = self.audio_patch_proj(audio_rows)
                audio_embed_runtime = audio_embed.to(_BF16_DTYPE)
                with tracker.step_timed("dit.embed.audio.scatter_only"):
                    if use_audio_slice_copy:
                        for (
                            source_start,
                            source_stop,
                            slice_start,
                            slice_stop,
                        ) in audio_row_slices:
                            embeddings[slice_start:slice_stop].copy_(
                                audio_embed_runtime[source_start:source_stop]
                            )
                    else:
                        write_rows(
                            0,
                            audio_row_ids,
                            audio_embed_runtime,
                        )
                del audio_embed_runtime
'''
    if text.count(audio_old) != 1:
        raise RuntimeError("MiniMax H3 audio slice scatter marker not found")
    return text.replace(audio_old, audio_new, 1)


def _patch_h3_audio_slice_copy() -> None:
    denoise_path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/denoise_loop.py"
    )
    model_path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    denoise_original = denoise_path.read_text(encoding="utf-8")
    model_original = model_path.read_text(encoding="utf-8")
    denoise_patched = _patch_h3_audio_slice_layout_source(denoise_original)
    model_patched = _patch_h3_audio_slice_copy_source(model_original)
    if denoise_patched != denoise_original:
        denoise_path.write_text(denoise_patched, encoding="utf-8")
    if model_patched != model_original:
        model_path.write_text(model_patched, encoding="utf-8")
    if denoise_patched != denoise_original or model_patched != model_original:
        print("patched opt-in MiniMax H3 contiguous audio slice copy")
    else:
        print("MiniMax H3 contiguous audio slice copy already patched")


def _patch_h3_text_presentation_cache_source(text: str) -> str:
    """Cache exact Qwen presentation outputs in rank-local process memory."""
    if "H3_910_TEXT_PRESENTATION_CACHE" in text:
        required = (
            "_h3_text_cache_model_signature",
            "_h3_all_ranks_have_text_cache_entry",
            "H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES",
            "H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES",
            "get_tp_group().cpu_group",
            '"h3.text_presentation_cache"',
            "collective_hit",
            "tracker.text_presentation_cache_result(collective_hit)",
            "copy=True",
        )
        if all(marker in text for marker in required):
            return text
        current_without_evidence = tuple(
            marker
            for marker in required
            if marker != "tracker.text_presentation_cache_result(collective_hit)"
        )
        if all(marker in text for marker in current_without_evidence):
            diagnostic_marker = "        get_rank_work_tracker().diagnostic(\n"
            if text.count(diagnostic_marker) != 1:
                raise RuntimeError(
                    "MiniMax H3 text cache evidence migration marker not found"
                )
            return text.replace(
                diagnostic_marker,
                "        tracker = get_rank_work_tracker()\n"
                "        tracker.text_presentation_cache_result(collective_hit)\n"
                "        tracker.diagnostic(\n",
                1,
            )
        old_required = (
            "_h3_text_cache_model_signature",
            "_h3_all_ranks_have_text_cache_entry",
            "minimax-h3-presentation-cache-v2",
            '"h3.text_presentation_cache"',
            "dist.all_reduce(flag, op=dist.ReduceOp.MIN)",
        )
        if not all(marker in text for marker in old_required):
            raise RuntimeError("partial MiniMax H3 text presentation cache patch")
        old_import = '''import hashlib
import os
import time
from collections import OrderedDict

import torch
import torch.distributed as dist
'''
        if text.count(old_import) != 1:
            raise RuntimeError("old MiniMax H3 text cache import marker not found")
        text = text.replace(old_import, "import torch\n", 1)
        init_start = text.index("        self._h3_text_cache_enabled = (\n")
        init_end_marker = (
            "        self._h3_text_cache_last_model_signature: str | None = None\n"
        )
        init_end = text.index(init_end_marker, init_start) + len(init_end_marker)
        text = text[:init_start] + text[init_end:]
        methods_start = text.index("    def _h3_text_cache_model_signature(self) -> str:\n")
        methods_end = text.index(
            "    def _encode_from_plan(self, batch: Req, plan) -> None:\n",
            methods_start,
        )
        text = text[:methods_start] + text[methods_end:]
        text = text.replace(
            '''                        "hidden_states": self._h3_cached_encode_ids(
                            encode_ids, positive_ids
                        ),
''',
            '''                        "hidden_states": encode_ids(positive_ids),
''',
            1,
        )
        old_multimodal = '''        pos_hidden = self._h3_cached_encode_ids(
            encode_ids,
            pos_ids,
'''
        if text.count(old_multimodal) != 2:
            raise RuntimeError("old MiniMax H3 multimodal cache markers not found")
        text = text.replace(
            old_multimodal,
            '''        pos_hidden = encode_ids(
            pos_ids,
''',
            2,
        )
        return _patch_h3_text_presentation_cache_source(text)

    import_old = "import torch\n"
    import_new = '''import hashlib
import os
import time
from collections import OrderedDict

import torch
import torch.distributed as dist
'''
    if text.count(import_old) != 1:
        raise RuntimeError("MiniMax H3 text cache import marker not found")
    text = text.replace(import_old, import_new, 1)

    init_old = '''        self.processor = processor
'''
    init_new = '''        self.processor = processor
        self._h3_text_cache_enabled = (
            os.getenv("H3_910_TEXT_PRESENTATION_CACHE", "0") == "1"
        )
        try:
            self._h3_text_cache_capacity = int(
                os.getenv("H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES", "8")
            )
        except ValueError as exc:
            raise ValueError(
                "H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES must be an integer"
            ) from exc
        if not 1 <= self._h3_text_cache_capacity <= 32:
            raise ValueError(
                "H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES must be between 1 and 32"
            )
        try:
            self._h3_text_cache_max_bytes = int(
                os.getenv("H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES", "2147483648")
            )
            self._h3_text_cache_max_single_entry_bytes = int(
                os.getenv(
                    "H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES",
                    "536870912",
                )
            )
        except ValueError as exc:
            raise ValueError(
                "H3_910_TEXT_PRESENTATION_CACHE byte limits must be integers"
            ) from exc
        if not 1 <= self._h3_text_cache_max_bytes <= 17179869184:
            raise ValueError(
                "H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES must be between 1 and 17179869184"
            )
        if not (
            1
            <= self._h3_text_cache_max_single_entry_bytes
            <= self._h3_text_cache_max_bytes
        ):
            raise ValueError(
                "H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES must be between 1 and MAX_BYTES"
            )
        self._h3_text_cache: OrderedDict[
            str, tuple[torch.Tensor, str, int]
        ] = OrderedDict()
        self._h3_text_cache_bytes = 0
        self._h3_text_cache_hits = 0
        self._h3_text_cache_misses = 0
        self._h3_text_cache_evictions = 0
        self._h3_text_cache_oversize_bypasses = 0
        self._h3_text_cache_invalid_bypasses = 0
        self._h3_text_cache_corruptions = 0
        self._h3_text_cache_last_model_signature: str | None = None
'''
    if text.count(init_old) != 1:
        raise RuntimeError("MiniMax H3 text cache init marker not found")
    text = text.replace(init_old, init_new, 1)

    method_marker = '''    def _encode_from_plan(self, batch: Req, plan) -> None:
'''
    methods = '''    def _h3_text_cache_model_signature(self) -> str:
        digest = hashlib.sha256()
        digest.update(b"minimax-h3-text-model-signature-v1\\0")
        for env_name in (
            "H3_TP8_CHECKPOINT_ROOT",
            "H3_MODEL_VARIANT",
            "SGLANG_ASCEND_PROFILE",
        ):
            digest.update(env_name.encode("ascii"))
            digest.update(b"=")
            digest.update(os.getenv(env_name, "").encode("utf-8"))
            digest.update(b"\\0")
        for role, component in (
            ("text_encoder", self.text_encoder),
            ("tokenizer", self.tokenizer),
            ("processor", self.processor),
        ):
            digest.update(role.encode("ascii"))
            digest.update(b"\\0")
            component_type = type(component)
            digest.update(
                f"{component_type.__module__}.{component_type.__qualname__}".encode(
                    "utf-8"
                )
            )
            digest.update(str(id(component)).encode("ascii"))
            digest.update(repr(getattr(component, "name_or_path", None)).encode("utf-8"))
            named_parameters = getattr(component, "named_parameters", None)
            if callable(named_parameters):
                for name, tensor in named_parameters():
                    digest.update(name.encode("utf-8"))
                    digest.update(str(id(tensor)).encode("ascii"))
                    digest.update(str(getattr(tensor, "_version", -1)).encode("ascii"))
                    digest.update(str(tensor.dtype).encode("ascii"))
                    digest.update(str(tensor.device).encode("ascii"))
                    digest.update(repr(tuple(int(v) for v in tensor.shape)).encode("ascii"))
            named_buffers = getattr(component, "named_buffers", None)
            if callable(named_buffers):
                for name, tensor in named_buffers():
                    digest.update(name.encode("utf-8"))
                    digest.update(str(id(tensor)).encode("ascii"))
                    digest.update(str(getattr(tensor, "_version", -1)).encode("ascii"))
                    digest.update(str(tensor.dtype).encode("ascii"))
                    digest.update(str(tensor.device).encode("ascii"))
                    digest.update(repr(tuple(int(v) for v in tensor.shape)).encode("ascii"))
        return digest.hexdigest()

    def _h3_all_ranks_have_text_cache_entry(self, local_hit: bool) -> bool:
        if not dist.is_available() or not dist.is_initialized():
            return local_hit
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_tp_group,
        )

        control_group = get_tp_group().cpu_group
        if control_group is None:
            raise RuntimeError("text cache requires the TP Gloo control group")
        if dist.get_world_size(control_group) <= 1:
            return local_hit
        flag = torch.tensor([1 if local_hit else 0], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=control_group)
        return bool(flag.item())

    @staticmethod
    def _h3_hash_tensor(digest, name: str, tensor: torch.Tensor | None) -> None:
        digest.update(name.encode("utf-8"))
        digest.update(b"\\0")
        if tensor is None:
            digest.update(b"none")
            return
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"cache input {name} must be a Tensor or None")
        cpu = tensor.detach().to("cpu").contiguous()
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(repr(tuple(int(value) for value in cpu.shape)).encode("ascii"))
        digest.update(cpu.view(torch.uint8).numpy().tobytes())

    def _h3_text_cache_key(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
    ) -> str:
        digest = hashlib.sha256()
        digest.update(b"minimax-h3-presentation-cache-v2\\0")
        model_signature = self._h3_text_cache_model_signature()
        if (
            self._h3_text_cache_last_model_signature is not None
            and self._h3_text_cache_last_model_signature != model_signature
        ):
            self._h3_text_cache.clear()
            self._h3_text_cache_bytes = 0
        self._h3_text_cache_last_model_signature = model_signature
        digest.update(model_signature.encode("ascii"))
        for name, tensor in (
            ("input_ids", input_ids),
            ("pixel_values", pixel_values),
            ("image_grid_thw", image_grid_thw),
            ("pixel_values_videos", pixel_values_videos),
            ("video_grid_thw", video_grid_thw),
        ):
            self._h3_hash_tensor(digest, name, tensor)
        return digest.hexdigest()

    @staticmethod
    def _h3_text_cache_tensor_digest(tensor: torch.Tensor) -> str:
        cpu = tensor.detach().to("cpu").contiguous()
        digest = hashlib.sha256()
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(repr(tuple(int(value) for value in cpu.shape)).encode("ascii"))
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def _h3_cached_encode_ids(
        self,
        encode_ids,
        input_ids: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if not self._h3_text_cache_enabled:
            return encode_ids(input_ids, **kwargs)
        started = time.perf_counter()
        cache_key = self._h3_text_cache_key(input_ids, **kwargs)
        cached_entry = self._h3_text_cache.get(cache_key)
        local_available = cached_entry is not None
        if cached_entry is not None:
            cached_tensor, cached_digest, cached_bytes = cached_entry
            integrity_ok = (
                cached_bytes
                == int(cached_tensor.numel()) * int(cached_tensor.element_size())
                and cached_tensor.device.type == "cpu"
                and cached_tensor.is_contiguous()
                and int(cached_tensor.storage_offset()) == 0
                and self._h3_text_cache_tensor_digest(cached_tensor) == cached_digest
            )
            if not integrity_ok:
                self._h3_text_cache.pop(cache_key)
                self._h3_text_cache_bytes -= cached_bytes
                self._h3_text_cache_corruptions += 1
                cached_entry = None
                local_available = False
        collective_hit = self._h3_all_ranks_have_text_cache_entry(local_available)
        if collective_hit:
            if cached_entry is None:
                raise RuntimeError("collective text cache hit without a local entry")
            cached_tensor, cached_digest, cached_bytes = cached_entry
            self._h3_text_cache.pop(cache_key)
            self._h3_text_cache_hits += 1
            self._h3_text_cache[cache_key] = cached_entry
            output = cached_tensor.to(
                device=self.text_encoder.device,
                dtype=cached_tensor.dtype,
                non_blocking=True,
                copy=True,
            )
            cache_hit = True
        else:
            self._h3_text_cache_misses += 1
            output = encode_ids(input_ids, **kwargs)
            cached_tensor = output.detach().to("cpu").contiguous().clone()
            cached_bytes = int(cached_tensor.numel()) * int(cached_tensor.element_size())
            cached_digest = self._h3_text_cache_tensor_digest(cached_tensor)
            existing = self._h3_text_cache.pop(cache_key, None)
            if existing is not None:
                self._h3_text_cache_bytes -= existing[2]
            cacheable = (
                cached_tensor.device.type == "cpu"
                and cached_tensor.is_contiguous()
                and int(cached_tensor.storage_offset()) == 0
                and bool(torch.isfinite(cached_tensor).all().item())
            )
            if not cacheable:
                self._h3_text_cache_invalid_bypasses += 1
            elif cached_bytes > self._h3_text_cache_max_single_entry_bytes:
                self._h3_text_cache_oversize_bypasses += 1
            else:
                while self._h3_text_cache and (
                    len(self._h3_text_cache) >= self._h3_text_cache_capacity
                    or self._h3_text_cache_bytes + cached_bytes
                    > self._h3_text_cache_max_bytes
                ):
                    _, evicted = self._h3_text_cache.popitem(last=False)
                    self._h3_text_cache_bytes -= evicted[2]
                    self._h3_text_cache_evictions += 1
                self._h3_text_cache[cache_key] = (
                    cached_tensor,
                    cached_digest,
                    cached_bytes,
                )
                self._h3_text_cache_bytes += cached_bytes
            cache_hit = False
        from sglang.multimodal_gen.runtime.distributed.rank_work_tracker import (
            get_rank_work_tracker,
        )

        tracker = get_rank_work_tracker()
        tracker.text_presentation_cache_result(collective_hit)
        tracker.diagnostic(
            "h3.text_presentation_cache",
            {
                "enabled": True,
                "last_hit": cache_hit,
                "local_available": local_available,
                "collective_hit": collective_hit,
                "hits": self._h3_text_cache_hits,
                "misses": self._h3_text_cache_misses,
                "entries": len(self._h3_text_cache),
                "capacity": self._h3_text_cache_capacity,
                "bytes": self._h3_text_cache_bytes,
                "max_bytes": self._h3_text_cache_max_bytes,
                "max_single_entry_bytes": self._h3_text_cache_max_single_entry_bytes,
                "evictions": self._h3_text_cache_evictions,
                "oversize_bypasses": self._h3_text_cache_oversize_bypasses,
                "invalid_bypasses": self._h3_text_cache_invalid_bypasses,
                "corruptions": self._h3_text_cache_corruptions,
                "output_digest": cached_digest[:16],
                "key": cache_key[:16],
                "wall_ms": (time.perf_counter() - started) * 1000.0,
            },
        )
        return output

'''
    if text.count(method_marker) != 1:
        raise RuntimeError("MiniMax H3 text cache method marker not found")
    text = text.replace(method_marker, methods + method_marker, 1)

    text_only_old = '''                        "hidden_states": encode_ids(positive_ids),
'''
    text_only_new = '''                        "hidden_states": self._h3_cached_encode_ids(
                            encode_ids, positive_ids
                        ),
'''
    if text.count(text_only_old) != 1:
        raise RuntimeError("MiniMax H3 text-only cache marker not found")
    text = text.replace(text_only_old, text_only_new, 1)

    multimodal_old = '''        pos_hidden = encode_ids(
            pos_ids,
'''
    multimodal_new = '''        pos_hidden = self._h3_cached_encode_ids(
            encode_ids,
            pos_ids,
'''
    if text.count(multimodal_old) != 2:
        raise RuntimeError("MiniMax H3 multimodal text cache markers not found")
    return text.replace(multimodal_old, multimodal_new, 2)


def _patch_h3_visual_keyframe_cache_source(text: str) -> str:
    """Cache deterministic keyframe rows without perturbing request RNG state."""
    if "H3_910_KEYFRAME_ROWS_CACHE" in text:
        required = (
            "_h3_keyframe_cache_model_signature",
            "_h3_all_ranks_have_keyframe_cache_entry",
            "H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES",
            "H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES",
            "get_tp_group().cpu_group",
            '"h3.keyframe_rows_cache"',
            "collective_hit",
            "MINIMAX_H3_KEYFRAME_ENCODE_SEED",
            "MINIMAX_H3_KEYFRAME_PATCH_SIZE",
            "threading.RLock",
            "_h3_encode_keyframe_rows_preserving_rng",
            "keyframe_rows_cache_result",
            'condition_identity="fl2va_keyframe"',
            'condition_identity="ref2va_reference_image"',
        )
        if all(marker in text for marker in required):
            return text
        old_required = (
            "_h3_keyframe_cache_model_signature",
            "_h3_all_ranks_have_keyframe_cache_entry",
            "minimax-h3-keyframe-rows-cache-v2",
            '"h3.keyframe_rows_cache"',
            "dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=control_group)",
        )
        if not all(marker in text for marker in old_required):
            raise RuntimeError("partial MiniMax H3 keyframe rows cache patch")
        old_import = '''import hashlib
import os
import time
from collections import OrderedDict

import torch
import torch.distributed as dist
'''
        if text.count(old_import) != 1:
            raise RuntimeError("old MiniMax H3 keyframe cache import marker not found")
        text = text.replace(old_import, "import torch\n", 1)
        init_start = text.index("        self._h3_keyframe_cache_enabled = (\n")
        init_end_marker = (
            "        self._h3_keyframe_cache_last_model_signature: str | None = None\n"
        )
        init_end = text.index(init_end_marker, init_start) + len(init_end_marker)
        text = text[:init_start] + text[init_end:]
        methods_start = text.index(
            "    def _h3_keyframe_cache_model_signature(self) -> str:\n"
        )
        methods_end = text.index(
            "    def _encode_keyframes_from_plan(self, batch: Req, plan, routed) -> None:\n",
            methods_start,
        )
        text = text[:methods_start] + text[methods_end:]
        old_call = '''                rows = self._h3_cached_keyframe_rows(
                    minimax_h3_encode_keyframe_cond_rows,
                    image,
                )
'''
        new_call = '''                rows = minimax_h3_encode_keyframe_cond_rows(
                    self.video_vae,
                    image,
                    self.vae_arch_config,
                )
'''
        if text.count(old_call) != 1:
            raise RuntimeError("old MiniMax H3 keyframe cache call marker not found")
        text = text.replace(old_call, new_call, 1)
        old_reference_call = '''            rows = self._h3_cached_keyframe_rows(
                minimax_h3_encode_keyframe_cond_rows,
                image,
            )
'''
        new_reference_call = '''            rows = minimax_h3_encode_keyframe_cond_rows(
                self.video_vae,
                image,
                self.vae_arch_config,
            )
'''
        if text.count(old_reference_call) != 1:
            raise RuntimeError(
                "old MiniMax H3 reference image cache call marker not found"
            )
        text = text.replace(old_reference_call, new_reference_call, 1)
        return _patch_h3_visual_keyframe_cache_source(text)

    import_old = "import torch\n"
    import_new = '''import hashlib
import os
import threading
import time
from collections import OrderedDict

import torch
import torch.distributed as dist
'''
    if text.count(import_old) != 1:
        raise RuntimeError("MiniMax H3 visual cache import marker not found")
    text = text.replace(import_old, import_new, 1)

    init_old = '''        self.video_vae = video_vae
        self.vae_arch_config = vae_arch_config
'''
    init_new = '''        self.video_vae = video_vae
        self.vae_arch_config = vae_arch_config
        self._h3_keyframe_cache_enabled = (
            os.getenv("H3_910_KEYFRAME_ROWS_CACHE", "0") == "1"
        )
        try:
            self._h3_keyframe_cache_capacity = int(
                os.getenv("H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES", "32")
            )
        except ValueError as exc:
            raise ValueError(
                "H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES must be an integer"
            ) from exc
        if not 1 <= self._h3_keyframe_cache_capacity <= 128:
            raise ValueError(
                "H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES must be between 1 and 128"
            )
        try:
            self._h3_keyframe_cache_max_bytes = int(
                os.getenv("H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES", "1073741824")
            )
            self._h3_keyframe_cache_max_single_entry_bytes = int(
                os.getenv(
                    "H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES",
                    "134217728",
                )
            )
        except ValueError as exc:
            raise ValueError(
                "H3_910_KEYFRAME_ROWS_CACHE byte limits must be integers"
            ) from exc
        if not 1 <= self._h3_keyframe_cache_max_bytes <= 8589934592:
            raise ValueError(
                "H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES must be between 1 and 8589934592"
            )
        if not (
            1
            <= self._h3_keyframe_cache_max_single_entry_bytes
            <= self._h3_keyframe_cache_max_bytes
        ):
            raise ValueError(
                "H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES must be between 1 and MAX_BYTES"
            )
        self._h3_keyframe_cache: OrderedDict[
            str, tuple[torch.Tensor, str, int]
        ] = OrderedDict()
        self._h3_keyframe_cache_bytes = 0
        self._h3_keyframe_cache_hits = 0
        self._h3_keyframe_cache_misses = 0
        self._h3_keyframe_cache_evictions = 0
        self._h3_keyframe_cache_oversize_bypasses = 0
        self._h3_keyframe_cache_invalid_bypasses = 0
        self._h3_keyframe_cache_corruptions = 0
        self._h3_keyframe_cache_last_model_signature: str | None = None
        self._h3_keyframe_cache_lock = threading.RLock()
        self._h3_keyframe_cache_encoder_calls = 0
'''
    if text.count(init_old) != 1:
        raise RuntimeError("MiniMax H3 visual cache init marker not found")
    text = text.replace(init_old, init_new, 1)

    method_marker = '''    def _encode_keyframes_from_plan(self, batch: Req, plan, routed) -> None:
'''
    methods = '''    def _h3_keyframe_cache_model_signature(self) -> str:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.keyframe_encoding import (
            MINIMAX_H3_KEYFRAME_ENCODE_SEED,
            MINIMAX_H3_KEYFRAME_PATCH_SIZE,
        )

        digest = hashlib.sha256()
        digest.update(b"minimax-h3-keyframe-model-signature-v1\\0")
        for env_name in (
            "H3_TP8_CHECKPOINT_ROOT",
            "H3_MODEL_VARIANT",
            "SGLANG_ASCEND_PROFILE",
        ):
            digest.update(env_name.encode("ascii"))
            digest.update(b"=")
            digest.update(os.getenv(env_name, "").encode("utf-8"))
            digest.update(b"\\0")
        component_type = type(self.video_vae)
        digest.update(
            f"{component_type.__module__}.{component_type.__qualname__}".encode("utf-8")
        )
        digest.update(str(id(self.video_vae)).encode("ascii"))
        for name, tensor in self.video_vae.named_parameters():
            digest.update(name.encode("utf-8"))
            digest.update(str(id(tensor)).encode("ascii"))
            digest.update(str(getattr(tensor, "_version", -1)).encode("ascii"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(str(tensor.device).encode("ascii"))
            digest.update(repr(tuple(int(v) for v in tensor.shape)).encode("ascii"))
        for name, tensor in self.video_vae.named_buffers():
            digest.update(name.encode("utf-8"))
            digest.update(str(id(tensor)).encode("ascii"))
            digest.update(str(getattr(tensor, "_version", -1)).encode("ascii"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(str(tensor.device).encode("ascii"))
            digest.update(repr(tuple(int(v) for v in tensor.shape)).encode("ascii"))
        digest.update(repr(self.vae_arch_config).encode("utf-8"))
        digest.update(str(int(MINIMAX_H3_KEYFRAME_ENCODE_SEED)).encode("ascii"))
        digest.update(repr(tuple(MINIMAX_H3_KEYFRAME_PATCH_SIZE)).encode("ascii"))
        digest.update(b"vae-encode-fp32-use-fp16-latent-v1")
        return digest.hexdigest()

    def _h3_all_ranks_have_keyframe_cache_entry(self, local_hit: bool) -> bool:
        if not dist.is_available() or not dist.is_initialized():
            return local_hit
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_tp_group,
        )

        control_group = get_tp_group().cpu_group
        if control_group is None:
            raise RuntimeError("keyframe cache requires the TP Gloo control group")
        if dist.get_world_size(control_group) <= 1:
            return local_hit
        flag = torch.tensor([1 if local_hit else 0], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=control_group)
        return bool(flag.item())

    def _h3_keyframe_cache_key(
        self,
        image,
        condition_identity: str = "unspecified",
    ) -> str:
        digest = hashlib.sha256()
        digest.update(b"minimax-h3-keyframe-rows-cache-v3\\0")
        model_signature = self._h3_keyframe_cache_model_signature()
        if (
            self._h3_keyframe_cache_last_model_signature is not None
            and self._h3_keyframe_cache_last_model_signature != model_signature
        ):
            self._h3_keyframe_cache.clear()
            self._h3_keyframe_cache_bytes = 0
        self._h3_keyframe_cache_last_model_signature = model_signature
        digest.update(model_signature.encode("ascii"))
        digest.update(condition_identity.encode("utf-8"))
        digest.update(b"\\0")
        digest.update(str(image.mode).encode("ascii"))
        digest.update(repr(tuple(int(value) for value in image.size)).encode("ascii"))
        digest.update(image.tobytes())
        return digest.hexdigest()

    @staticmethod
    def _h3_keyframe_cache_tensor_digest(tensor: torch.Tensor) -> str:
        cpu = tensor.detach().to("cpu").contiguous()
        digest = hashlib.sha256()
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(repr(tuple(int(value) for value in cpu.shape)).encode("ascii"))
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def _h3_encode_keyframe_rows_preserving_rng(self, encode_rows, image):
        cpu_rng_state = torch.random.get_rng_state()
        npu = getattr(torch, "npu", None)
        npu_rng_state = None
        if npu is not None and npu.is_available():
            npu_rng_state = npu.get_rng_state()
        try:
            return encode_rows(self.video_vae, image, self.vae_arch_config)
        finally:
            torch.random.set_rng_state(cpu_rng_state)
            if npu_rng_state is not None:
                npu.set_rng_state(npu_rng_state)

    def _h3_cached_keyframe_rows(
        self,
        encode_rows,
        image,
        *,
        condition_identity: str = "unspecified",
    ) -> torch.Tensor:
        if not self._h3_keyframe_cache_enabled:
            return encode_rows(self.video_vae, image, self.vae_arch_config)
        started = time.perf_counter()
        cache_key = self._h3_keyframe_cache_key(image, condition_identity)
        with self._h3_keyframe_cache_lock:
            cached_entry = self._h3_keyframe_cache.get(cache_key)
            local_available = cached_entry is not None
            if cached_entry is not None:
                cached_tensor, cached_digest, cached_bytes = cached_entry
                integrity_ok = (
                    cached_bytes
                    == int(cached_tensor.numel()) * int(cached_tensor.element_size())
                    and cached_tensor.device.type == "cpu"
                    and cached_tensor.is_contiguous()
                    and int(cached_tensor.storage_offset()) == 0
                    and self._h3_keyframe_cache_tensor_digest(cached_tensor)
                    == cached_digest
                )
                if not integrity_ok:
                    self._h3_keyframe_cache.pop(cache_key)
                    self._h3_keyframe_cache_bytes -= cached_bytes
                    self._h3_keyframe_cache_corruptions += 1
                    cached_entry = None
                    local_available = False
        collective_hit = self._h3_all_ranks_have_keyframe_cache_entry(local_available)
        if collective_hit:
            if cached_entry is None:
                raise RuntimeError("collective keyframe cache hit without a local entry")
            cached_tensor, cached_digest, cached_bytes = cached_entry
            with self._h3_keyframe_cache_lock:
                self._h3_keyframe_cache.pop(cache_key, None)
                self._h3_keyframe_cache_hits += 1
                self._h3_keyframe_cache[cache_key] = cached_entry
            rows = cached_tensor.clone()
            cache_hit = True
        else:
            self._h3_keyframe_cache_misses += 1
            rows = self._h3_encode_keyframe_rows_preserving_rng(encode_rows, image)
            self._h3_keyframe_cache_encoder_calls += 1
            cached_tensor = rows.detach().to("cpu").contiguous().clone()
            cached_bytes = int(cached_tensor.numel()) * int(cached_tensor.element_size())
            cached_digest = self._h3_keyframe_cache_tensor_digest(cached_tensor)
            cacheable = (
                cached_tensor.device.type == "cpu"
                and cached_tensor.is_contiguous()
                and int(cached_tensor.storage_offset()) == 0
                and bool(torch.isfinite(cached_tensor).all().item())
            )
            if not cacheable:
                self._h3_keyframe_cache_invalid_bypasses += 1
            elif cached_bytes > self._h3_keyframe_cache_max_single_entry_bytes:
                self._h3_keyframe_cache_oversize_bypasses += 1
            else:
                with self._h3_keyframe_cache_lock:
                    existing = self._h3_keyframe_cache.pop(cache_key, None)
                    if existing is not None:
                        self._h3_keyframe_cache_bytes -= existing[2]
                    while self._h3_keyframe_cache and (
                        len(self._h3_keyframe_cache) >= self._h3_keyframe_cache_capacity
                        or self._h3_keyframe_cache_bytes + cached_bytes
                        > self._h3_keyframe_cache_max_bytes
                    ):
                        _, evicted = self._h3_keyframe_cache.popitem(last=False)
                        self._h3_keyframe_cache_bytes -= evicted[2]
                        self._h3_keyframe_cache_evictions += 1
                    self._h3_keyframe_cache[cache_key] = (
                        cached_tensor,
                        cached_digest,
                        cached_bytes,
                    )
                    self._h3_keyframe_cache_bytes += cached_bytes
            cache_hit = False
        from sglang.multimodal_gen.runtime.distributed.rank_work_tracker import (
            get_rank_work_tracker,
        )

        tracker = get_rank_work_tracker()
        tracker.keyframe_rows_cache_result(
            collective_hit,
            encoder_called=not cache_hit,
        )
        tracker.diagnostic(
            "h3.keyframe_rows_cache",
            {
                "enabled": True,
                "last_hit": cache_hit,
                "local_available": local_available,
                "collective_hit": collective_hit,
                "hits": self._h3_keyframe_cache_hits,
                "misses": self._h3_keyframe_cache_misses,
                "entries": len(self._h3_keyframe_cache),
                "capacity": self._h3_keyframe_cache_capacity,
                "bytes": self._h3_keyframe_cache_bytes,
                "max_bytes": self._h3_keyframe_cache_max_bytes,
                "max_single_entry_bytes": self._h3_keyframe_cache_max_single_entry_bytes,
                "evictions": self._h3_keyframe_cache_evictions,
                "oversize_bypasses": self._h3_keyframe_cache_oversize_bypasses,
                "invalid_bypasses": self._h3_keyframe_cache_invalid_bypasses,
                "corruptions": self._h3_keyframe_cache_corruptions,
                "encoder_calls": self._h3_keyframe_cache_encoder_calls,
                "condition_identity": condition_identity,
                "output_digest": cached_digest[:16],
                "key": cache_key[:16],
                "wall_ms": (time.perf_counter() - started) * 1000.0,
            },
        )
        return rows

'''
    if text.count(method_marker) != 1:
        raise RuntimeError("MiniMax H3 visual cache method marker not found")
    text = text.replace(method_marker, methods + method_marker, 1)

    keyframe_old = '''                rows = minimax_h3_encode_keyframe_cond_rows(
                    self.video_vae,
                    image,
                    self.vae_arch_config,
                )
'''
    keyframe_new = '''                rows = self._h3_cached_keyframe_rows(
                    minimax_h3_encode_keyframe_cond_rows,
                    image,
                    condition_identity="fl2va_keyframe",
                )
'''
    if text.count(keyframe_old) != 1:
        raise RuntimeError("MiniMax H3 keyframe row cache marker not found")
    text = text.replace(keyframe_old, keyframe_new, 1)

    reference_old = '''            rows = minimax_h3_encode_keyframe_cond_rows(
                self.video_vae,
                image,
                self.vae_arch_config,
            )
'''
    reference_new = '''            rows = self._h3_cached_keyframe_rows(
                minimax_h3_encode_keyframe_cond_rows,
                image,
                condition_identity="ref2va_reference_image",
            )
'''
    if text.count(reference_old) != 1:
        raise RuntimeError("MiniMax H3 reference image cache marker not found")
    return text.replace(reference_old, reference_new, 1)


def _patch_h3_stage_exact_caches() -> None:
    stage_root = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/stages"
    )
    text_path = stage_root / "text_encoding.py"
    visual_path = stage_root / "visual_encoding.py"
    text_original = text_path.read_text(encoding="utf-8")
    visual_original = visual_path.read_text(encoding="utf-8")
    text_patched = _patch_h3_text_presentation_cache_source(text_original)
    visual_patched = _patch_h3_visual_keyframe_cache_source(visual_original)
    if text_patched != text_original:
        text_path.write_text(text_patched, encoding="utf-8")
    if visual_patched != visual_original:
        visual_path.write_text(visual_patched, encoding="utf-8")
    if text_patched != text_original or visual_patched != visual_original:
        print("patched opt-in MiniMax H3 stage exact caches")
    else:
        print("MiniMax H3 stage exact caches already patched")


def _patch_h3_video_local_replication_source(text: str) -> str:
    """Replicate tiny TP projection shards without changing GEMM width."""
    if "H3_910_VIDEO_PATCH_LOCAL_REPLICATE" in text:
        eager_old = '''        if self.adaln_cache is not None:
            self.adaln_cache.load(self.video_patch_proj.weight.device)
        self._prepare_video_patch_local_replica()

    def _prepare_video_patch_local_replica(self) -> None:
'''
        eager_new = '''        if self.adaln_cache is not None:
            self.adaln_cache.load(self.video_patch_proj.weight.device)

    def _prepare_video_patch_local_replica(self) -> None:
'''
        if eager_old in text:
            text = text.replace(eager_old, eager_new, 1)
        lazy_old = '''            with tracker.step_timed("dit.embed.materialize_weights"):
                self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
            with tracker.step_timed("dit.embed.positions_to_device"):
'''
        lazy_new = '''            with tracker.step_timed("dit.embed.materialize_weights"):
                self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
                # post_load_weights still observes CPU tensors on this runtime.
                # All ranks reach this point with the projection shards resident
                # on their NPU, so the one-time HCCL replication belongs here.
                self._prepare_video_patch_local_replica()
            with tracker.step_timed("dit.embed.positions_to_device"):
'''
        if lazy_new in text:
            return text
        if text.count(lazy_old) != 1:
            raise RuntimeError("MiniMax H3 video replica lazy-init marker not found")
        return text.replace(lazy_old, lazy_new, 1)

    init_old = '''            prefix="video_patch_proj",
        )
        self.audio_patch_proj = ColumnParallelLinear(
'''
    init_new = '''            prefix="video_patch_proj",
        )
        # Optional legacy d801 fast path.  Each entry keeps the exact original
        # TP output-column shard shape so the per-shard FP32 GEMM contract does
        # not change.  These are deliberately plain tensors rather than model
        # buffers: the layerwise offload manager may release the source
        # parameter, while this roughly 1 MiB replicated cache stays resident.
        self._video_patch_replicated_weights: tuple[torch.Tensor, ...] | None = None
        self._video_patch_replicated_biases: tuple[torch.Tensor, ...] | None = None
        self._video_patch_replication_checked = False
        self.audio_patch_proj = ColumnParallelLinear(
'''
    if text.count(init_old) != 1:
        raise RuntimeError("MiniMax H3 video replica init marker not found")
    text = text.replace(init_old, init_new, 1)

    post_load_old = '''        if self.adaln_cache is not None:
            self.adaln_cache.load(self.video_patch_proj.weight.device)

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
'''
    post_load_new = '''        if self.adaln_cache is not None:
            self.adaln_cache.load(self.video_patch_proj.weight.device)

    def _prepare_video_patch_local_replica(self) -> None:
        """Replicate the eight small FP32 shards after device materialization."""
        if os.getenv("H3_910_VIDEO_PATCH_LOCAL_REPLICATE", "0") != "1":
            return
        if self._video_patch_replicated_weights is not None:
            return
        tp_size = get_tp_world_size()
        if tp_size != 8:
            raise RuntimeError(
                "H3 local video projection replication requires TP world size 8"
            )
        weight = self.video_patch_proj.weight
        bias = self.video_patch_proj.bias
        expected_rows = self.hidden_size // tp_size
        if (
            weight.device.type == "cpu"
            or bias is None
            or bias.device.type == "cpu"
            or weight.ndim != 2
            or weight.shape[0] != expected_rows
            or weight.dtype != _FP32_DTYPE
            or bias.ndim != 1
            or bias.shape[0] != expected_rows
            or bias.dtype != _FP32_DTYPE
        ):
            raise RuntimeError(
                "H3 local video projection replication requires materialized "
                "FP32 rank-local weight and bias shards"
            )
        with torch.no_grad():
            full_weight = tensor_model_parallel_all_gather(
                weight.detach(),
                dim=0,
                tp_group=self.video_patch_proj.tp_group,
            )
            full_bias = tensor_model_parallel_all_gather(
                bias.detach(),
                dim=0,
                tp_group=self.video_patch_proj.tp_group,
            )
            if full_weight.shape != (self.hidden_size, weight.shape[1]) or full_bias.shape != (
                self.hidden_size,
            ):
                raise RuntimeError(
                    "H3 local video projection replicated tensor shape mismatch"
                )
            # clone() is intentional: rank>0 slices are contiguous views with a
            # non-zero storage offset, which legacy d801 linear kernels reject.
            self._video_patch_replicated_weights = tuple(
                full_weight.narrow(0, rank * expected_rows, expected_rows).clone()
                for rank in range(tp_size)
            )
            self._video_patch_replicated_biases = tuple(
                full_bias.narrow(0, rank * expected_rows, expected_rows).clone()
                for rank in range(tp_size)
            )
        del full_weight, full_bias
        get_rank_work_tracker().diagnostic_once(
            "dit.embed.video.local_replication",
            {
                "enabled": True,
                "tp_size": tp_size,
                "shard_count": len(self._video_patch_replicated_weights),
                "rows_per_shard": expected_rows,
                "input_width": int(weight.shape[1]),
                "dtype": str(weight.dtype),
            },
        )

    def _project_video_with_local_replicas(
        self, x_rows: torch.Tensor
    ) -> torch.Tensor | None:
        weights = self._video_patch_replicated_weights
        biases = self._video_patch_replicated_biases
        if weights is None or biases is None:
            return None
        # Preserve the original N=hidden/TP GEMM shape and rank-column order.
        # A single full-width GEMM is intentionally forbidden because it may
        # select a different kernel and change FP32 rounding.
        return torch.cat(
            [
                nn.functional.linear(x_rows, weight, bias)
                for weight, bias in zip(weights, biases, strict=True)
            ],
            dim=-1,
        )

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
'''
    if text.count(post_load_old) != 1:
        raise RuntimeError("MiniMax H3 video replica post-load marker not found")
    text = text.replace(post_load_old, post_load_new, 1)

    forward_old = '''                with tracker.step_timed("dit.embed.video.local_gemm"):
                    video_embed_local, _ = self.video_patch_proj(x_rows)
                with tracker.step_timed("dit.embed.video.tp_all_gather"):
                    video_embed = tensor_model_parallel_all_gather(
                        video_embed_local,
                        tp_group=self.video_patch_proj.tp_group,
                    )
'''
    forward_new = '''                with tracker.step_timed("dit.embed.video.local_gemm"):
                    video_embed = self._project_video_with_local_replicas(x_rows)
                    if video_embed is None:
                        video_embed_local, _ = self.video_patch_proj(x_rows)
                if video_embed is None:
                    with tracker.step_timed("dit.embed.video.tp_all_gather"):
                        video_embed = tensor_model_parallel_all_gather(
                            video_embed_local,
                            tp_group=self.video_patch_proj.tp_group,
                        )
                elif not self._video_patch_replication_checked:
                    # First real production shape proves the replicated path
                    # against the historical local-GEMM + activation-gather
                    # result before the candidate can serve output.
                    with tracker.step_timed("dit.embed.video.replica_exact_check"):
                        reference_local, _ = self.video_patch_proj(x_rows)
                        reference_video = tensor_model_parallel_all_gather(
                            reference_local,
                            tp_group=self.video_patch_proj.tp_group,
                        )
                        exact = torch.equal(video_embed, reference_video)
                    if not exact:
                        raise RuntimeError(
                            "H3 local video projection replication is not bitwise exact"
                        )
                    self._video_patch_replication_checked = True
                    tracker.diagnostic_once(
                        "dit.embed.video.local_replication_exact",
                        {
                            "torch_equal": True,
                            "shape": list(video_embed.shape),
                            "dtype": str(video_embed.dtype),
                            "tp_size": get_tp_world_size(),
                        },
                    )
                    del reference_local, reference_video
'''
    if text.count(forward_old) != 1:
        raise RuntimeError("MiniMax H3 video replica forward marker not found")
    text = text.replace(forward_old, forward_new, 1)

    lazy_old = '''            with tracker.step_timed("dit.embed.materialize_weights"):
                self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
            with tracker.step_timed("dit.embed.positions_to_device"):
'''
    lazy_new = '''            with tracker.step_timed("dit.embed.materialize_weights"):
                self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
                # post_load_weights still observes CPU tensors on this runtime.
                # All ranks reach this point with the projection shards resident
                # on their NPU, so the one-time HCCL replication belongs here.
                self._prepare_video_patch_local_replica()
            with tracker.step_timed("dit.embed.positions_to_device"):
'''
    if text.count(lazy_old) != 1:
        raise RuntimeError("MiniMax H3 video replica lazy-init marker not found")
    return text.replace(lazy_old, lazy_new, 1)


def _patch_h3_video_local_replication() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_video_local_replication_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 local video projection replication")
    else:
        print("MiniMax H3 local video projection replication already patched")


def _patch_h3_timestep_embedding_cache_source(text: str) -> str:
    """Cache exact FP32 time-MLP outputs for repeated denoise schedules."""
    if "H3_910_TIMESTEP_EMBED_CACHE" in text:
        required = (
            "self._timestep_embedding_cache",
            '"dit.embed.timestep_cache"',
            "_plan_key(timesteps_fp32)",
            "MiniMax H3 timestep embedding cache tensor contract changed",
            "MiniMax H3 cached timestep embedding was mutated",
            "out.detach().clone()",
        )
        if not all(marker in text for marker in required):
            raise RuntimeError("partial MiniMax H3 timestep embedding cache patch")
        return text

    init_old = '''        self._video_patch_replication_checked = False
        self.audio_patch_proj = ColumnParallelLinear(
'''
    init_new = '''        self._video_patch_replication_checked = False
        timestep_cache_flag = os.getenv("H3_910_TIMESTEP_EMBED_CACHE", "0")
        if timestep_cache_flag not in {"0", "1"}:
            raise ValueError("H3_910_TIMESTEP_EMBED_CACHE must be 0 or 1")
        try:
            timestep_cache_capacity = int(
                os.getenv("H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES", "256")
            )
        except ValueError as exc:
            raise ValueError(
                "H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES must be an integer"
            ) from exc
        if not 1 <= timestep_cache_capacity <= 512:
            raise ValueError(
                "H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES must be between 1 and 512"
            )
        # Values are exact FP32 time-MLP outputs keyed by the complete input
        # vector's bit pattern.  The bounded plain-tensor cache is intentionally
        # outside state_dict/offload management and lives only for this loaded
        # model process.
        self._timestep_embedding_cache_enabled = timestep_cache_flag == "1"
        self._timestep_embedding_cache_capacity = timestep_cache_capacity
        self._timestep_embedding_cache: dict[
            tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._timestep_embedding_cache_hits = 0
        self._timestep_embedding_cache_misses = 0
        self.audio_patch_proj = ColumnParallelLinear(
'''
    if text.count(init_old) != 1:
        raise RuntimeError("MiniMax H3 timestep cache init marker not found")
    text = text.replace(init_old, init_new, 1)

    post_load_old = '''        if self.adaln_cache is not None:
            self.adaln_cache.load(self.video_patch_proj.weight.device)

    def _prepare_video_patch_local_replica(self) -> None:
'''
    post_load_new = '''        if self.adaln_cache is not None:
            self.adaln_cache.load(self.video_patch_proj.weight.device)
        self._timestep_embedding_cache.clear()
        self._timestep_embedding_cache_hits = 0
        self._timestep_embedding_cache_misses = 0

    def _prepare_video_patch_local_replica(self) -> None:
'''
    if text.count(post_load_old) != 1:
        raise RuntimeError("MiniMax H3 timestep cache post-load marker not found")
    text = text.replace(post_load_old, post_load_new, 1)

    method_old = '''    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        if self.adaln_t_table is None:
            assert self.time_embedder is not None
            return self.time_embedder(timesteps)

        grid = self.adaln_t_table.shape[0]
        position = timesteps.to(_FP32_DTYPE).clamp(0, 1) * (grid - 1)
        lower = position.floor().clamp(max=grid - 2).to(torch.long)
        fraction = (position - lower).unsqueeze(-1)
        lower_value = self.adaln_t_table.index_select(0, lower)
        upper_value = self.adaln_t_table.index_select(0, lower + 1)
        return torch.lerp(lower_value, upper_value, fraction)
'''
    method_new = '''    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        if self.adaln_t_table is None:
            assert self.time_embedder is not None
            if (
                not self._timestep_embedding_cache_enabled
                or torch.is_grad_enabled()
                or timesteps.device.type != "npu"
            ):
                return self.time_embedder(timesteps)

            timesteps_fp32 = timesteps.to(_FP32_DTYPE)
            bits = _plan_key(timesteps_fp32)
            cache_key: tuple[Any, ...] = (
                timesteps_fp32.device.type,
                timesteps_fp32.device.index,
                len(bits),
                *bits,
            )
            cached_entry = self._timestep_embedding_cache.pop(cache_key, None)
            if cached_entry is not None:
                cached, cached_guard = cached_entry
                expected_shape = (
                    int(timesteps_fp32.numel()),
                    self.arch.time_embed_dim,
                )
                if (
                    tuple(cached.shape) != expected_shape
                    or cached.dtype != _FP32_DTYPE
                    or cached.device != timesteps_fp32.device
                ):
                    raise RuntimeError(
                        "MiniMax H3 timestep embedding cache tensor contract changed"
                    )
                if not torch.equal(cached, cached_guard):
                    raise RuntimeError(
                        "MiniMax H3 cached timestep embedding was mutated"
                    )
                self._timestep_embedding_cache[cache_key] = (cached, cached_guard)
                self._timestep_embedding_cache_hits += 1
                get_rank_work_tracker().diagnostic(
                    "dit.embed.timestep_cache",
                    {
                        "enabled": True,
                        "hits": self._timestep_embedding_cache_hits,
                        "misses": self._timestep_embedding_cache_misses,
                        "entries": len(self._timestep_embedding_cache),
                        "capacity": self._timestep_embedding_cache_capacity,
                    },
                )
                return cached

            out = self.time_embedder(timesteps_fp32)
            self._timestep_embedding_cache[cache_key] = (out, out.detach().clone())
            if len(self._timestep_embedding_cache) > self._timestep_embedding_cache_capacity:
                oldest_key = next(iter(self._timestep_embedding_cache))
                del self._timestep_embedding_cache[oldest_key]
            self._timestep_embedding_cache_misses += 1
            get_rank_work_tracker().diagnostic(
                "dit.embed.timestep_cache",
                {
                    "enabled": True,
                    "hits": self._timestep_embedding_cache_hits,
                    "misses": self._timestep_embedding_cache_misses,
                    "entries": len(self._timestep_embedding_cache),
                    "capacity": self._timestep_embedding_cache_capacity,
                },
            )
            return out

        grid = self.adaln_t_table.shape[0]
        position = timesteps.to(_FP32_DTYPE).clamp(0, 1) * (grid - 1)
        lower = position.floor().clamp(max=grid - 2).to(torch.long)
        fraction = (position - lower).unsqueeze(-1)
        lower_value = self.adaln_t_table.index_select(0, lower)
        upper_value = self.adaln_t_table.index_select(0, lower + 1)
        return torch.lerp(lower_value, upper_value, fraction)
'''
    if text.count(method_old) != 1:
        raise RuntimeError("MiniMax H3 timestep cache method marker not found")
    text = text.replace(method_old, method_new, 1)
    if "H3_910_TIMESTEP_EMBED_CACHE" not in text or method_old in text:
        raise RuntimeError("MiniMax H3 timestep embedding cache verification failed")
    return text


def _patch_h3_timestep_embedding_cache() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_timestep_embedding_cache_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 timestep embedding cache")
    else:
        print("MiniMax H3 timestep embedding cache already patched")


def _patch_h3_final_adaln_exact_cache_source(text: str) -> str:
    """Memoize direct final AdaLN outputs by the exact timestep plan."""
    if "H3_910_FINAL_ADALN_CACHE" in text:
        required = (
            "self._exact_adaln_cache",
            "clear_exact_adaln_cache",
            "_project_exact_adaln",
            "exact_adaln_cache_key",
            '"dit.final_adaln_cache"',
            "cached final AdaLN output was mutated",
        )
        if not all(marker in text for marker in required):
            raise RuntimeError("partial MiniMax H3 final AdaLN exact cache patch")
        return text

    init_old = '''        self.video_out = ColumnParallelLinear(
'''
    init_new = '''        exact_cache_flag = os.getenv("H3_910_FINAL_ADALN_CACHE", "0")
        if exact_cache_flag not in {"0", "1"}:
            raise ValueError("H3_910_FINAL_ADALN_CACHE must be 0 or 1")
        try:
            exact_cache_capacity = int(
                os.getenv("H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES", "64")
            )
        except ValueError as exc:
            raise ValueError(
                "H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES must be an integer"
            ) from exc
        if not 1 <= exact_cache_capacity <= 256:
            raise ValueError(
                "H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES must be between 1 and 256"
            )
        if exact_cache_flag == "1" and self.adaln_proj is None:
            raise ValueError(
                "H3_910_FINAL_ADALN_CACHE cannot be combined with precomputed AdaLN"
            )
        self._exact_adaln_cache_enabled = exact_cache_flag == "1"
        self._exact_adaln_cache_capacity = exact_cache_capacity
        self._exact_adaln_cache: dict[
            tuple[Any, ...],
            tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]],
        ] = {}
        self._exact_adaln_cache_hits = 0
        self._exact_adaln_cache_misses = 0
        self.video_out = ColumnParallelLinear(
'''
    if text.count(init_old) != 1:
        raise RuntimeError("MiniMax H3 final AdaLN cache init marker not found")
    text = text.replace(init_old, init_new, 1)

    method_old = '''    def forward(
        self,
        x: torch.Tensor,
'''
    method_new = '''    def clear_exact_adaln_cache(self) -> None:
        self._exact_adaln_cache.clear()
        self._exact_adaln_cache_hits = 0
        self._exact_adaln_cache_misses = 0

    def _project_exact_adaln(
        self,
        adaln_input: torch.Tensor,
        cache_key: tuple[int, ...] | None,
    ) -> tuple[torch.Tensor, ...]:
        if self.adaln_proj is None:
            raise ValueError("MiniMax H3 AdaLN projection is unavailable")
        if not self._exact_adaln_cache_enabled:
            return self.adaln_proj(adaln_input)
        if cache_key is None:
            raise ValueError("MiniMax H3 exact final AdaLN cache key is required")
        exact_key: tuple[Any, ...] = (
            adaln_input.device.type,
            adaln_input.device.index,
            str(adaln_input.dtype),
            tuple(adaln_input.shape),
            *cache_key,
        )
        entry = self._exact_adaln_cache.pop(exact_key, None)
        if entry is not None:
            cached, guards = entry
            if len(cached) != 2 or len(guards) != 2:
                raise RuntimeError("MiniMax H3 exact final AdaLN cache contract changed")
            for value, guard in zip(cached, guards):
                if (
                    value.shape != guard.shape
                    or value.dtype != guard.dtype
                    or value.device != guard.device
                    or not torch.equal(value, guard)
                ):
                    raise RuntimeError(
                        "MiniMax H3 cached final AdaLN output was mutated"
                    )
            self._exact_adaln_cache[exact_key] = (cached, guards)
            self._exact_adaln_cache_hits += 1
            get_rank_work_tracker().diagnostic(
                "dit.final_adaln_cache",
                {
                    "enabled": True,
                    "hits": self._exact_adaln_cache_hits,
                    "misses": self._exact_adaln_cache_misses,
                    "entries": len(self._exact_adaln_cache),
                    "capacity": self._exact_adaln_cache_capacity,
                },
            )
            return tuple(value.detach().clone() for value in cached)

        projected = self.adaln_proj(adaln_input)
        cached = tuple(value.detach().clone() for value in projected)
        guards = tuple(value.detach().clone() for value in cached)
        self._exact_adaln_cache[exact_key] = (cached, guards)
        if len(self._exact_adaln_cache) > self._exact_adaln_cache_capacity:
            oldest_key = next(iter(self._exact_adaln_cache))
            del self._exact_adaln_cache[oldest_key]
        self._exact_adaln_cache_misses += 1
        get_rank_work_tracker().diagnostic(
            "dit.final_adaln_cache",
            {
                "enabled": True,
                "hits": self._exact_adaln_cache_hits,
                "misses": self._exact_adaln_cache_misses,
                "entries": len(self._exact_adaln_cache),
                "capacity": self._exact_adaln_cache_capacity,
            },
        )
        return projected

    def forward(
        self,
        x: torch.Tensor,
'''
    if text.count(method_old) < 1:
        raise RuntimeError("MiniMax H3 final AdaLN cache method marker not found")
    # MiniMaxH3FinalLayer is the last class-level forward before the model class.
    marker = text.index("class MiniMaxH3FinalLayer")
    method_at = text.index(method_old, marker)
    text = text[:method_at] + text[method_at:].replace(method_old, method_new, 1)

    signature_old = '''        adaln_params: tuple[torch.Tensor, ...] | None = None,
        diagnostic_row_ids: torch.Tensor | None = None,
'''
    signature_new = '''        adaln_params: tuple[torch.Tensor, ...] | None = None,
        exact_adaln_cache_key: tuple[int, ...] | None = None,
        diagnostic_row_ids: torch.Tensor | None = None,
'''
    if text.count(signature_old) != 1:
        raise RuntimeError("MiniMax H3 final AdaLN cache signature marker not found")
    text = text.replace(signature_old, signature_new, 1)

    projection_old = '''            adaln_params = self.adaln_proj(adaln_input)
'''
    projection_new = '''            adaln_params = self._project_exact_adaln(
                adaln_input,
                exact_adaln_cache_key,
            )
'''
    if text.count(projection_old) != 1:
        raise RuntimeError("MiniMax H3 final AdaLN projection marker not found")
    text = text.replace(projection_old, projection_new, 1)

    clear_old = '''        self._timestep_embedding_cache_misses = 0

    def _prepare_video_patch_local_replica(self) -> None:
'''
    clear_new = '''        self._timestep_embedding_cache_misses = 0
        self.final_layer.clear_exact_adaln_cache()

    def _prepare_video_patch_local_replica(self) -> None:
'''
    if text.count(clear_old) != 1:
        raise RuntimeError("MiniMax H3 final AdaLN post-load marker not found")
    text = text.replace(clear_old, clear_new, 1)

    # Insert the key after the complete adaln_params expression, whose closing
    # line is immediately followed by the diagnostic arguments.
    diagnostic_old = '''                ),
                diagnostic_row_ids=(
'''
    diagnostic_new = '''                ),
                exact_adaln_cache_key=(
                    _plan_key(unique_timesteps.view(-1).to(_FP32_DTYPE))
                    if (
                        adaln_cache_plan_index is None
                        and self.final_layer._exact_adaln_cache_enabled
                    )
                    else None
                ),
                diagnostic_row_ids=(
'''
    if text.count(diagnostic_old) != 1:
        raise RuntimeError("MiniMax H3 final AdaLN key marker not found")
    text = text.replace(diagnostic_old, diagnostic_new, 1)
    return text


def _patch_h3_final_adaln_exact_cache() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 model not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_final_adaln_exact_cache_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched opt-in MiniMax H3 final AdaLN exact cache")
    else:
        print("MiniMax H3 final AdaLN exact cache already patched")


_H3_AUDIO_WORLD_BROADCAST_OLD = '''        # DP is currently rejected by ServerArgs validation, so the world group
        # is one request replica (TP/CFG/SP ranks), not a collection of
        # independent requests. Decode the non-sharded audio VAE once per
        # request and distribute its output to the ranks that decoded video.
        world_group = get_world_group() if model_parallel_is_initialized() else None
        is_audio_owner = world_group is None or world_group.rank_in_group == 0
        owner_exception = None
        owner_error = None
        audio_payload = None
        if is_audio_owner:
            try:
                audio_payload = self._decode_audio(audio_latent, server_args)
            except Exception as exc:
                owner_exception = exc
                owner_error = f"{type(exc).__name__}: {exc}"
        if world_group is not None:
            owner_error = world_group.broadcast_object(owner_error, src=0)
        if owner_error is not None:
            if owner_exception is not None:
                raise owner_exception
            raise RuntimeError(
                f"MiniMax H3 audio decode failed on rank 0: {owner_error}"
            )
        if world_group is not None:
            audio_payload = world_group.broadcast_tensor_dict(audio_payload, src=0)
        if not isinstance(audio_payload, dict):
            raise RuntimeError("MiniMax H3 audio decode produced no output payload")
        audio_waveform = _required_tensor(
            audio_payload.get("waveform"), "audio_vae.decode"
        )
        audio_sample_rate = int(audio_payload["sample_rate"])
'''

_H3_AUDIO_OWNER_ONLY_NEW = '''        # DP is rejected, so rank 0 is the only final media owner.  Decode the
        # non-sharded audio once and publish only a small CPU control record.
        # Broadcasting the audio tensor on the launcher-owned WORLD HCCL group
        # can let the source advance to the terminal evidence all-gather while
        # receivers are still in HcclBroadcast, corrupting collective order.
        world_group = get_world_group() if model_parallel_is_initialized() else None
        is_audio_owner = world_group is None or world_group.rank_in_group == 0
        owner_exception = None
        owner_status = None
        audio_waveform = None
        if is_audio_owner:
            try:
                latent_diag = audio_latent.detach().float()
                if not torch.isfinite(latent_diag).all().item():
                    raise RuntimeError("MiniMax H3 audio latent contains non-finite values")
                latent_rms = latent_diag.square().mean().sqrt().item()
                print(
                    "[H3-AUDIO-DIAG] latent "
                    f"dtype={audio_latent.dtype} shape={tuple(audio_latent.shape)} "
                    f"min={latent_diag.min().item():.8g} max={latent_diag.max().item():.8g} "
                    f"mean={latent_diag.mean().item():.8g} rms={latent_rms:.8g}",
                    flush=True,
                )
                audio_payload = self._decode_audio(audio_latent, server_args)
                if not isinstance(audio_payload, dict):
                    raise RuntimeError("MiniMax H3 audio decode produced no output payload")
                audio_waveform = _required_tensor(
                    audio_payload.get("waveform"), "audio_vae.decode"
                )
                waveform_diag = audio_waveform.detach().float()
                if not torch.isfinite(waveform_diag).all().item():
                    raise RuntimeError("MiniMax H3 audio decode produced non-finite values")
                waveform_rms = waveform_diag.square().mean().sqrt().item()
                print(
                    "[H3-AUDIO-DIAG] waveform "
                    f"dtype={audio_waveform.dtype} shape={tuple(audio_waveform.shape)} "
                    f"min={waveform_diag.min().item():.8g} max={waveform_diag.max().item():.8g} "
                    f"mean={waveform_diag.mean().item():.8g} rms={waveform_rms:.8g} "
                    f"sample_rate={int(audio_payload['sample_rate'])}",
                    flush=True,
                )
                owner_status = {
                    "error": None,
                    "sample_rate": int(audio_payload["sample_rate"]),
                }
            except Exception as exc:
                owner_exception = exc
                owner_status = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "sample_rate": None,
                }
        if world_group is not None:
            owner_status = world_group.broadcast_object(owner_status, src=0)
        if not isinstance(owner_status, Mapping):
            raise RuntimeError("MiniMax H3 audio owner produced no control status")
        owner_error = owner_status.get("error")
        if owner_error is not None:
            if owner_exception is not None:
                raise owner_exception
            raise RuntimeError(
                f"MiniMax H3 audio decode failed on rank 0: {owner_error}"
            )
        if not is_audio_owner:
            # Only rank 0 materializes/saves the final OutputBatch.  Keep a
            # shape-valid empty terminal placeholder on peers so verification
            # stays local and no redundant audio payload enters WORLD HCCL.
            audio_waveform = audio_latent.new_empty(
                (int(audio_latent.shape[0]), 1, 0)
            )
        audio_waveform = _required_tensor(audio_waveform, "audio_vae.decode")
        audio_sample_rate = int(owner_status["sample_rate"])
'''

_H3_AUDIO_OWNER_PRE_DIAG = '''        if is_audio_owner:
            try:
                audio_payload = self._decode_audio(audio_latent, server_args)
                if not isinstance(audio_payload, dict):
                    raise RuntimeError("MiniMax H3 audio decode produced no output payload")
                audio_waveform = _required_tensor(
                    audio_payload.get("waveform"), "audio_vae.decode"
                )
                if torch.isnan(audio_waveform).any().item():
                    raise RuntimeError("MiniMax H3 audio decode produced NaN values")
                owner_status = {
                    "error": None,
                    "sample_rate": int(audio_payload["sample_rate"]),
                }
'''

_H3_AUDIO_OWNER_WITH_DIAG = '''        if is_audio_owner:
            try:
                latent_diag = audio_latent.detach().float()
                if not torch.isfinite(latent_diag).all().item():
                    raise RuntimeError("MiniMax H3 audio latent contains non-finite values")
                latent_rms = latent_diag.square().mean().sqrt().item()
                print(
                    "[H3-AUDIO-DIAG] latent "
                    f"dtype={audio_latent.dtype} shape={tuple(audio_latent.shape)} "
                    f"min={latent_diag.min().item():.8g} max={latent_diag.max().item():.8g} "
                    f"mean={latent_diag.mean().item():.8g} rms={latent_rms:.8g}",
                    flush=True,
                )
                audio_payload = self._decode_audio(audio_latent, server_args)
                if not isinstance(audio_payload, dict):
                    raise RuntimeError("MiniMax H3 audio decode produced no output payload")
                audio_waveform = _required_tensor(
                    audio_payload.get("waveform"), "audio_vae.decode"
                )
                waveform_diag = audio_waveform.detach().float()
                if not torch.isfinite(waveform_diag).all().item():
                    raise RuntimeError("MiniMax H3 audio decode produced non-finite values")
                waveform_rms = waveform_diag.square().mean().sqrt().item()
                print(
                    "[H3-AUDIO-DIAG] waveform "
                    f"dtype={audio_waveform.dtype} shape={tuple(audio_waveform.shape)} "
                    f"min={waveform_diag.min().item():.8g} max={waveform_diag.max().item():.8g} "
                    f"mean={waveform_diag.mean().item():.8g} rms={waveform_rms:.8g} "
                    f"sample_rate={int(audio_payload['sample_rate'])}",
                    flush=True,
                )
                owner_status = {
                    "error": None,
                    "sample_rate": int(audio_payload["sample_rate"]),
                }
'''


def _patch_h3_audio_owner_only_source(text: str) -> str:
    """Keep terminal audio on rank 0 and preserve WORLD collective order."""
    if _H3_AUDIO_OWNER_ONLY_NEW in text:
        if _H3_AUDIO_WORLD_BROADCAST_OLD in text:
            raise RuntimeError("old MiniMax H3 audio WORLD broadcast remains")
        return text
    if text.count(_H3_AUDIO_OWNER_WITH_DIAG) == 1:
        if _H3_AUDIO_WORLD_BROADCAST_OLD in text:
            raise RuntimeError("old MiniMax H3 audio WORLD broadcast remains")
        return text
    if text.count(_H3_AUDIO_OWNER_PRE_DIAG) == 1:
        patched = text.replace(
            _H3_AUDIO_OWNER_PRE_DIAG, _H3_AUDIO_OWNER_WITH_DIAG, 1
        )
        if (
            patched.count(_H3_AUDIO_OWNER_WITH_DIAG) != 1
            or "[H3-AUDIO-DIAG] latent" not in patched
            or "[H3-AUDIO-DIAG] waveform" not in patched
        ):
            raise RuntimeError("MiniMax H3 audio diagnostic migration failed")
        return patched
    if text.count(_H3_AUDIO_WORLD_BROADCAST_OLD) != 1:
        raise RuntimeError("expected exactly one MiniMax H3 audio WORLD broadcast")
    patched = text.replace(
        _H3_AUDIO_WORLD_BROADCAST_OLD, _H3_AUDIO_OWNER_ONLY_NEW, 1
    )
    if (
        patched.count(_H3_AUDIO_OWNER_ONLY_NEW) != 1
        or "broadcast_tensor_dict(audio_payload" in patched
    ):
        raise RuntimeError("MiniMax H3 owner-only audio patch verification failed")
    return patched


def _patch_h3_audio_owner_only() -> None:
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/stages/decoding.py"
    )
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 decoding stage not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_h3_audio_owner_only_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched MiniMax H3 audio to rank-0 terminal ownership")
    else:
        print("MiniMax H3 audio already uses rank-0 terminal ownership")


_QWEN_POSITION_IDS_OLD = "            position_ids = position_ids[1:]\n"
_QWEN_POSITION_IDS_NEW = (
    "            position_ids = position_ids[1:].clone(\n"
    "                memory_format=torch.contiguous_format\n"
    "            )\n"
)


def _patch_qwen3vl_position_ids_source(text: str) -> str:
    """Materialize the four-to-three MRoPE slice with storage offset zero."""
    if _QWEN_POSITION_IDS_NEW in text:
        if _QWEN_POSITION_IDS_OLD in text:
            raise RuntimeError("Qwen position_ids old slice remains after patch")
        return text
    if text.count(_QWEN_POSITION_IDS_OLD) != 1:
        raise RuntimeError("expected exactly one Qwen position_ids[1:] source marker")
    return text.replace(_QWEN_POSITION_IDS_OLD, _QWEN_POSITION_IDS_NEW, 1)


def _patch_qwen3vl_position_ids_zero_offset() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/encoders/qwen3vl.py"
    if not path.is_file():
        raise SystemExit(f"Qwen3-VL encoder implementation not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_qwen3vl_position_ids_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched Qwen3-VL MRoPE position_ids to zero storage offset")
    else:
        print("Qwen3-VL MRoPE position_ids already zero-offset patched")


_QWEN_VISION_IMPORT_MARKER = "from dataclasses import dataclass\n"
_QWEN_VISION_LOGGER_MARKER = "logger = init_logger(__name__)\n"
_QWEN_VISION_SEGMENT_OLD = '''            segment = F.scaled_dot_product_attention(
                query[start:stop].transpose(0, 1).unsqueeze(0),
                key[start:stop].transpose(0, 1).unsqueeze(0),
                value[start:stop].transpose(0, 1).unsqueeze(0),
'''
_QWEN_VISION_SEGMENT_NEW = '''            query_segment = query[start:stop]
            key_segment = key[start:stop]
            value_segment = value[start:stop]
            if os.getenv("H3_910_QWEN_OFFSET_TRACE", "0") == "1":
                logger.warning(
                    "legacy d801 Qwen vision packed segment start=%d stop=%d "
                    "q_offset=%d k_offset=%d v_offset=%d q_stride=%s q_shape=%s",
                    start,
                    stop,
                    query_segment.storage_offset(),
                    key_segment.storage_offset(),
                    value_segment.storage_offset(),
                    query_segment.stride(),
                    tuple(query_segment.shape),
                )
            query_segment = _legacy910_zero_offset_packed_segment(query_segment)
            key_segment = _legacy910_zero_offset_packed_segment(key_segment)
            value_segment = _legacy910_zero_offset_packed_segment(value_segment)
            segment = F.scaled_dot_product_attention(
                query_segment.transpose(0, 1).unsqueeze(0),
                key_segment.transpose(0, 1).unsqueeze(0),
                value_segment.transpose(0, 1).unsqueeze(0),
'''
_QWEN_VISION_ZERO_OFFSET_HELPER = r'''


def _legacy910_zero_offset_packed_segment(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize only non-zero-offset legacy-d801 NPU packed segments."""
    if not (
        os.getenv("SGLANG_ASCEND_PROFILE") == "legacy_910_d801"
        and tensor.device.type == "npu"
        and tensor.storage_offset() != 0
    ):
        return tensor
    materialized = tensor.clone(memory_format=torch.contiguous_format)
    if materialized.storage_offset() != 0:
        raise RuntimeError(
            "legacy d801 Qwen vision packed segment remains non-zero-offset "
            f"after materialization: {materialized.storage_offset()}"
        )
    return materialized
'''


def _patch_qwen_vl_vision_packed_segments_source(text: str) -> str:
    """Patch only fallback SDPA segment views with non-zero storage offsets."""
    helper_count = text.count("def _legacy910_zero_offset_packed_segment(")
    call_count = text.count(
        "query_segment = _legacy910_zero_offset_packed_segment(query_segment)"
    )
    if helper_count or call_count:
        if helper_count != 1 or call_count != 1:
            raise RuntimeError(
                "partial or duplicate Qwen vision packed offset patch: "
                f"helper_count={helper_count}, call_count={call_count}"
            )
        if "import os\n" not in text:
            raise RuntimeError("Qwen vision packed offset patch is missing import os")
        if _QWEN_VISION_SEGMENT_OLD in text:
            raise RuntimeError("Qwen vision old packed segment calls remain")
        return text

    if text.count(_QWEN_VISION_SEGMENT_OLD) != 1:
        raise RuntimeError("expected exactly one Qwen vision fallback SDPA marker")
    if text.count(_QWEN_VISION_LOGGER_MARKER) != 1:
        raise RuntimeError("Qwen vision logger marker changed")
    if "import os\n" not in text:
        if text.count(_QWEN_VISION_IMPORT_MARKER) != 1:
            raise RuntimeError("Qwen vision import marker changed")
        text = text.replace(
            _QWEN_VISION_IMPORT_MARKER,
            "import os\n\n" + _QWEN_VISION_IMPORT_MARKER,
            1,
        )
    text = text.replace(
        _QWEN_VISION_LOGGER_MARKER,
        _QWEN_VISION_LOGGER_MARKER + _QWEN_VISION_ZERO_OFFSET_HELPER,
        1,
    )
    text = text.replace(_QWEN_VISION_SEGMENT_OLD, _QWEN_VISION_SEGMENT_NEW, 1)
    if (
        text.count("def _legacy910_zero_offset_packed_segment(") != 1
        or text.count(
            "query_segment = _legacy910_zero_offset_packed_segment(query_segment)"
        )
        != 1
        or _QWEN_VISION_SEGMENT_OLD in text
    ):
        raise RuntimeError("Qwen vision packed offset patch verification failed")
    return text


def _patch_qwen_vl_vision_packed_segments_zero_offset() -> None:
    path = VENDOR / "python/sglang/multimodal_gen/runtime/models/encoders/qwen_vl_vision.py"
    if not path.is_file():
        raise SystemExit(f"Qwen-VL vision attention implementation not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = _patch_qwen_vl_vision_packed_segments_source(original)
    if patched != original:
        path.write_text(patched, encoding="utf-8")
        print("patched Qwen-VL fallback packed segments to zero storage offset")
    else:
        print("Qwen-VL fallback packed segments already zero-offset patched")


def _patch_external_torchrun_group_reuse() -> None:
    """Reuse a torchrun-owned HCCL WORLD for all full-world d801 groups.

    The legacy profile has one legal topology only: DP1/TP8/SP1/CFG1/PP1.
    Recreating a second eight-rank HCCL group triggers the known framework
    startup crash, so full-world SGLang coordinators must alias WORLD.  Size-1
    coordinators remain Gloo control groups via the existing new_device_group.
    """
    coordinator = VENDOR / "python/sglang/multimodal_gen/runtime/distributed/group_coordinator.py"
    parallel_state = VENDOR / "python/sglang/multimodal_gen/runtime/distributed/parallel_state.py"
    for path in (coordinator, parallel_state):
        if not path.is_file():
            raise SystemExit(f"external torchrun patch target not found: {path}")

    text = coordinator.read_text(encoding="utf-8")
    old = '''def new_device_group(ranks, backend=None):
    """Create a process group for device collectives.

    A single-rank group never runs one: every collective short-circuits on
    world_size == 1. NCCL would still allocate its per-channel device buffers
    for it, which costs ~390 MiB a group.
    """
    return torch.distributed.new_group(
        ranks, backend="gloo" if len(ranks) == 1 else backend
    )
'''
    new = '''def _legacy910_external_world_reuse_enabled(ranks) -> bool:
    return (
        os.getenv("H3_EXTERNAL_TORCHRUN", "0") == "1"
        and os.getenv("H3_REUSE_WORLD_HCCL_GROUP", "0") == "1"
        and torch.distributed.is_initialized()
        and list(ranks) == list(range(torch.distributed.get_world_size()))
        and torch.distributed.get_backend() == "hccl"
    )


def new_device_group(ranks, backend=None):
    """Create a process group, reusing torchrun's legacy d801 HCCL WORLD.

    ``torch.distributed.group.WORLD`` is the sole eight-rank HCCL communicator
    in the external-launcher mode.  All singleton control groups are Gloo, so
    neither path asks legacy 910 to create another HCCL communicator.
    """
    if _legacy910_external_world_reuse_enabled(ranks):
        return torch.distributed.group.WORLD
    return torch.distributed.new_group(
        ranks, backend="gloo" if len(ranks) == 1 else backend
    )
'''
    if old in text:
        text = text.replace(old, new, 1)
    elif "def _legacy910_external_world_reuse_enabled" not in text:
        raise SystemExit("new_device_group marker not found")
    if "import os\n" not in text:
        text = text.replace("import pickle\n", "import os\nimport pickle\n", 1)
    destroy_old = '''    def destroy(self) -> None:
        if self.device_group is not None:
            torch.distributed.destroy_process_group(self.device_group)
            self.device_group = None
'''
    destroy_new = '''    def destroy(self) -> None:
        if self.device_group is not None:
            # In external d801 torchrun mode a full-world coordinator aliases
            # the launcher-owned HCCL WORLD and must never destroy it.
            if self.device_group is not torch.distributed.group.WORLD:
                torch.distributed.destroy_process_group(self.device_group)
            self.device_group = None
'''
    if destroy_old in text:
        text = text.replace(destroy_old, destroy_new, 1)
    elif "launcher-owned HCCL WORLD" not in text:
        raise SystemExit("GroupCoordinator destroy marker not found")
    coordinator.write_text(text, encoding="utf-8")

    text = parallel_state.read_text(encoding="utf-8")
    old = '''def init_dit_group(
    dit_parallel_size: int,
    backend: str,
) -> None:
    global _DIT
    assert _DIT is None, "DIT group is already initialized"
    _DIT = new_device_group(list(range(dit_parallel_size)), backend)
'''
    new = '''def init_dit_group(
    dit_parallel_size: int,
    backend: str,
) -> None:
    global _DIT
    assert _DIT is None, "DIT group is already initialized"
    _DIT = new_device_group(list(range(dit_parallel_size)), backend)
'''
    if old not in text and "def init_dit_group(" not in text:
        raise SystemExit("DiT group initialization marker not found")
    # init_dit_group already delegates to new_device_group.  Keep this explicit
    # check in the repeatable patcher so upstream signature changes fail closed.
    if "H3_EXTERNAL_TORCHRUN" not in text:
        marker = '''    if backend is None:
        from sglang.multimodal_gen.runtime.platforms import current_platform

        backend = current_platform.get_torch_distributed_backend_str()
'''
        guard = marker + '''    if os.getenv("H3_EXTERNAL_TORCHRUN", "0") == "1":
        if os.getenv("H3_REUSE_WORLD_HCCL_GROUP", "0") != "1":
            raise RuntimeError("legacy d801 external torchrun requires WORLD reuse")
        if not torch.distributed.is_initialized():
            raise RuntimeError("legacy d801 external torchrun must initialize HCCL WORLD first")
        if torch.distributed.get_world_size() != 8:
            raise RuntimeError("legacy d801 external torchrun requires an 8-rank HCCL WORLD")
'''
        if marker not in text:
            raise SystemExit("model parallel external-torchrun guard marker not found")
        text = text.replace(marker, guard, 1)
    destroy_old = '''    for group in (_DIT, _VAE):
        if group is not None:
            torch.distributed.destroy_process_group(group)
'''
    destroy_new = '''    for group in (_DIT, _VAE):
        # _DIT aliases launcher-owned WORLD in external DP1/TP8 mode.
        if group is not None and group is not torch.distributed.group.WORLD:
            torch.distributed.destroy_process_group(group)
'''
    if destroy_old in text:
        text = text.replace(destroy_old, destroy_new, 1)
    elif "_DIT aliases launcher-owned WORLD" not in text:
        raise SystemExit("model parallel full-world teardown marker not found")
    parallel_state.write_text(text, encoding="utf-8")
    print("patched external torchrun HCCL WORLD reuse")


def _patch_legacy910_hccl_timeout() -> None:
    """Avoid the unsupported ProcessGroupHCCL timeout setter on d801.

    CANN 8.3.RC1 on the legacy Ascend 910 crashes in
    ``aclrtSetOpWaitTimeout`` when PyTorch receives an explicit process-group
    timeout.  HCCL_CONNECT_TIMEOUT/HCCL_EXEC_TIMEOUT remain the authoritative
    timeout controls for this profile.
    """
    path = VENDOR / "python/sglang/multimodal_gen/runtime/distributed/parallel_state.py"
    text = path.read_text(encoding="utf-8")
    old = '''        if timeout is not None:

            extra_args["timeout"] = datetime.timedelta(seconds=timeout)
            logger.info(f"Setting distributed timeout to {timeout} seconds")
'''
    new = '''        if timeout is not None and not (
            current_platform.is_npu()
            and os.getenv("SGLANG_ASCEND_PROFILE") == "legacy_910_d801"
        ):
            extra_args["timeout"] = datetime.timedelta(seconds=timeout)
            logger.info(f"Setting distributed timeout to {timeout} seconds")
        elif timeout is not None:
            logger.info(
                "Legacy d801 uses HCCL_CONNECT_TIMEOUT/HCCL_EXEC_TIMEOUT; "
                "skipping unsupported ProcessGroupHCCL timeout setter"
            )
'''
    if old in text:
        text = text.replace(old, new, 1)
    elif "skipping unsupported ProcessGroupHCCL timeout setter" not in text:
        raise SystemExit("distributed timeout marker not found")
    path.write_text(text, encoding="utf-8")
    print("patched legacy d801 ProcessGroupHCCL timeout")


def _patch_h3_int32_indices() -> None:
    denoise_loop = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/denoise_loop.py"
    )
    if not denoise_loop.is_file():
        raise SystemExit(f"MiniMax H3 denoise loop not found: {denoise_loop}")
    text = denoise_loop.read_text(encoding="utf-8")
    replacements = {
        "token_tags.view(-1).to(dtype=torch.long)": (
            "token_tags.view(-1).to(dtype=torch.int32)"
        ),
        "(self.seq_len,), base_index, dtype=torch.long, device=device": (
            "(self.seq_len,), base_index, dtype=torch.int32, device=device"
        ),
    }
    changed = False
    for old, new in replacements.items():
        if old in text:
            text = text.replace(old, new)
            changed = True
    if changed:
        denoise_loop.write_text(text, encoding="utf-8")
        print("patched MiniMax H3 d801 int32 timestep indices", denoise_loop)
    else:
        print("MiniMax H3 d801 int32 timestep indices already patched")


def _patch_h3_manifest_filter_forward_source(text: str) -> str:
    old = '''        loaded = maybe_load_h3_tp8_manifest_component(
            model, component=manifest_component
        )
'''
    new = '''        loaded = maybe_load_h3_tp8_manifest_component(
            model,
            component=manifest_component,
            checkpoint_key_filter=checkpoint_key_filter,
        )
'''
    if new in text:
        return text
    if old not in text:
        raise RuntimeError("fsdp manifest filter-forward marker not found")
    return text.replace(old, new, 1)


def _patch_h3_adaln_rebuild_dtype_source(text: str) -> str:
    marker = "MiniMax H3 AdaLN rebuild inputs must share one dtype"
    if marker in text:
        return text
    old = '''        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank() if tp_size > 1 else 0

        with ExitStack() as stack:
            handles = [
                stack.enter_context(safe_open(f, framework="pt", device=str(device)))
                for f in self.weight_files
            ]
            index = {name: h for h in handles for name in h.keys()}

            def read_shard(name: str, out_features: int) -> torch.Tensor:
                if tp_size == 1:
                    return index[name].get_tensor(name)
                shard = out_features // tp_size
                start = tp_rank * shard
                return index[name].get_slice(name)[start : start + shard]
'''
    new = '''        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank() if tp_size > 1 else 0
        compute_dtype = slots[0][2].dtype
        if any(adaln_input.dtype != compute_dtype for _, _, adaln_input in slots):
            raise ValueError("MiniMax H3 AdaLN rebuild inputs must share one dtype")

        with ExitStack() as stack:
            handles = [
                stack.enter_context(safe_open(f, framework="pt", device=str(device)))
                for f in self.weight_files
            ]
            index = {name: h for h in handles for name in h.keys()}

            def read_shard(name: str, out_features: int) -> torch.Tensor:
                if tp_size == 1:
                    tensor = index[name].get_tensor(name)
                else:
                    shard = out_features // tp_size
                    start = tp_rank * shard
                    tensor = index[name].get_slice(name)[start : start + shard]
                # Match the resident MiniMaxH3AdalnProj parameter dtype.  In
                # particular, the legacy d801 profile converts the published
                # BF16 checkpoint shards to FP16 before its resident linear.
                return tensor.to(dtype=compute_dtype)
'''
    if text.count(old) != 1:
        raise RuntimeError("MiniMax H3 AdaLN rebuild dtype marker not found exactly once")
    return text.replace(old, new, 1)


def _patch_h3_tp8_manifest_loading() -> None:
    """Wire the strict rank-local manifest into text and DiT loaders."""
    text_loader = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/loader/component_loaders/"
        "text_encoder_loader.py"
    )
    transformer_loader = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/loader/component_loaders/"
        "transformer_loader.py"
    )
    fsdp_load = VENDOR / "python/sglang/multimodal_gen/runtime/loader/fsdp_load.py"
    for path in (text_loader, transformer_loader, fsdp_load):
        if not path.is_file():
            raise SystemExit(f"H3 TP8 manifest loader target not found: {path}")

    text = text_loader.read_text(encoding="utf-8")
    manifest_import = '''from sglang.multimodal_gen.runtime.loader.h3_tp8_manifest import (
    maybe_load_h3_tp8_manifest_component,
)
'''
    if manifest_import not in text:
        marker = '''from sglang.multimodal_gen.runtime.loader.fsdp_load import (
    register_fsdp_entrypoints,
    shard_model,
)
'''
        if marker not in text:
            raise SystemExit("text encoder manifest import marker not found")
        text = text.replace(marker, marker + manifest_import, 1)
    old = '''            loaded_weights = model.load_weights(
                self._get_all_weights(
                    model,
                    model_path,
                    to_cpu=component_starts_on_cpu,
                )
            )
'''
    new = '''            loaded_weights = maybe_load_h3_tp8_manifest_component(
                model, component="text_encoder"
            )
            if loaded_weights is None:
                loaded_weights = model.load_weights(
                    self._get_all_weights(
                        model,
                        model_path,
                        to_cpu=component_starts_on_cpu,
                    )
                )
'''
    if old in text:
        text = text.replace(old, new, 1)
    elif new not in text:
        raise SystemExit("text encoder manifest load marker not found")
    text_loader.write_text(text, encoding="utf-8")

    text = transformer_loader.read_text(encoding="utf-8")
    manifest_argument = '''                manifest_component=(
                    "transformer" if cls_name == "MiniMaxH3DiTModel" else None
                ),
'''
    if manifest_argument not in text:
        marker = '''                    else None
                ),
            )
'''
        if marker not in text:
            raise SystemExit("transformer manifest argument marker not found")
        text = text.replace(marker, marker.replace("            )\n", manifest_argument + "            )\n"), 1)
    transformer_loader.write_text(text, encoding="utf-8")

    model_path = VENDOR / "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    model_text = model_path.read_text(encoding="utf-8")
    model_patched = _patch_h3_adaln_rebuild_dtype_source(model_text)
    if model_patched != model_text:
        model_path.write_text(model_patched, encoding="utf-8")

    text = fsdp_load.read_text(encoding="utf-8")
    if "import os\n" not in text:
        text = text.replace("from itertools import chain\n", "from itertools import chain\nimport os\n", 1)
    signature = '''    weights_iterator: Generator[tuple[str, torch.Tensor], None, None] | None = None,
) -> torch.nn.Module:
'''
    signature_new = '''    weights_iterator: Generator[tuple[str, torch.Tensor], None, None] | None = None,
    manifest_component: str | None = None,
) -> torch.nn.Module:
'''
    if signature in text:
        text = text.replace(signature, signature_new, 1)
    elif signature_new not in text:
        raise SystemExit("fsdp manifest signature marker not found")
    init_old = '''    with set_default_torch_dtype(default_torch_dtype), torch.device("meta"):
        model = model_cls(**init_params)
'''
    init_new = '''    manifest_requested = bool(
        manifest_component is not None and os.getenv("H3_TP8_CHECKPOINT_ROOT")
    )
    manifest_init_device = (
        torch.device("cpu") if component_starts_on_cpu else device
    )
    init_device = manifest_init_device if manifest_requested else torch.device("meta")
    with set_default_torch_dtype(default_torch_dtype), torch.device(init_device):
        model = model_cls(**init_params)
'''
    if init_old in text:
        text = text.replace(init_old, init_new, 1)
    elif init_new not in text:
        raise SystemExit("fsdp manifest init marker not found")
    mps_marker = '''        logger.info("Disabling FSDP for MPS platform as it's not compatible")
'''
    guard = mps_marker + '''
    if manifest_requested:
        if use_fsdp:
            raise RuntimeError(
                "H3 TP8 manifest already contains rank-local tensors and cannot "
                "be sharded a second time by FSDP"
            )
        if init_params.get("quant_config") is not None:
            raise RuntimeError("H3 TP8 FP16 manifest is incompatible with quantization")
'''
    if "H3 TP8 manifest already contains rank-local tensors" not in text:
        if mps_marker not in text:
            raise SystemExit("fsdp manifest guard marker not found")
        text = text.replace(mps_marker, guard, 1)
    load_marker = '''    param_names_mapping_fn = get_param_names_mapping(model.param_names_mapping)
'''
    load_new = '''    if manifest_requested:
        from sglang.multimodal_gen.runtime.loader.h3_tp8_manifest import (
            maybe_load_h3_tp8_manifest_component,
        )

        loaded = maybe_load_h3_tp8_manifest_component(
            model, component=manifest_component
        )
        if loaded is None:
            raise RuntimeError("H3 TP8 manifest request unexpectedly fell back")
        model.post_load_weights()
        for parameter in model.parameters():
            parameter.requires_grad = False
        return model

''' + load_marker
    if "H3 TP8 manifest request unexpectedly fell back" not in text:
        if load_marker not in text:
            raise SystemExit("fsdp manifest direct-load marker not found")
        text = text.replace(load_marker, load_new, 1)
    text = _patch_h3_manifest_filter_forward_source(text)
    fsdp_load.write_text(text, encoding="utf-8")
    print("patched H3 TP8 streaming manifest loading")


def _patch_h3_910_disable_audio() -> None:
    """Ascend 910 runs MiniMax H3 video-only: audio is off unless forced on.

    Set ``H3_910_DISABLE_AUDIO=0`` to restore the coupled video+audio path.
    Four coupled edits: audio latent rows collapse to zero, the denoise publish
    path tolerates an empty audio grid, decode skips the audio VAE entirely, and
    the final MP4 contract accepts a single video stream.
    """
    root = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages"
        / "model_specific_stages/minimax_h3"
    )

    def edit(path, replacements, marker):
        if not path.is_file():
            raise SystemExit(f"MiniMax H3 audio-off target missing: {path}")
        text = path.read_text(encoding="utf-8")
        if marker in text:
            print("MiniMax H3 audio-off already applied", path)
            return
        for old, new in replacements:
            if text.count(old) != 1:
                raise SystemExit(
                    "MiniMax H3 audio-off anchor not found once in "
                    f"{path}: {old[:60]!r}"
                )
            text = text.replace(old, new, 1)
        path.write_text(text, encoding="utf-8")
        print("patched MiniMax H3 audio-off", path)

    latent = root / "stages/latent_preparation.py"
    helper = (
        "\n\ndef _h3_910_audio_disabled() -> bool:\n"
        '    """Ascend 910 ships video-only: audio generation is off unless '
        'forced on."""\n'
        '    return os.environ.get("H3_910_DISABLE_AUDIO", "1") == "1"\n'
    )
    edit(
        latent,
        [
            (
                "from __future__ import annotations\n",
                "from __future__ import annotations\n\nimport os\n",
            ),
            (
                "\n\nclass MiniMaxH3LatentPreparationStage(PipelineStage):",
                helper + "\nclass MiniMaxH3LatentPreparationStage(PipelineStage):",
            ),
            (
                '        audio_t = int(shape["audio_latent_t"])\n',
                '        audio_t = int(shape["audio_latent_t"])\n'
                "        if _h3_910_audio_disabled():\n"
                "            audio_t = 0\n",
            ),
        ],
        "_h3_910_audio_disabled",
    )

    denoise = root / "stages/denoising.py"
    edit(
        denoise,
        [
            (
                "    audio_target_rows = audio_rows[positive.audio_target_slice]\n"
                "    batch.audio_latents = minimax_h3_unpack_audio_tokens(\n"
                "        audio_target_rows, audio_t=ctx.audio_t * 2, "
                "audio_channel=2\n"
                "    )\n",
                "    audio_target_rows = audio_rows[positive.audio_target_slice]\n"
                "    if int(ctx.audio_t) == 0:\n"
                "        # video-only: audio latent is empty, nothing to unpack\n"
                "        batch.audio_latents = torch.zeros((2, 32, 0), "
                "dtype=torch.float32)\n"
                "    else:\n"
                "        batch.audio_latents = minimax_h3_unpack_audio_tokens(\n"
                "            audio_target_rows, audio_t=ctx.audio_t * 2, "
                "audio_channel=2\n"
                "        )\n",
            ),
        ],
        "video-only: audio latent is empty",
    )

    decode = root / "stages/decoding.py"
    edit(
        decode,
        [
            (
                "        # DP is rejected, so rank 0 is the only final media "
                "owner.  Decode the\n",
                "        if int(audio_latent.shape[-1]) == 0:\n"
                "            # Ascend 910 runs video-only: no audio VAE decode, "
                "no audio stream.\n"
                "            visual_frames = "
                "server_args.pipeline_config.post_decoding(\n"
                "                visual_frames, server_args\n"
                "            )\n"
                "            return OutputBatch(\n"
                "                output=visual_frames,\n"
                "                audio=None,\n"
                "                audio_sample_rate=None,\n"
                "                trajectory_timesteps=batch.trajectory_timesteps,\n"
                "                trajectory_latents=batch.trajectory_latents,\n"
                "                rollout_trajectory_data="
                "batch.rollout_trajectory_data,\n"
                "                trajectory_decoded=None,\n"
                "                metrics=batch.metrics,\n"
                "                noise_pred=None,\n"
                "            )\n"
                "\n"
                "        # DP is rejected, so rank 0 is the only final media "
                "owner.  Decode the\n",
            ),
            (
                '        result.add_check("audio", batch.audio, '
                "[V.is_tensor, V.with_dims(3)])\n"
                '        result.add_check("audio_sample_rate", '
                "batch.audio_sample_rate, V.positive_int)\n",
                "        if batch.audio is not None:\n"
                '            result.add_check("audio", batch.audio, '
                "[V.is_tensor, V.with_dims(3)])\n"
                "            result.add_check(\n"
                '                "audio_sample_rate", '
                "batch.audio_sample_rate, V.positive_int\n"
                "            )\n",
            ),
        ],
        "video-only: no audio VAE decode",
    )

    adapter = root / "video_adapter.py"
    edit(
        adapter,
        [
            ("import json\n", "import json\nimport os\n"),
            (
                "    video_streams = [\n"
                "        stream\n"
                "        for stream in streams\n"
                '        if isinstance(stream, dict) and stream.get("codec_type") '
                '== "video"\n'
                "    ]\n",
                '    _audio_disabled = os.environ.get("H3_910_DISABLE_AUDIO", "1") '
                '== "1"\n'
                "    video_streams = [\n"
                "        stream\n"
                "        for stream in streams\n"
                '        if isinstance(stream, dict) and stream.get("codec_type") '
                '== "video"\n'
                "    ]\n",
            ),
            (
                "    if len(streams) != 2 or len(video_streams) != 1 or "
                "len(audio_streams) != 1:\n"
                "        raise RuntimeError(\n"
                '            "generated MiniMax H3 MP4 must contain exactly one '
                'video stream and "\n'
                '            f"one audio stream, got {len(video_streams)} video, "\n'
                '            f"{len(audio_streams)} audio, and {len(streams)} '
                'total streams"\n'
                "        )\n"
                "    video_stream = video_streams[0]\n"
                "    audio_stream = audio_streams[0]\n",
                "    expected_audio_streams = 0 if _audio_disabled else 1\n"
                "    if (\n"
                "        len(streams) != 1 + expected_audio_streams\n"
                "        or len(video_streams) != 1\n"
                "        or len(audio_streams) != expected_audio_streams\n"
                "    ):\n"
                "        raise RuntimeError(\n"
                '            "generated MiniMax H3 MP4 must contain exactly one '
                'video stream and "\n'
                '            f"{expected_audio_streams} audio stream(s), got "\n'
                '            f"{len(video_streams)} video, {len(audio_streams)} '
                'audio, and "\n'
                '            f"{len(streams)} total streams"\n'
                "        )\n"
                "    video_stream = video_streams[0]\n"
                "    audio_stream = audio_streams[0] if audio_streams else {}\n",
            ),
            (
                "    expected_sample_rate = "
                "MiniMaxH3PipelineConfig.output_audio_sample_rate\n",
                "    expected_sample_rate = (\n"
                "        None\n"
                "        if _audio_disabled\n"
                "        else MiniMaxH3PipelineConfig.output_audio_sample_rate\n"
                "    )\n",
            ),
            (
                "    expected_channels = "
                "MiniMaxH3PipelineConfig.output_audio_channels\n",
                "    expected_channels = (\n"
                "        None\n"
                "        if _audio_disabled\n"
                "        else MiniMaxH3PipelineConfig.output_audio_channels\n"
                "    )\n",
            ),
            (
                "    try:\n"
                '        audio_duration = float(audio_stream.get("duration") or '
                "0.0)\n"
                "    except (TypeError, ValueError):\n"
                "        audio_duration = 0.0\n"
                "    if audio_duration <= 0:\n",
                "    try:\n"
                '        audio_duration = float(audio_stream.get("duration") or '
                "0.0)\n"
                "    except (TypeError, ValueError):\n"
                "        audio_duration = 0.0\n"
                "    if _audio_disabled:\n"
                "        audio_duration = duration\n"
                "    if audio_duration <= 0:\n",
            ),
            (
                '    if audio_codec != "aac":\n',
                '    if not _audio_disabled and audio_codec != "aac":\n',
            ),
        ],
        "_audio_disabled",
    )


def _patch_h3_packed_bucket() -> None:
    """Widen the packed-sequence alignment so prompt length stops recompiling.

    The DiT compiles per tensor shape and ``seq_len`` is rounded to a multiple of
    the native 64-row alignment, so every new prompt-length bin costs a 2-5
    minute operator compile. Tail padding already sits in its own varlen segment
    (``cu_seqlens = [0, used, seq_len]``), so rounding up to ``H3_PACKED_BUCKET``
    rows only adds padding rows that never attend to real rows. Default ``0``
    keeps the stock 64-row behaviour.
    """
    path = (
        VENDOR
        / "python/sglang/multimodal_gen/runtime/pipelines_core/stages"
        / "model_specific_stages/minimax_h3/packed_sequence.py"
    )
    if not path.is_file():
        raise SystemExit(f"MiniMax H3 packed-sequence target missing: {path}")
    text = path.read_text(encoding="utf-8")
    if "H3_PACKED_BUCKET" in text:
        print("MiniMax H3 packed bucket already applied", path)
        return

    helper = '''def _h3_packed_alignment() -> int:
    """Alignment used to round ``used`` up to ``seq_len``."""
    import os

    try:
        bucket = int(os.environ.get("H3_PACKED_BUCKET", "0") or 0)
    except ValueError:
        bucket = 0
    if bucket <= MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT:
        return MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
    return (
        bucket // MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
        * MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
    )


'''
    align = "MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT"
    # ref2va builder (8-space) first: the 4-space literal is a substring of it.
    replacements = [
        (
            "        seq_len = (\n"
            f"            (used + {align} - 1)\n"
            f"            // {align}\n"
            f"            * {align}\n"
            "        )",
            "        _packed_align = _h3_packed_alignment()\n"
            "        seq_len = (used + _packed_align - 1) // _packed_align * _packed_align",
        ),
        (
            "    seq_len = (\n"
            f"        (used + {align} - 1)\n"
            f"        // {align}\n"
            f"        * {align}\n"
            "    )",
            "    _packed_align = _h3_packed_alignment()\n"
            "    seq_len = (used + _packed_align - 1) // _packed_align * _packed_align",
        ),
    ]
    anchor = "def _keyframe_cond_frame_indices("
    if anchor not in text:
        raise SystemExit("MiniMax H3 packed bucket anchor not found")
    patched = 0
    for old, new in replacements:
        if old in text:
            text = text.replace(old, new)
            patched += 1
    if not patched:
        raise SystemExit("MiniMax H3 packed bucket seq_len anchor not found")
    text = text.replace(anchor, helper + anchor, 1)
    path.write_text(text, encoding="utf-8")
    print("patched MiniMax H3 packed bucket", path)


def main() -> int:
    if not (VENDOR / "python/sglang").is_dir():
        print("SGLang python tree missing at", VENDOR, file=sys.stderr)
        return 1
    _copy_adapters()
    enum_file = _find_enum_file()
    print("enum_file", enum_file)
    if enum_file is None:
        raise SystemExit("AttentionBackendEnum not found")
    _patch_enum(enum_file)
    _patch_npu_selector()
    _patch_h3_precision()
    _patch_h3_model_dtype()
    _patch_h3_qwen3vl_fp16_bridge()
    _patch_h3_vae_reflection_pad_nd()
    _patch_h3_vae_attention()
    _patch_h3_vae_swiglu()
    _patch_h3_vae_stack_tiling()
    _patch_h3_audio_owner_only()
    _patch_h3_910_disable_audio()
    _patch_h3_packed_bucket()
    _patch_h3_final_latent_snapshot()
    _patch_h3_offload_copy_profiler()
    _patch_h3_exact_gemm_layout()
    _patch_qwen3vl_position_ids_zero_offset()
    _patch_qwen_vl_vision_packed_segments_zero_offset()
    _patch_h3_tp8_manifest_loading()
    _patch_external_torchrun_group_reuse()
    _patch_legacy910_hccl_timeout()
    _patch_h3_int32_indices()
    _patch_h3_import_cycle()
    _patch_prepare_server_args()
    _patch_h3_warmup_duration()
    _patch_h3_two_phase_warmup_builder()
    _patch_registry_pipeline_cycle()
    _patch_h3_full_world_guard()
    _patch_rank_work_evidence()
    _patch_h3_dit_step_context()
    _patch_h3_denoise_hbm_gate()
    _patch_h3_denoise_boundary_trace()
    _patch_h3_dit_forward_snapshot()
    _patch_h3_dit_outer_step_profile()
    _patch_h3_block_gap_profile()
    _patch_h3_modulation_inner_profile()
    _patch_h3_modulation_custom_op()
    _patch_h3_embed_step_profile()
    _patch_h3_video_projection_profile()
    _patch_h3_video_slice_copy()
    _patch_h3_audio_slice_copy()
    _patch_h3_stage_exact_caches()
    _patch_h3_video_local_replication()
    _patch_h3_timestep_embedding_cache()
    _patch_h3_final_adaln_exact_cache()
    _patch_h3_usp_profile()
    _patch_fail_closed_executor()
    _normalize_rank_work_evidence()
    print("APPLY_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
