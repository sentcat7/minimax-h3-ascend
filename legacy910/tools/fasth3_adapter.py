# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Parser and layout utilities adapted from vllm-project/vllm-omni
# vllm_omni/diffusion/models/minimax_h3/fasth3.py
# Upstream SHA256: f503c060dcd0698b3bde2cf364110212cf4de06000dd64b02eaef197a4a461af
from __future__ import annotations
import logging
from collections.abc import Mapping, Iterable
from dataclasses import dataclass, field
from pathlib import Path
import torch
from safetensors import safe_open
logger=logging.getLogger(__name__)

FASTH3_FORMAT = "fastvideo-lora-v2"

FASTH3_MANIFEST = "adapter_manifest.json"

FASTH3_BASE_MODEL = "MiniMaxAI/MiniMax-H3"

_FASTH3_IDENTITY_KEY = "finetuned_model"

_FASTH3_IDENTITY_NAMESPACE = "fastvideo/"

_FASTH3_IDENTITY_MARKER = "fasth3"

FASTH3_SUPPORTED_TASKS = frozenset({"t2va"})

_LORA_A = ".lora_A.weight"

_LORA_B = ".lora_B.weight"

_DIFF = ".diff"

_DIFF_B = ".diff_b"

_SET_WEIGHT = ".set_weight"

_MODEL_LEVEL_TARGETS = {
    "proj_in": "video_patch_proj",
    "proj_out": "final_layer.video_out",
    "audio_proj_in": "audio_patch_proj",
    "audio_proj_out": "final_layer.audio_out",
    "context_embedder": "condition_proj",
    "time_embedder.linear_1": "time_embedder.proj_in",
    "time_embedder.linear_2": "time_embedder.proj_out",
    "norm_out.linear": "final_layer.adaln_proj.linear",
    "norm_out.norm": "final_layer.norm",
    "token_refiner.final_norm": "token_refiner.final_norm",
}

_PLAIN, _QKV_Q, _QKV_K, _QKV_V, _SWAP_HALVES = "plain", "q", "k", "v", "swap_halves"

_QKV_SLOTS = (_QKV_Q, _QKV_K, _QKV_V)

_BLOCK_TARGETS = {
    "attn.to_q": ("attn.qkv_proj", _QKV_Q),
    "attn.to_k": ("attn.qkv_proj", _QKV_K),
    "attn.to_v": ("attn.qkv_proj", _QKV_V),
    "attn.to_out.0": ("attn.out_proj", _PLAIN),
    "attn.to_gate_compress": ("attn.to_gate_compress", _PLAIN),
    "attn.norm_q": ("attn.q_norm", _PLAIN),
    "attn.norm_k": ("attn.k_norm", _PLAIN),
    "ff.net.0.proj": ("mlp.fc1", _SWAP_HALVES),
    "ff.net.2": ("mlp.fc2", _PLAIN),
    "adaln_proj.linear": ("adaln_proj.linear", _PLAIN),
    "norm1": ("norm1", _PLAIN),
    "norm2": ("norm2", _PLAIN),
}

_H3_DIT_ATTENTION_ROLE = "self"

_BLOCK_PREFIXES = (
    ("token_refiner.refiner_blocks.", "token_refiner.blocks."),
    ("transformer_blocks.", "blocks."),
)

class FastH3AdapterError(ValueError):
    """The artifact is a FastH3 adapter, but it cannot be applied as one."""

@dataclass
class _ParamPatch:
    """Everything the adapter contributes to one native parameter."""
    low_rank: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = field(default_factory=dict)
    diff: torch.Tensor | None = None
    layout: str = _PLAIN

def _swap_halves(tensor: torch.Tensor) -> torch.Tensor:
    """Exchange the two halves of a fused gate/up matrix.

    The diffusers export stores the feed-forward projection value-first while
    H3's native ``mlp.fc1`` is gate-first, so a delta computed in the diffusers
    layout has to be swapped before it can be added to the native parameter.
    """
    if tensor.shape[0] % 2:
        raise FastH3AdapterError(f"fused gate/up delta must split evenly, got {tuple(tensor.shape)}")
    first, second = tensor.chunk(2, dim=0)
    return torch.cat((second, first), dim=0)

def _place_in_grouped_qkv(deltas: Mapping[str, torch.Tensor], *, head_dim: int) -> torch.Tensor:
    """Interleave per-projection deltas into H3's grouped QKV layout.

    The checkpoint stores one head group at a time as ``[q, k, v]``, which is
    what :func:`_reorder_grouped_qkv_to_qkv` unpacks on the way in. A delta
    built from the separate diffusers projections has to be folded back into
    that order.
    """
    missing = sorted(set(_QKV_SLOTS) - set(deltas))
    if missing:
        raise FastH3AdapterError(f"grouped QKV delta is missing its {missing} projections")
    parts = []
    for slot in _QKV_SLOTS:
        delta = deltas[slot]
        if delta.shape[0] % head_dim:
            raise FastH3AdapterError(
                f"QKV {slot} delta rows {delta.shape[0]} are not a multiple of head_dim {head_dim}"
            )
        parts.append(delta.reshape(delta.shape[0] // head_dim, head_dim, *delta.shape[1:]))
    groups = parts[0].shape[0]
    if any(part.shape[0] != groups for part in parts):
        raise FastH3AdapterError("QKV projections disagree on the number of head groups")
    return torch.cat(parts, dim=1).reshape(groups * 3 * head_dim, *parts[0].shape[2:])

def _resolve_native_target(module: str) -> tuple[str, str, tuple[str, int] | None] | None:
    """Map an adapter module path to ``(native path, layout, block)``.

    ``block`` is the ``(native block prefix, index)`` the module sits in, or
    ``None`` for a model-level one. Coverage is checked per block, so the index
    has to survive the mapping rather than being folded into the path.
    """
    native = _MODEL_LEVEL_TARGETS.get(module)
    if native is not None:
        return native, _PLAIN, None
    for adapter_prefix, native_prefix in _BLOCK_PREFIXES:
        if not module.startswith(adapter_prefix):
            continue
        remainder = module[len(adapter_prefix) :]
        index, _, suffix = remainder.partition(".")
        if not index.isdigit():
            return None
        target = _BLOCK_TARGETS.get(suffix)
        if target is None:
            return None
        native_suffix, layout = target
        return f"{native_prefix}{index}.{native_suffix}", layout, (native_prefix, int(index))
    return None

def _split_adapter_key(name: str) -> tuple[str, str] | None:
    """Split an adapter tensor name into ``(module path, role)``."""
    for marker, role in (
        (_LORA_A, "lora_a"),
        (_LORA_B, "lora_b"),
        (_DIFF_B, "diff_b"),
        (_DIFF, "diff"),
        (_SET_WEIGHT, "set_weight"),
    ):
        if name.endswith(marker):
            return name[: -len(marker)], role
    return None

def _is_fasth3_release(metadata: Mapping[str, str]) -> bool:
    """Whether this is a FastH3 release rather than merely FastVideo's format.

    Claiming on the container alone would fuse an ordinary H3 adapter into the
    checkpoint and put every request on a four-step schedule it was never
    distilled for, and so would a bare ``fasth3`` substring: an adapter someone
    else named after the student is not the student.
    """
    if metadata.get("format") != FASTH3_FORMAT:
        return False
    identity = metadata.get(_FASTH3_IDENTITY_KEY, "").lower()
    if not identity.startswith(_FASTH3_IDENTITY_NAMESPACE) or _FASTH3_IDENTITY_MARKER not in identity:
        return False
    # Only held against a file that states it.
    base_model = metadata.get("base_model")
    return base_model is None or base_model.casefold() == FASTH3_BASE_MODEL.casefold()

def _check_declared_counts(
    metadata: Mapping[str, str],
    counted: Mapping[str, int],
    *,
    weights_path: Path,
) -> None:
    """Hold the artifact to the tensor counts its own metadata declares.

    The writer of the ``fastvideo-lora-v2`` format records how many tensors of
    each kind it emitted, which is the one statement in the file about its own
    completeness. A truncated or partially re-exported artifact is otherwise
    indistinguishable from a small one, so a claimed file has to carry all of
    them rather than opt out by omission.
    """
    for key, seen in counted.items():
        declared = metadata.get(key)
        if declared is None:
            raise FastH3AdapterError(
                f"{weights_path} declares the FastH3 identity but omits {key}; "
                "a claimed adapter has to state what it emitted"
            )
        try:
            expected = int(declared)
        except (TypeError, ValueError) as exc:
            raise FastH3AdapterError(f"{weights_path} declares a non-numeric {key}={declared!r}") from exc
        if expected != seen:
            raise FastH3AdapterError(
                f"{weights_path} declares {key}={expected} but carries {seen}; the adapter is incomplete "
                "and would leave most of the transformer on base H3 weights"
            )

def _check_block_coverage(
    seen: Mapping[str, set[int]],
    *,
    expected: Mapping[str, int],
    weights_path: Path,
) -> None:
    """Every block of the model this adapter is loaded against must be edited.

    The release drops tensors training left unchanged, so per-parameter
    coverage is legitimately sparse - but a distilled student touches every
    block, so a block with no edits at all means the artifact does not match
    this model.
    """
    for prefix, count in expected.items():
        indices = seen.get(prefix, set())
        wanted = set(range(count))
        if indices == wanted:
            continue
        missing = sorted(wanted - indices)
        extra = sorted(indices - wanted)
        raise FastH3AdapterError(
            f"{weights_path} edits {len(indices)} of the model's {count} {prefix}* blocks "
            f"(missing={missing[:5]}, unknown={extra[:5]}); it is not an adapter for this checkpoint"
        )

class FastH3WeightFusion:

    def __init__(self, *, source: Path, patches: Mapping[str, _ParamPatch], head_dim: int, requires_vsa: bool, injections: Mapping[str, torch.Tensor] | None=None) -> None:
        self._source = source
        self._patches = dict(patches)
        self._head_dim = head_dim
        self.requires_vsa = requires_vsa
        self._injections = dict(injections or {})
        self._injected: set[str] = set()
        self._applied: set[str] = set()
        self._device: torch.device | None = None

    @classmethod
    def from_path(cls, path: str | Path, *, head_dim: int, num_blocks: int, num_refiner_blocks: int) -> FastH3WeightFusion | None:
        """Build a fusion from an adapter file or directory, else ``None``.

        Returning ``None`` keeps every other ``--lora-path`` artifact on the
        dynamic LoRA route; only a file carrying the FastH3 release identity is
        claimed here.

        The block counts are the model's, and the artifact has to cover them:
        claiming a partial adapter would switch the server onto the four-step
        contract while most of the transformer still held base H3 weights.
        """
        weights_path = _resolve_adapter_file(path)
        if weights_path is None:
            return None
        patches: dict[str, _ParamPatch] = {}
        gate_tensors: list[str] = []
        injections: dict[str, torch.Tensor] = {}
        unmapped: list[str] = []
        blocks_seen: dict[str, set[int]] = {}
        counted = {'low_rank_tensors': 0, 'diff_tensors': 0}
        with safe_open(weights_path, framework='pt', device='cpu') as checkpoint:
            metadata = checkpoint.metadata() or {}
            if not _is_fasth3_release(metadata):
                return None
            for name in checkpoint.keys():
                split = _split_adapter_key(name)
                if split is None:
                    unmapped.append(name)
                    continue
                module, role = split
                target = _resolve_native_target(module)
                if role == 'set_weight':
                    if target is None:
                        unmapped.append(name)
                        continue
                    native_module, _, block = target
                    if block is not None:
                        blocks_seen.setdefault(block[0], set()).add(block[1])
                    gate_tensors.append(name)
                    injections[f'{native_module}.weight'] = checkpoint.get_tensor(name)
                    continue
                if target is None:
                    unmapped.append(name)
                    continue
                native_module, layout, block = target
                if block is not None:
                    blocks_seen.setdefault(block[0], set()).add(block[1])
                counted['diff_tensors' if role in ('diff', 'diff_b') else 'low_rank_tensors'] += 1
                native_param = f"{native_module}.{('bias' if role == 'diff_b' else 'weight')}"
                patch = patches.setdefault(native_param, _ParamPatch(layout=layout))
                tensor = checkpoint.get_tensor(name)
                if role in ('diff', 'diff_b'):
                    if patch.diff is not None:
                        raise FastH3AdapterError(f'duplicate {role} for {native_param}')
                    patch.diff = tensor
                else:
                    a, b = patch.low_rank.get(layout, (None, None))
                    patch.low_rank[layout] = (tensor, b) if role == 'lora_a' else (a, tensor)
        if unmapped:
            raise FastH3AdapterError(f'FastH3 adapter at {weights_path} has {len(unmapped)} tensors that name no known H3 parameter: {sorted(unmapped)[:5]}')
        _check_declared_counts(metadata, {**counted, 'set_weight_tensors': len(gate_tensors)}, weights_path=weights_path)
        _check_block_coverage(blocks_seen, expected={'blocks.': num_blocks, 'token_refiner.blocks.': num_refiner_blocks}, weights_path=weights_path)
        for native_param, patch in patches.items():
            for slot, (a, b) in patch.low_rank.items():
                if a is None or b is None:
                    raise FastH3AdapterError(f'FastH3 adapter has an unpaired factor for {native_param} slot {slot!r}')
            if patch.diff is not None and patch.layout != _PLAIN:
                raise FastH3AdapterError(f'FastH3 adapter carries a full-rank delta for {native_param}, which H3 stores in the {patch.layout!r} fused layout; this loader can only place low-rank factors there')
        fusion = cls(source=weights_path, patches=patches, head_dim=head_dim, requires_vsa=bool(gate_tensors), injections=injections)
        logger.info('FastH3 adapter %s: rank=%s, parameters patched=%d, low-rank=%s, diff=%s, set_weight=%d', weights_path, metadata.get('rank', '?'), len(patches), metadata.get('low_rank_tensors', '?'), metadata.get('diff_tensors', '?'), len(gate_tensors))
        return fusion

    @staticmethod
    def _widen(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Move to ``device``, then widen to float32.

        Asking ``Tensor.to`` for a device and a dtype at once converts on the
        host and ships twice the bytes; splitting it moves bfloat16 and widens
        on the accelerator.
        """
        return tensor.to(device, non_blocking=True).to(torch.float32)

    def fuse(self, name: str, weight: torch.Tensor) -> torch.Tensor:
        """Return ``weight`` with this adapter's contribution added."""
        patch = self._patches.get(name)
        if patch is None:
            return weight
        self._applied.add(name)
        device = self._compute_device(weight)
        delta: torch.Tensor | None = None
        if patch.low_rank:
            if patch.layout in _QKV_SLOTS:
                per_slot = {slot: self._widen(b, device) @ self._widen(a, device) for slot, (a, b) in patch.low_rank.items()}
                delta = _place_in_grouped_qkv(per_slot, head_dim=self._head_dim)
            else:
                a, b = patch.low_rank[patch.layout]
                if patch.layout == _SWAP_HALVES:
                    b = _swap_halves(b)
                delta = self._widen(b, device) @ self._widen(a, device)
        if patch.diff is not None:
            diff = self._widen(patch.diff, device)
            delta = diff if delta is None else delta + diff
        if delta is None:
            return weight
        if delta.shape != weight.shape:
            raise FastH3AdapterError(f'FastH3 delta for {name} has shape {tuple(delta.shape)}, parameter is {tuple(weight.shape)}')
        return delta.add_(weight.to(device, non_blocking=True)).to(weight.dtype)

    def validate_fully_applied(self, loaded: Iterable[str] | None=None) -> None:
        """Close the fusion: every edit must have met its parameter.

        A silently unapplied delta is the failure mode that matters here: the
        model would load and generate, just not as the distilled student. The
        weights are loaded once, so the mapped payloads are dropped afterwards
        rather than held for the life of the process.

        ``loaded`` is the set of parameter names ``load_weights`` actually
        consumed. A gate is assigned rather than fused, so it lands on a module
        the base transformer does not have; if that module was never built,
        ``load_weights`` only logs a skip and the server would serve a
        zero-initialized gate. Yielding a tensor is not evidence it arrived, so
        the injections are closed against that set when it is available.
        """
        missing = sorted(set(self._patches) - self._applied)
        if missing:
            raise FastH3AdapterError(f'FastH3 adapter edits {len(missing)} parameters the checkpoint never provided: {missing[:5]}')
        arrived = self._injected if loaded is None else set(loaded)
        uninjected = sorted(set(self._injections) - arrived)
        if uninjected:
            raise FastH3AdapterError(f'FastH3 adapter assigns {len(uninjected)} parameters that never reached the model: {uninjected[:5]}')
        for patch in self._patches.values():
            patch.low_rank.clear()
            patch.diff = None
        self._injections.clear()

    def _compute_device(self, weight):
        return torch.device('cpu')

def _safetensors_metadata(path: Path) -> Mapping[str, str]:
    """The header metadata of a safetensors file, or ``{}`` if unreadable."""
    try:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            return checkpoint.metadata() or {}
    except Exception:  # noqa: BLE001 - a path that will not open is simply not ours
        return {}

def _resolve_adapter_file(path: str | Path) -> Path | None:
    """Find the single adapter file at ``path``, or ``None``."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate if candidate.suffix == ".safetensors" else None
    if not candidate.is_dir():
        return None
    named = candidate / "adapter_model.safetensors"
    if named.is_file():
        return named
    files = sorted(candidate.glob("*.safetensors"))
    if len(files) == 1:
        return files[0]
    # The published repository bundles four variants under one root, marked by an
    # adapter_manifest.json. Such a bundle is ambiguous rather than loadable - but
    # only hold that against a directory that actually carries FastH3 artifacts;
    # an unrelated multi-shard LoRA stays on the dynamic route via ``None``.
    if (candidate / FASTH3_MANIFEST).is_file() or any(
        _is_fasth3_release(_safetensors_metadata(file)) for file in files
    ):
        raise FastH3AdapterError(
            f"{candidate} holds several FastH3 adapters; point --lora-path at one variant "
            "(for example dense-datafree/adapter_model.safetensors)"
        )
    return None
