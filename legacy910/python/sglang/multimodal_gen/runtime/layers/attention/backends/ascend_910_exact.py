from dataclasses import dataclass
from typing import Any
import os

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


@dataclass
class Ascend910ExactMetadata:
    pass


class Ascend910ExactMetadataBuilder(AttentionMetadataBuilder):
    def __init__(self) -> None:
        pass

    def prepare(self) -> None:
        pass

    def build(self, **kwargs: dict[str, Any]) -> AttentionMetadata:
        return Ascend910ExactMetadata()


class Ascend910ExactBackend(AttentionBackend):
    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.ASCEND_910_EXACT

    @staticmethod
    def get_impl_cls() -> type["Ascend910ExactImpl"]:
        return Ascend910ExactImpl

    @staticmethod
    def get_metadata_cls() -> type["AttentionMetadata"]:
        return Ascend910ExactMetadata

    @staticmethod
    def get_builder_cls() -> type["AttentionMetadataBuilder"]:
        return Ascend910ExactMetadataBuilder

    @classmethod
    def supports_ring_rotation(cls) -> bool:
        return False


class Ascend910ExactImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_size = head_size
        self.softmax_scale = float(softmax_scale)
        self.q_block = int(os.getenv("H3_910_Q_BLOCK", "128"))
        self.kv_block = int(os.getenv("H3_910_KV_BLOCK", "512"))
        implementation = os.getenv("H3_910_ATTENTION_IMPL", "k0").strip().lower()
        if implementation not in {"k0", "k1"}:
            raise RuntimeError(
                f"H3_910_ATTENTION_IMPL must be k0 or k1, got {implementation!r}"
            )
        self._implementation = implementation
        self._k1 = None
        use_k1 = (
            implementation == "k1"
            and not causal
            and (self.num_heads, self.num_kv_heads, self.head_size) == (7, 7, 128)
        )
        if use_k1:
            from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_910_k1 import (
                Ascend910K1Impl,
            )

            self._k1 = Ascend910K1Impl(
                num_heads=num_heads,
                head_size=head_size,
                causal=causal,
                softmax_scale=softmax_scale,
                num_kv_heads=num_kv_heads,
                prefix=prefix,
                **extra_impl_args,
            )

    @staticmethod
    def _expand_kv_heads(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if q.shape[1] == k.shape[1]:
            return q, k, v
        if q.shape[1] % k.shape[1] != 0:
            raise ValueError(
                f"Q heads {q.shape[1]} must be a multiple of KV heads {k.shape[1]}"
            )
        repeat = q.shape[1] // k.shape[1]
        return (
            q,
            k.repeat_interleave(repeat, dim=1),
            v.repeat_interleave(repeat, dim=1),
        )

    def _segment_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        if self._k1 is not None:
            from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_910_k1 import (
                attention_k1,
            )
            return attention_k1(
                query,
                key,
                value,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
            )
        if query.ndim != 3:
            raise ValueError(f"Expected [T,N,D], got {tuple(query.shape)}")
        if query.dtype != torch.float16:
            raise TypeError(f"legacy 910 backend requires fp16, got {query.dtype}")
        query, key, value = self._expand_kv_heads(query, key, value)

        q = query.transpose(0, 1).contiguous()
        k = key.transpose(0, 1).contiguous()
        v = value.transpose(0, 1).contiguous()
        heads, tokens, dim = q.shape
        output = torch.empty_like(q)

        for q_start in range(0, tokens, self.q_block):
            q_stop = min(q_start + self.q_block, tokens)
            q_part = q[:, q_start:q_stop]
            rows = q_part.shape[1]
            running_max = torch.full(
                (heads, rows), -float("inf"), device=q.device, dtype=query.dtype
            )
            running_sum = torch.zeros(
                (heads, rows), device=q.device, dtype=query.dtype
            )
            accumulator = torch.zeros(
                (heads, rows, dim), device=q.device, dtype=query.dtype
            )

            for kv_start in range(0, tokens, self.kv_block):
                kv_stop = min(kv_start + self.kv_block, tokens)
                k_part = k[:, kv_start:kv_stop]
                v_part = v[:, kv_start:kv_stop]
                scores = torch.matmul(
                    q_part, k_part.transpose(-1, -2)
                ) * self.softmax_scale
                if self.causal:
                    query_positions = torch.arange(
                        q_start, q_stop, device=q.device
                    ).unsqueeze(-1)
                    key_positions = torch.arange(
                        kv_start, kv_stop, device=q.device
                    ).unsqueeze(0)
                    scores = scores.masked_fill(
                        key_positions > query_positions,
                        torch.finfo(scores.dtype).min,
                    )
                block_max = scores.amax(dim=-1)
                new_max = torch.maximum(running_max, block_max)
                old_factor = torch.exp(running_max - new_max)
                probabilities = torch.exp(scores - new_max.unsqueeze(-1))
                accumulator = (
                    accumulator * old_factor.unsqueeze(-1)
                    + torch.matmul(probabilities, v_part)
                )
                running_sum = (
                    running_sum * old_factor + probabilities.sum(dim=-1)
                )
                running_max = new_max
            output[:, q_start:q_stop] = accumulator / running_sum.unsqueeze(-1)
        return output.transpose(0, 1).contiguous()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        if query.shape[0] != 1:
            raise ValueError("legacy 910 dense wrapper supports batch size 1")
        out = self._segment_attention(query[0], key[0], value[0])
        return out.unsqueeze(0)

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if self._k1 is not None:
            return self._k1.forward_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
            )
        bounds = (
            tuple(cu_seqlens_host)
            if cu_seqlens_host is not None
            else tuple(int(item) for item in cu_seqlens.cpu().tolist())
        )
        if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != query.shape[0]:
            raise ValueError(
                f"Invalid packed boundaries {bounds} for T={query.shape[0]}"
            )

        output = torch.zeros_like(query)
        skip_h3_padding = os.getenv("H3_910_SKIP_PADDING_SUFFIX", "1") == "1"
        for index, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
            if stop <= start:
                continue
            is_h3_padding_suffix = (
                skip_h3_padding
                and len(bounds) == 3
                and index == 1
                and bounds[1] == max_seqlen
            )
            if is_h3_padding_suffix:
                continue
            output[start:stop] = self._segment_attention(
                query[start:stop], key[start:stop], value[start:stop]
            )
        return output
