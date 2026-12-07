from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

VENDOR = Path(os.environ.get(
    "SGLANG_VENDOR",
    "/data/h3/src/minimax-h3-legacy-ascend910/vendor/sglang/python",
))
sys.path.insert(0, str(VENDOR))

from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_910_exact import (
    Ascend910ExactImpl,
)


def dense_reference(q, k, v, scale):
    if q.shape[1] != k.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    qh = q.transpose(0, 1).float()
    kh = k.transpose(0, 1).float()
    vh = v.transpose(0, 1).float()
    scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
    return torch.matmul(torch.softmax(scores, dim=-1), vh).transpose(0, 1).to(q.dtype)


def make_qkv(tokens, heads, dim, kv_heads=None, seed=0):
    kv_heads = kv_heads or heads
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(tokens, heads, dim, dtype=torch.float16, generator=generator)
    k = torch.randn(tokens, kv_heads, dim, dtype=torch.float16, generator=generator)
    v = torch.randn(tokens, kv_heads, dim, dtype=torch.float16, generator=generator)
    return q, k, v


def test_matches_cpu_reference():
    impl = Ascend910ExactImpl(4, 16, False, 0.25)
    q, k, v = make_qkv(29, 4, 16, seed=7)
    out = impl._segment_attention(q, k, v)
    torch.testing.assert_close(out.float(), dense_reference(q, k, v, 0.25).float(), atol=3e-2, rtol=3e-2)
    assert torch.isfinite(out).all()


def test_padding_suffix_does_not_affect_real_tokens():
    os.environ["H3_910_SKIP_PADDING_SUFFIX"] = "1"
    impl = Ascend910ExactImpl(2, 8, False, 0.5)
    real, padding, dim, heads = 7, 9, 8, 2
    q, k, v = make_qkv(real + padding, heads, dim, seed=11)
    boundaries = torch.tensor([0, real, real + padding], dtype=torch.int32)
    out = impl.forward_varlen(q, k, v, cu_seqlens=boundaries, max_seqlen=real)
    expected = impl._segment_attention(q[:real], k[:real], v[:real])
    torch.testing.assert_close(out[:real].float(), expected.float(), atol=3e-2, rtol=3e-2)
    assert torch.count_nonzero(out[real:]) == 0
    q_changed = q.clone()
    q_changed[real:] = 9.0
    out_changed = impl.forward_varlen(q_changed, k, v, cu_seqlens=boundaries, max_seqlen=real)
    torch.testing.assert_close(out_changed[:real].float(), out[:real].float(), atol=0, rtol=0)


def test_rejects_bf16():
    impl = Ascend910ExactImpl(2, 8, False, 0.5)
    q = torch.randn(4, 2, 8, dtype=torch.bfloat16)
    try:
        impl._segment_attention(q, q, q)
    except TypeError:
        return
    raise AssertionError("bf16 should be rejected")


def test_gqa_head_expansion():
    impl = Ascend910ExactImpl(8, 8, False, 0.25, num_kv_heads=2)
    q, k, v = make_qkv(13, 8, 8, kv_heads=2, seed=3)
    out = impl._segment_attention(q, k, v)
    torch.testing.assert_close(out.float(), dense_reference(q, k, v, 0.25).float(), atol=3e-2, rtol=3e-2)


def test_causal_attention():
    impl = Ascend910ExactImpl(2, 8, True, 0.5)
    q, k, v = make_qkv(9, 2, 8, seed=23)
    out = impl._segment_attention(q, k, v)
    qh, kh, vh = q.transpose(0, 1).float(), k.transpose(0, 1).float(), v.transpose(0, 1).float()
    scores = torch.matmul(qh, kh.transpose(-1, -2)) * 0.5
    causal_mask = torch.triu(torch.ones(9, 9, dtype=torch.bool), diagonal=1)
    reference = (torch.softmax(scores.masked_fill(causal_mask, float("-inf")), dim=-1) @ vh).transpose(0, 1).half()
    torch.testing.assert_close(out.float(), reference.float(), atol=3e-2, rtol=3e-2)


def test_npu_causal_matches_cpu_reference():
    import torch_npu  # noqa: F401

    impl = Ascend910ExactImpl(2, 8, True, 0.5)
    q, k, v = make_qkv(9, 2, 8, seed=29)
    expected = impl._segment_attention(q, k, v)
    q_npu, k_npu, v_npu = (tensor.to("npu:1") for tensor in (q, k, v))
    actual = impl._segment_attention(q_npu, k_npu, v_npu).cpu()
    torch.testing.assert_close(actual.float(), expected.float(), atol=3e-2, rtol=3e-2)


if __name__ == "__main__":
    test_matches_cpu_reference()
    test_padding_suffix_does_not_affect_real_tokens()
    test_rejects_bf16()
    test_gqa_head_expansion()
    test_causal_attention()
    test_npu_causal_matches_cpu_reference()
    print("attention tests passed")

