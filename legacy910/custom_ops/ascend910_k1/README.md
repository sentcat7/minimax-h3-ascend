# Legacy Ascend 910 MiniMax-H3 K1 TIK FlashAttention

This directory freezes the production ABI for the first K1 scope:

- non-causal dense attention only;
- FP16 Q/K/V;
- shape `[T, 7, 128]` for Q, K, and V;
- contiguous, zero-offset tensors;
- no packed/varlen kernel ABI, causal mask, or GQA.

The Python backend may execute packed/varlen input by validating the packed
boundaries, materializing each non-empty segment as a contiguous zero-offset
tensor, and invoking this dense ABI once per segment. Padding suffixes remain
zero. The C++ operator itself deliberately stays dense and segment-local.

`csrc/registration.cpp` registers `h3_legacy910::attention_k1` for
PrivateUse1/torch_npu and dispatches one online-softmax TIK kernel. No full
`T x T` score tensor is allocated and no host-side block-pair loop remains.
The kernel source comes from the pinned Apache-2.0 `acctransformer` submodule
(https://github.com/mindspore-ai/acctransformer, commit `1ed103dc579219d580ed2168623489ad9b25ce8b`, see `.gitmodules`);
the local patch adds H3's D=128 and T<=65536 contract.

Initialize the pinned source, install an isolated OPP, then build the bridge:

```bash
git submodule update --init third_party/acctransformer
legacy910/custom_ops/ascend910_k1/install_tik_opp.sh /data/h3/opp/h3-fa-tik
python setup.py build_ext --inplace
```

or a Torch-configured CMake build. Point
`H3_ASCEND910_K1_LIBRARY` at the resulting shared library.  The target gate is
an NPU oracle comparison plus a long-sequence memory/runtime smoke; successful
compilation alone is not sufficient to claim production readiness. On the
d801 target, the accepted gate was cosine `0.9999994` at T=128 and a
T=38912 steady median of `79.78 ms`, versus roughly `1.11 s` for the old
host-loop K1 path.
