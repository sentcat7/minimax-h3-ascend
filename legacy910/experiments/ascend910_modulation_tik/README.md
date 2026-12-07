# Legacy Ascend 910 modulation TIK experiment

This directory is an isolated go/no-go experiment for the MiniMax-H3
indexed modulation hot path.  It is not loaded by the production server.

The first gate is deliberately small:

```bash
python compile_capability_probe.py --output-dir /tmp/h3-modulation-capability
```

The probe targets `Ascend910` explicitly and requires one TIK kernel to
compile separate FP16/FP32 `vec_add`, `vec_mul`, FP16-to-FP32 `vec_conv`,
FP32-to-FP16 `vec_conv(round_mode="none")`, and GM/UB `data_move`
instructions.  The generated files must be inspected before any full-size
kernel or production integration is attempted.

Stop this experiment if the probe cannot target legacy `Ascend910`, if an
operation is lowered to AI CPU or an implicit format conversion, or if the
generated instruction sequence contracts multiply and add.

After the capability operator is bitwise exact on a real NPU, run
`run_rounding_gate_npu.py` through the detached wrapper.  The second gate
compares raw output bits against the installed PyTorch NPU eager path for all
65,536 FP16 encodings and for every adjacent finite FP16 midpoint plus its
FP32 predecessor and successor.  Production-shape work is forbidden until
all phases report zero mismatches.

The production-shape gate is a separate isolated OPP and extension.  It fixes
the measured TP8 rank-local shape at `[78336, 5376]`, loads each core's index
rows once, and only reloads a parameter tile when the contiguous index run
changes.  Its harness requires full-output bitwise parity and a four-call
combined p50 no greater than 25 ms before any server integration is allowed.
The static TIK ABI keeps each of the six AdaLN slots at `[9, 5376]` and the
production gate exercises indices `0..8`.  At runtime FL2VA may have one,
two, or three unique timesteps in a denoise forward, so its native tables are
legally `[3, 5376]`, `[6, 5376]`, or `[9, 5376]`.  The Python adapter appends
unreachable zero rows to the narrower tiny tables; it never expands a
`[78336, 5376]` activation and does not change the original combined indices.
