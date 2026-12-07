#!/usr/bin/env python3
"""Compile both static production-shape TIK operators in isolated folders."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tbe" / "impl"))

from h3_gate_residual_production import h3_gate_residual_production
from h3_modulate_affine_production import h3_modulate_affine_production


TOKENS = 78336
HIDDEN = 5376
PARAM_ROWS = 9
INDEX_TOKENS = 78480


def descriptor(shape, dtype):
    normalized = list(shape)
    return {
        "shape": normalized,
        "ori_shape": normalized,
        "dtype": dtype,
        "format": "ND",
        "ori_format": "ND",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir == Path("/") or output_dir.exists():
        raise SystemExit("--output-dir must be a fresh non-root path")
    output_dir.mkdir(parents=True)

    affine_dir = output_dir / "affine"
    affine_dir.mkdir()
    os.chdir(affine_dir)
    h3_modulate_affine_production(
        descriptor((TOKENS, HIDDEN), "float32"),
        descriptor((PARAM_ROWS, HIDDEN), "float16"),
        descriptor((PARAM_ROWS, HIDDEN), "float16"),
        descriptor((INDEX_TOKENS,), "int32"),
        descriptor((TOKENS, HIDDEN), "float16"),
        "h3_modulate_affine_production_probe",
    )

    gate_dir = output_dir / "gate"
    gate_dir.mkdir()
    os.chdir(gate_dir)
    h3_gate_residual_production(
        descriptor((TOKENS, HIDDEN), "float32"),
        descriptor((PARAM_ROWS, HIDDEN), "float16"),
        descriptor((TOKENS, HIDDEN), "float16"),
        descriptor((INDEX_TOKENS,), "int32"),
        descriptor((TOKENS, HIDDEN), "float32"),
        "h3_gate_residual_production_probe",
    )

    files = sorted(
        str(path.relative_to(output_dir))
        for path in output_dir.rglob("*")
        if path.is_file()
    )
    print(
        json.dumps(
            {
                "schema": "h3-modulation-tik-production-compile/v1",
                "soc": "Ascend910",
                "shape": [TOKENS, HIDDEN],
                "parameter_shape": [PARAM_ROWS, HIDDEN],
                "files": files,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
