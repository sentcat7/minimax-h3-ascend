"""Validate official MiniMax-H3 spatial VAE tile coverage and TP8 assignment.

The implementation mirrors `AutoencoderKL.split_tiles` used by the vendored
MiniMax-H3 VAE. It produces metadata only; it does not decode a VAE.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Tile:
    tile_id: int
    rank: int
    row: int
    column: int
    y: int
    x: int
    height: int
    width: int


def split_tiles(input_len: int, tile_size: int, overlap_min: int, vae_ratio: int) -> tuple[list[int], list[int], list[int]]:
    if tile_size >= input_len:
        return [0], [input_len], []
    count = math.ceil(input_len / tile_size)
    while True:
        overlaps = [overlap_min] * (count - 1)
        remaining = tile_size * count - sum(overlaps) - input_len
        if remaining >= 0:
            break
        count += 1
    for index in range(remaining // vae_ratio):
        overlaps[index % (count - 1)] += vae_ratio
    starts = [0]
    for overlap in overlaps:
        starts.append(starts[-1] + tile_size - overlap)
    return starts, [tile_size] * count, overlaps


def build_plan(height: int, width: int, tile_size: int, overlap_min: int, vae_ratio: int, world_size: int) -> dict[str, object]:
    y_starts, y_lengths, y_overlaps = split_tiles(height, tile_size, overlap_min, vae_ratio)
    x_starts, x_lengths, x_overlaps = split_tiles(width, tile_size, overlap_min, vae_ratio)
    tiles: list[Tile] = []
    for row, (y, tile_height) in enumerate(zip(y_starts, y_lengths)):
        for column, (x, tile_width) in enumerate(zip(x_starts, x_lengths)):
            tile_id = len(tiles)
            tiles.append(Tile(tile_id, tile_id % world_size, row, column, y, x, tile_height, tile_width))
    assignments = {str(rank): [tile.tile_id for tile in tiles if tile.rank == rank] for rank in range(world_size)}
    if len(tiles) < world_size or any(not task_ids for task_ids in assignments.values()):
        raise RuntimeError(f"official tile plan has insufficient work for {world_size} ranks: {assignments}")
    return {
        "profile": {"height": height, "width": width, "tile_size": tile_size, "tile_overlap_min": overlap_min, "vae_ratio": vae_ratio, "world_size": world_size},
        "y": {"starts": y_starts, "lengths": y_lengths, "overlaps": y_overlaps},
        "x": {"starts": x_starts, "lengths": x_lengths, "overlaps": x_overlaps},
        "tile_count": len(tiles),
        "tiles": [asdict(tile) for tile in tiles],
        "assignments": assignments,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--tile-overlap-min", type=int, default=64)
    parser.add_argument("--vae-ratio", type=int, default=16)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = build_plan(args.height, args.width, args.tile_size, args.tile_overlap_min, args.vae_ratio, args.world_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}: {plan['tile_count']} tiles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
