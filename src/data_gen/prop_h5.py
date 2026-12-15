#!/usr/bin/env python3
"""Simulate well propagation on a porosity grid produced by gen_h5.py.

Wells are read from the dataset's "wells" metadata. All metadata is
copied to the output file.
Each iteration r (1..N) adds a square ring at Chebyshev distance r around
every well. Only empty points are filled; non-empty points are never
overwritten. Every z of a ring column is updated.

New points: real=propagated, phi in [0, PHI_MAX], well_id=origin well,
ring=r. Within one iteration, wells are processed in well_id order, so
when two rings reach the same empty point the lower well_id wins.
"""
import argparse
import pathlib

import h5py
import numpy as np
from tqdm import tqdm

import common
from common import PHI_MAX, RealValues
from gen_h5 import write_cube


def read_cube(h5_path, dset_name=common.POROSITY_DSET_NAME):
    """Load the whole dataset into memory. Returns (cube, chunk_shape, attrs)."""
    print(f"[prop_h5] Reading {h5_path}")
    with h5py.File(h5_path, "r") as f:
        dset = f[dset_name]
        if dset.dtype != common.POINT_DTYPE:
            raise ValueError(f"dtype mismatch: file has {dset.dtype}, "
                             f"expected {common.POINT_DTYPE}")
        return dset[...], dset.chunks, dict(dset.attrs)


def ring_coords(cx, cy, r, x_len, y_len):
    """Coordinates of the square ring at distance r around (cx, cy).

    Built directly from the perimeter (8*r points), then clipped to
    the grid bounds.
    """
    full = np.arange(-r, r + 1)   # top and bottom rows, corners included
    side = np.arange(-r + 1, r)   # left and right columns, no corners
    xs = np.concatenate([cx + full, cx + full,
                         np.full(side.size, cx - r), np.full(side.size, cx + r)])
    ys = np.concatenate([np.full(full.size, cy - r), np.full(full.size, cy + r),
                         cy + side, cy + side])
    keep = (xs >= 0) & (xs < x_len) & (ys >= 0) & (ys < y_len)
    return xs[keep], ys[keep]


def propagate(cube, wells, iterations, rng):
    """Grow rings 1..iterations around every well, in place.

    `wells` is [(well_id, x, y), ...] in processing order.
    Returns the number of points filled per ring.
    """
    x_len, y_len, z_len = cube.shape
    print(f"[prop_h5] {len(wells)} wells from metadata")

    filled = {}
    for r in tqdm(range(1, iterations + 1), desc="[prop_h5] rings", unit="ring"):
        filled[r] = 0
        for well_id, cx, cy in wells:
            xs, ys = ring_coords(cx, cy, r, x_len, y_len)
            if xs.size == 0:
                continue

            cols = cube[xs, ys, :]  # (n, z_len) copy of the ring columns
            mask = cols["real"] == RealValues.empty
            if not mask.any():
                continue

            phi = rng.uniform(0, PHI_MAX, size=cols.shape).astype(np.float32)
            cols["phi"][mask] = phi[mask]
            cols["real"][mask] = RealValues.propagated
            cols["well_id"][mask] = well_id
            cols["ring"][mask] = r

            cube[xs, ys, :] = cols
            filled[r] += int(mask.sum())
    return filled


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", default="porosity.h5")
    p.add_argument("--iterations", "-n", type=int, required=True,
                   help="number of propagation iterations (rings)")
    p.add_argument("--output", "-o", default=None,
                   help="output file (default: <input>-itN.h5)")
    p.add_argument("--dataset", default=common.POROSITY_DSET_NAME)
    p.add_argument("--seed", type=int, default=99)
    args = p.parse_args()

    if args.iterations < 0:
        p.error("--iterations must be >= 0")

    rng = np.random.default_rng(args.seed)
    cube, chunk_shape, attrs = read_cube(args.input, args.dataset)
    wells = common.read_wells(attrs)
    filled = propagate(cube, wells, args.iterations, rng)
    for r, n in filled.items():
        print(f"  ring {r}: {n:,} points")
    output = args.output
    if output is None:
        src = pathlib.Path(args.input)
        output = src.with_name(f"{src.stem}-it{args.iterations}{src.suffix}")
    write_cube(output, cube, args.dataset, chunk_shape, attrs)


if __name__ == "__main__":
    main()
    