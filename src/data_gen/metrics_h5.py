#!/usr/bin/env python3
"""Print metrics for an HDF5 grid produced by gen_h5.py.

Metrics:
  * count of points per real value
  * count of points per well_id with non-empty real value
  * count of points per ring value with non-empty real value
"""
import argparse
from collections import Counter

import h5py
import numpy as np

from common import (POINT_DTYPE, POROSITY_DSET_NAME, REAL_NAMES, RealValues,
                    find_wells)


def _add_counts(counter, values):
    vals, counts = np.unique(values, return_counts=True)
    for v, c in zip(vals.tolist(), counts.tolist()):
        counter[v] += c


def compute_metrics(path, dataset=POROSITY_DSET_NAME, slab=None):
    """Return (real_counts, well_counts, ring_counts, well_coords).

    The first three are Counters; well_coords maps well_id -> (x, y),
    taken from the well columns found on z=0.

    Reads the dataset one x-slab at a time, and only the needed fields,
    so memory stays bounded for large grids.
    """
    real_counts, well_counts, ring_counts = Counter(), Counter(), Counter()
    fields = ["real", "well_id", "ring"]

    with h5py.File(path, "r") as f:
        dset = f[dataset]
        if dset.dtype != POINT_DTYPE:
            raise ValueError(f"dtype mismatch: file has {dset.dtype}, "
                             f"expected {POINT_DTYPE}")
        x_len, y_len, z_len = dset.shape

        top = dset.fields(["real", "well_id"])[:, :, 0]
        well_coords = {wid: (x, y) for wid, x, y in find_wells(top)}

        if slab is None:
            # ~64 MB per read, rounded to whole chunks along x
            plane_bytes = y_len * z_len * sum(POINT_DTYPE[n].itemsize for n in fields)
            slab = max(1, (64 * 2**20) // plane_bytes)
            cx = dset.chunks[0] if dset.chunks else 1
            slab = max(cx, (slab // cx) * cx)
        slab = min(slab, x_len)

        for x0 in range(0, x_len, slab):
            x1 = min(x0 + slab, x_len)
            block = dset.fields(fields)[x0:x1]
            real = block["real"].ravel()
            _add_counts(real_counts, real)

            mask = real != RealValues.empty
            _add_counts(well_counts, block["well_id"].ravel()[mask])
            _add_counts(ring_counts, block["ring"].ravel()[mask])

    return real_counts, well_counts, ring_counts, well_coords


def well_label(wid, well_coords):
    x, y = well_coords.get(wid, ("-", "-"))
    return f"{wid} ({x}, {y})"


def real_name(v):
    return REAL_NAMES[v] if 0 <= v < len(REAL_NAMES) else f"unknown({v})"


def print_table(title, header, rows):
    print(f"\n{title}")
    w = max([len(header)] + [len(str(k)) for k, _ in rows])
    print(f"  {header:<{w}}  {'count':>12}")
    for k, c in rows:
        print(f"  {str(k):<{w}}  {c:>12,}")
    print(f"  {'total':<{w}}  {sum(c for _, c in rows):>12,}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", default="porosity.h5")
    p.add_argument("--dataset", default=POROSITY_DSET_NAME)
    args = p.parse_args()

    real_counts, well_counts, ring_counts, well_coords = compute_metrics(
        args.input, args.dataset)

    # all enum values listed, including zero counts
    keys = sorted(set(range(len(REAL_NAMES))) | set(real_counts))
    print_table("Points per real value", "real",
                [(real_name(k), real_counts[k]) for k in keys])
    print_table("Points per well_id (real != empty)", "well_id (x, y)",
                [(well_label(k, well_coords), c)
                 for k, c in sorted(well_counts.items())])
    print_table("Points per ring (real != empty)", "ring",
                sorted(ring_counts.items()))


if __name__ == "__main__":
    main()
    