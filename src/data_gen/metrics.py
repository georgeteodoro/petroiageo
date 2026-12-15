#!/usr/bin/env python3
"""Print metrics for a porosity HDF5 grid or a feature .npy cube.

.h5 (porosity, from gen_h5.py / prop_h5.py):
  * field names and dtypes
  * shape and chunk shape
  * count of points per real value
  * count of points per well_id with non-empty real value
  * count of points per ring value with non-empty real value

.npy (feature, from gen_feature.py):
  * shape and dtype
"""
import argparse
import pathlib
from collections import Counter

import h5py
import numpy as np

from common import (POINT_DTYPE, POROSITY_DSET_NAME, REAL_NAMES, RealValues,
                    WELLS_ATTR, read_wells)


def _add_counts(counter, values):
    vals, counts = np.unique(values, return_counts=True)
    for v, c in zip(vals.tolist(), counts.tolist()):
        counter[v] += c


def compute_metrics(path, dataset=POROSITY_DSET_NAME, slab=None):
    """Return (real_counts, well_counts, ring_counts, well_coords, info).

    The first three are Counters; well_coords maps well_id -> (x, y),
    read from the "wells" metadata; info holds the dataset "dtype",
    "shape", "chunks" (None if not chunked) and "attrs" (metadata).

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
        info = {"dtype": dset.dtype, "shape": dset.shape, "chunks": dset.chunks,
                "attrs": dict(dset.attrs)}

        well_coords = {wid: (x, y) for wid, x, y in read_wells(dset.attrs)}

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

    return real_counts, well_counts, ring_counts, well_coords, info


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


def print_porosity_metrics(path, dataset):
    real_counts, well_counts, ring_counts, well_coords, info = compute_metrics(
        path, dataset)

    dtype = info["dtype"]
    print("Fields")
    w = max(len(n) for n in dtype.names)
    for name in dtype.names:
        print(f"  {name:<{w}}  {dtype[name]}")
    print(f"\nShape: {info['shape']}")
    print(f"Chunk shape: {info['chunks'] or 'not chunked (contiguous)'}")

    print("\nMetadata")
    for k, v in info["attrs"].items():
        if k == WELLS_ATTR:
            v = f"{len(well_coords)} wells (coordinates in well_id table)"
        print(f"  {k}: {v}")

    # all enum values listed, including zero counts
    keys = sorted(set(range(len(REAL_NAMES))) | set(real_counts))
    print_table("Points per real value", "real",
                [(real_name(k), real_counts[k]) for k in keys])
    print_table("Points per well_id (real != empty)", "well_id (x, y)",
                [(well_label(k, well_coords), c)
                 for k, c in sorted(well_counts.items())])
    print_table("Points per ring (real != empty)", "ring",
                sorted(ring_counts.items()))


def print_feature_metrics(path):
    # mmap: reads only the header, not the data
    arr = np.load(path, mmap_mode="r")
    print(f"Shape: {arr.shape}")
    print(f"Dtype: {arr.dtype}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", default="porosity.h5",
                   help="porosity .h5 or feature .npy file")
    p.add_argument("--dataset", default=POROSITY_DSET_NAME,
                   help="HDF5 dataset name (ignored for .npy)")
    args = p.parse_args()

    suffix = pathlib.Path(args.input).suffix.lower()
    if suffix in (".h5", ".hdf5"):
        print_porosity_metrics(args.input, args.dataset)
    elif suffix == ".npy":
        print_feature_metrics(args.input)
    else:
        p.error(f"unsupported file type '{suffix}', expected .h5 or .npy")


if __name__ == "__main__":
    main()
    