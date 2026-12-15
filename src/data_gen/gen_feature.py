#!/usr/bin/env python3
"""Generate a random seismic feature cube as .npy.

The cube shape is the porosity HDF5 shape padded by `window` on each side
of every axis: (x_len + 2w, y_len + 2w, z_len + 2w).
Every point is a single float32 in [0, MAX_SEISMIC_VAL].
"""
import argparse
import pathlib

import h5py
import numpy as np

import common
from common import MAX_SEISMIC_VAL


def read_shape(h5_path, dset_name=common.POROSITY_DSET_NAME):
    """Return the dataset shape without loading any data."""
    with h5py.File(h5_path, "r") as f:
        return f[dset_name].shape


def gen_feature(npy_path, porosity_shape, window=common.DEFAULT_WINDOW, seed=99):
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")
    shape = tuple(s + 2 * window for s in porosity_shape)
    print(f"[gen_feature] Porosity shape: {tuple(porosity_shape)}, window: {window}")
    print(f"[gen_feature] Feature shape: {shape}")

    rng = np.random.default_rng(seed)
    feature = rng.random(shape, dtype=np.float32) * np.float32(MAX_SEISMIC_VAL)

    npy_path = pathlib.Path(npy_path)
    npy_path.parent.mkdir(exist_ok=True, parents=True)
    print(f"[gen_feature] Writing {npy_path}")
    np.save(npy_path, feature)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", default="porosity.h5",
                   help="porosity HDF5 file used for the cube shape")
    p.add_argument("--window", type=int, default=common.DEFAULT_WINDOW,
                   help=f"padding on each side of every axis "
                        f"(default: {common.DEFAULT_WINDOW})")
    p.add_argument("--output", "-o", default="NEAR.npy")
    p.add_argument("--dataset", default=common.POROSITY_DSET_NAME)
    p.add_argument("--seed", type=int, default=99)
    args = p.parse_args()

    shape = read_shape(args.input, args.dataset)
    gen_feature(args.output, shape, args.window, args.seed)


if __name__ == "__main__":
    main()
    