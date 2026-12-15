#!/usr/bin/env python3
"""Generate a random seismic feature cube as .npy.

The cube shape (x_len, y_len, z_len) is taken from a porosity HDF5 file.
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


def gen_feature(npy_path, shape, seed=99):
    print(f"[gen_feature] Cube shape: {shape}")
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
    p.add_argument("--output", "-o", default="NEAR.npy")
    p.add_argument("--dataset", default=common.POROSITY_DSET_NAME)
    p.add_argument("--seed", type=int, default=99)
    args = p.parse_args()

    shape = read_shape(args.input, args.dataset)
    gen_feature(args.output, shape, args.seed)


if __name__ == "__main__":
    main()
    