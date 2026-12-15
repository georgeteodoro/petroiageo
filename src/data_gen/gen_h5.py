#!/usr/bin/env python3
"""Create a synthetic 3D porosity grid in HDF5.

Each point is a compound record (see common.POINT_DTYPE):
x, y, z, phi, real, ring, well_id. Shape is (x_len, y_len, z_len), 0-based,
with z as depth (last axis; each chunk spans the full depth).

Empty points: phi=0, real=empty, ring=-1, well_id=-1.
Well points (full z column at a random x, y): phi in [0, PHI_MAX),
real=real, ring=0, well_id=0..num_wells-1.

The whole cube is built in memory and written to HDF5 once at the end.
"""
import argparse
import pathlib

import h5py
import numpy as np
from tqdm import tqdm

import common
from common import PHI_MAX


def build_empty_cube(hypercube_shape):
    """Return an in-memory (x, y, z) cube with coordinates and empty values."""
    x_len, y_len, z_len = hypercube_shape
    cube = np.empty(hypercube_shape, dtype=common.POINT_DTYPE)

    # One xy-plane template: x/y coordinates and default values never change
    plane = np.empty((x_len, y_len), dtype=common.POINT_DTYPE)
    plane["x"] = np.arange(x_len, dtype=np.int32)[:, None]
    plane["y"] = np.arange(y_len, dtype=np.int32)[None, :]
    plane["phi"] = 0
    plane["real"] = common.RealValues.empty
    plane["ring"] = -1
    plane["well_id"] = -1

    for k in tqdm(range(z_len), desc="[gen_h5] z planes", unit="plane"):
        plane["z"] = k
        cube[:, :, k] = plane
    return cube


def add_random_wells(cube, num_wells, rng):
    """Fill `num_wells` full-depth columns at distinct random (x, y).

    Returns [(well_id, x, y), ...].
    """
    x_len, y_len, z_len = cube.shape
    if num_wells < 0 or num_wells > x_len * y_len:
        raise ValueError(f"num_wells must be in [0, {x_len * y_len}], got {num_wells}")

    # distinct xy positions: sample flat indices without replacement
    flat = rng.choice(x_len * y_len, size=num_wells, replace=False)
    xs, ys = np.unravel_index(flat, (x_len, y_len))

    wells = []
    for well_id, (x, y) in enumerate(zip(xs.tolist(), ys.tolist())):
        col = cube[x, y, :]  # view into the cube
        col["phi"] = rng.uniform(0, PHI_MAX, size=z_len).astype(np.float32)
        col["real"] = common.RealValues.real
        col["ring"] = 0
        col["well_id"] = well_id
        wells.append((well_id, x, y))
    return wells


def write_cube(h5_path, cube, dset_name=common.POROSITY_DSET_NAME,
               chunk_shape=None, attrs=None):
    """Write the whole cube to a new HDF5 file in one go.

    chunk_shape defaults to (100, 100, z_len); each dimension is clipped
    to the cube shape, since HDF5 chunks can't exceed a fixed-size dataset.
    attrs (dict) is stored as metadata on the dataset.
    """
    x_len, y_len, z_len = cube.shape
    if chunk_shape is None:
        chunk_shape = (100, 100, z_len)
    chunk_shape = tuple(min(c, s) for c, s in zip(chunk_shape, cube.shape))
    print(f"[gen_h5] Chunk shape: {chunk_shape}")

    h5_path = pathlib.Path(h5_path)
    h5_path.parent.mkdir(exist_ok=True, parents=True)
    print(f"[gen_h5] Writing {h5_path}")
    with h5py.File(h5_path, "w") as f:
        dset = f.create_dataset(dset_name, data=cube, chunks=chunk_shape)
        for k, v in (attrs or {}).items():
            dset.attrs[k] = v


def generate(h5_path, hypercube_shape, num_wells=10,
             dset_name=common.POROSITY_DSET_NAME, seed=99, chunk_shape=None):
    if len(hypercube_shape) != 3 or min(hypercube_shape) <= 0:
        raise ValueError(f"invalid shape {hypercube_shape}")
    print(f"[gen_h5] Hypercube shape: {hypercube_shape}")

    rng = np.random.default_rng(seed)
    cube = build_empty_cube(hypercube_shape)

    wells = add_random_wells(cube, num_wells, rng)
    print(f"[gen_h5] {len(wells)} wells (well_id: x, y):")
    for well_id, x, y in wells:
        print(f"  {well_id}: ({x}, {y})")

    attrs = {common.WELLS_ATTR: common.wells_to_attr(wells)}
    write_cube(h5_path, cube, dset_name, chunk_shape, attrs)


def parse_dim(s):
    """Parse 'X,Y,Z' into a tuple of three positive ints."""
    try:
        dims = tuple(int(v) for v in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid value '{s}', expected X,Y,Z")
    if len(dims) != 3 or min(dims) <= 0:
        raise argparse.ArgumentTypeError(f"invalid value '{s}', expected 3 positive ints")
    return dims


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dim", type=parse_dim, required=True,
                   help="x,y,z sizes (z = depth), e.g. 100,200,300")
    p.add_argument("--chunk", type=parse_dim, default=None,
                   help="HDF5 chunk shape x,y,z, e.g. 100,100,300 "
                        "(default: 100,100,z_len; clipped to --dim)")
    p.add_argument("--wells", type=int, default=10,
                   help="number of random wells to generate (default: 10)")
    p.add_argument("--output", "-o", default="porosity.h5")
    p.add_argument("--dataset", default=common.POROSITY_DSET_NAME)
    p.add_argument("--seed", type=int, default=99,
                   help="random seed for reproducible output (default: 99)")
    args = p.parse_args()
    generate(args.output, args.dim, args.wells, args.dataset, args.seed,
             args.chunk)


if __name__ == "__main__":
    main()
    