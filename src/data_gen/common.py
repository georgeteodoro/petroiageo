"""Shared definitions for the porosity HDF5 scripts."""
import numpy as np

POROSITY_DSET_NAME = "p"
PHI_MAX = 15.0  # upper bound for random porosity values
MAX_SEISMIC_VAL = 15.0  # upper bound for random seismic feature values


def enum(*sequential, **named):
    enums = dict(zip(sequential, range(len(sequential))), **named)
    return type("Enum", (), enums)


REAL_NAMES = ("real", "propagated", "canal", "canal_expanded", "expanded",
              "empty", "none")
RealValues = enum(*REAL_NAMES)

# Dataset attribute names (metadata)
WELLS_ATTR = "wells"    # int32 array (n_wells, 3): rows of [well_id, x, y]

DEFAULT_WINDOW = 3  # feature padding on each side of every axis


def wells_to_attr(wells):
    """[(well_id, x, y), ...] -> int32 array (n, 3) for an HDF5 attribute."""
    return np.asarray(wells, dtype=np.int32).reshape(-1, 3)


def read_wells(attrs):
    """Return [(well_id, x, y), ...] sorted by well_id from dataset attrs."""
    if WELLS_ATTR not in attrs:
        raise ValueError(f"'{WELLS_ATTR}' metadata not found; "
                         "regenerate the file with gen_h5.py")
    arr = np.asarray(attrs[WELLS_ATTR]).reshape(-1, 3)
    return sorted((int(w), int(x), int(y)) for w, x, y in arr)


POINT_DTYPE = np.dtype([
    ("x", np.int32),
    ("y", np.int32),
    ("z", np.int32),
    ("phi", np.float32),
    ("real", np.int32),
    ("ring", np.int32),
    ("well_id", np.int32),
])
