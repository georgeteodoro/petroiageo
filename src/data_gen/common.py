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

def find_wells(top):
    """Return [(well_id, x, y), ...] sorted by well_id.

    `top` is the z=0 plane (x_len, y_len), with at least the fields
    "real" and "well_id". Wells are points with real == RealValues.real.
    """
    xs, ys = np.nonzero(top["real"] == RealValues.real)
    ids = top["well_id"][xs, ys]
    order = np.argsort(ids, kind="stable")
    return [(int(ids[i]), int(xs[i]), int(ys[i])) for i in order]


POINT_DTYPE = np.dtype([
    ("x", np.int32),
    ("y", np.int32),
    ("z", np.int32),
    ("phi", np.float32),
    ("real", np.int32),
    ("ring", np.int32),
    ("well_id", np.int32),
])
