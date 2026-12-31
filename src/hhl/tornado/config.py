"""Case configurations, in SI units.

Ports of tornado_config.m, tornado_ground_mesh.m and tornado_full_scale_config.m.
"""

import os
from types import SimpleNamespace

import numpy as np

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.normpath(os.path.join(PACKAGE_DIR, "..", "..", ".."))
DATA_DIR = os.path.join(REPO_DIR, "data", "tornado")  # reference results from MATLAB
OUTPUT_DIR = os.path.join(REPO_DIR, "output", "tornado")


def tornado_config():
    """Agreed dimensional simulator case."""
    c = SimpleNamespace()
    c.H = 11.0
    c.R = 8.0
    c.h = 3.0
    c.r0 = 3.0
    c.urIn = -0.20
    c.uthetaIn = 0.30
    c.uzIn = 0.0
    c.inletProfile = "constant"  # 'udf' uses height-dependent radial/swirl profiles
    c.udfLengthScale = 0.01
    c.udfVelocityScale = 0.01
    c.udfReferenceHeight = 20.0  # reference height (m) in the original UDF
    # urIn/uthetaIn prescribe constant mode only; abs(urIn) also defines the
    # reference speed in the existing nondimensional matrix coordinates.
    c.nu = 1.5e-5
    c.rho = 1.20
    c.groundBC = "free-slip"  # 'no-slip' sets radial and swirl speed to zero at z=0
    c.Nz = 44
    c.Nr = 32  # h and r0 must coincide with grid faces.
    c.dt = 0.01
    c.T = 20.0
    c.frozenSteps = [1, 5, 10]
    c.solveMode = "sequential"  # or 'all-at-once' for complete frozen-window solves
    c.marchingPredictor = "assembled"  # N=1 alternative: 'matrix-free' stencil action
    c.snapshotEvery = 100
    c.progressEvery = 500
    c.cflLimit = 0.8
    c.outputDir = os.path.join(OUTPUT_DIR, "results")
    c.makePlots = True
    # Check one frozen window by an actual sparse space-time saddle system.
    # This check is separate from the production sequential frozen runs.
    c.checkAllAtOnce = True
    c.allAtOnceSteps = 5
    return c


def tornado_ground_mesh(c, nLower=80, nUpper=96):
    """Smooth exponential stretching on each side of the inlet height h."""
    assert nLower >= 4 and nUpper >= 4
    c = copy_config(c)
    s = np.arange(nLower + 1) / nLower
    t = np.arange(nUpper + 1) / nUpper
    lower = c.h * np.expm1(s) / np.expm1(1)
    upper = c.h + (c.H - c.h) * np.expm1(0.6 * t) / np.expm1(0.6)
    c.zFaces = np.concatenate([lower, upper[1:]])
    c.Nz = nLower + nUpper
    return c


def tornado_full_scale_config():
    """Original geometry, half of the original UDF velocities."""
    c = tornado_config()
    c.H = 1100.0
    c.R = 800.0
    c.h = 300.0
    c.r0 = 300.0
    c.inletProfile = "udf"
    c.udfLengthScale = 1.0
    c.udfVelocityScale = 0.5
    c.udfReferenceHeight = 20.0
    c.uzIn = 0.0
    # These constants set bookkeeping/reference speed; UDF mode sets the inlet.
    c.urIn = -10.0
    c.uthetaIn = 15.0
    c.nu = 1.5e-5
    c.rho = 1.2
    c.groundBC = "no-slip"
    c = tornado_ground_mesh(c, 80, 96)
    c.Nr = 128
    c.dt = 0.01
    c.T = 600.0
    c.frozenSteps = [1, 5, 10]
    c.solveMode = "sequential"
    c.marchingPredictor = "matrix-free"
    c.checkAllAtOnce = False
    c.snapshotEvery = 200
    c.progressEvery = 4000
    c.outputDir = os.path.join(OUTPUT_DIR, "full_scale_half_udf")
    return c


_INT_FIELDS = {"Nz", "Nr", "snapshotEvery", "progressEvery", "allAtOnceSteps"}
_BOOL_FIELDS = {"makePlots", "checkAllAtOnce"}
_STR_FIELDS = {"groundBC", "solveMode", "outputDir", "inletProfile", "marchingPredictor"}


def config_from_dict(d):
    """Rebuild a config from a loaded MAT struct (MATLAB stores small numbers as uint8)."""
    c = SimpleNamespace()
    for key, value in d.items():
        if key in _STR_FIELDS:
            value = str(value)
        elif key == "frozenSteps":
            value = [int(v) for v in np.atleast_1d(value)]
        elif key == "zFaces":
            value = np.asarray(value, dtype=float).ravel()
        elif key in _INT_FIELDS:
            value = int(value)
        elif key in _BOOL_FIELDS:
            value = bool(value)
        else:
            value = float(value)
        setattr(c, key, value)
    return c


def copy_config(c):
    out = SimpleNamespace(**vars(c))
    if hasattr(out, "zFaces"):
        out.zFaces = np.array(out.zFaces, dtype=float)
    return out
