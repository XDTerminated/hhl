"""Compare exported cell-centred fields at matched time (port of compare_tornado_grids.m).

Caller must ensure physical parameters, final time and dt are matched.
"""

import os
from types import SimpleNamespace

import numpy as np

from .config import OUTPUT_DIR
from .io import read_table, savemat_struct, write_table
from .plots import INK, SERIES, _grid, _save, plt

VARS = ["uz_mps", "ur_mps", "utheta_mps", "pressure_Pa"]
LABELS = ["Axial velocity (m/s)", "Radial velocity (m/s)", "Tangential velocity (m/s)", "Gauge pressure (Pa)"]


def _field(T, name, z, r):
    # Map coordinates explicitly rather than assuming input CSV row order.
    i = np.searchsorted(z, T["z_m"])
    j = np.searchsorted(r, T["r_m"])
    assert np.allclose(z[i], T["z_m"]) and np.allclose(r[j], T["r_m"])
    index = np.ravel_multi_index((i, j), (z.size, r.size))
    assert np.unique(index).size == T["z_m"].size, "Duplicate CSV coordinates."
    values = np.zeros(z.size * r.size)
    values[index] = T[name]
    return values.reshape(z.size, r.size)


def compare_tornado_grids(coarseFile, fineFile, outputDir=None):
    if outputDir is None:
        outputDir = os.path.join(OUTPUT_DIR, "grid_comparison")
    os.makedirs(outputDir, exist_ok=True)
    C = read_table(coarseFile)
    F = read_table(fineFile)
    zc = np.unique(C["z_m"])
    rc = np.unique(C["r_m"])
    zf = np.unique(F["z_m"])
    rf = np.unique(F["r_m"])
    assert zf.size == 2 * zc.size and rf.size == 2 * rc.size, (
        "This volume-restriction diagnostic requires refinement by two in both directions."
    )
    assert C["z_m"].size == zc.size * rc.size and F["z_m"].size == zf.size * rf.size
    dzc = zc[1] - zc[0]
    drc = rc[1] - rc[0]
    dzf = zf[1] - zf[0]
    drf = rf[1] - rf[0]
    assert np.max(np.abs(zc - zf.reshape(-1, 2).mean(axis=1))) < 1e-9
    assert np.max(np.abs(rc - rf.reshape(-1, 2).mean(axis=1))) < 1e-9
    assert abs(dzc - 2 * dzf) < 1e-9 and abs(drc - 2 * drf) < 1e-9
    cv = np.stack([_field(C, v, zc, rc) for v in VARS], axis=2)
    fv = np.stack([_field(F, v, zf, rf) for v in VARS], axis=2)
    # Cylindrical-volume restriction of each 2x2 fine block (weights r).
    wf = np.tile(rf, (zf.size, 1))[:, :, None]
    blockSum = lambda a: a.reshape(zc.size, 2, rc.size, 2, -1).sum(axis=(1, 3))
    restricted = blockSum(fv * wf) / blockSum(np.broadcast_to(wf, fv.shape))
    weights = np.tile(rc, (zc.size, 1)) * dzc * drc
    metrics = {"Field": [], "RelativeWeightedL2Difference": [], "WeightedRMSDifference": [], "MaxAbsDifference": []}
    for k, v in enumerate(VARS):
        diff = cv[:, :, k] - restricted[:, :, k]
        ref = restricted[:, :, k]
        metrics["Field"].append(v)
        metrics["RelativeWeightedL2Difference"].append(np.sqrt(np.sum(weights * diff**2) / np.sum(weights * ref**2)))
        metrics["WeightedRMSDifference"].append(np.sqrt(np.sum(weights * diff**2) / np.sum(weights)))
        metrics["MaxAbsDifference"].append(np.max(np.abs(diff)))
    comparison = SimpleNamespace(fieldMetrics=SimpleNamespace(**{k: np.array(v) for k, v in metrics.items()}))
    e = cv[:, :, :3] - restricted[:, :, :3]
    ref = restricted[:, :, :3]
    comparison.combinedVelocityDifference = np.sqrt(
        np.sum(weights * np.sum(e**2, axis=2)) / np.sum(weights * np.sum(ref**2, axis=2))
    )
    comparison.coarseGrid = [zc.size, rc.size]
    comparison.fineGrid = [zf.size, rf.size]
    comparison.coarseFile = coarseFile
    comparison.fineFile = fineFile
    heights = [0.5, 3, 6, 10]
    core = {
        k: []
        for k in (
            "Height_m",
            "CoarsePeakSwirl_mps",
            "FinePeakSwirl_mps",
            "CoarsePeakRadius_m",
            "FinePeakRadius_m",
            "CoarseOuterMinusInnerPressure_Pa",
            "FineOuterMinusInnerPressure_Pa",
        )
    }
    profileCols = [
        "Height_m",
        "Radius_m",
        "CoarseUz",
        "CoarseUr",
        "CoarseSwirl",
        "CoarsePressure",
        "InterpolatedFineUz",
        "InterpolatedFineUr",
        "InterpolatedFineSwirl",
        "InterpolatedFinePressure",
    ]
    profiles = {k: [] for k in profileCols}
    fig, axs = plt.subplots(4, 4, figsize=(16, 11.5), constrained_layout=True)
    interpz = lambda zz, grid, values: np.array([np.interp(zz, grid, values[:, j]) for j in range(values.shape[1])])
    for h, z in enumerate(heights):
        cp = np.column_stack([interpz(z, zc, cv[:, :, k]) for k in range(4)])
        fp = np.column_stack([interpz(z, zf, fv[:, :, k]) for k in range(4)])
        for k in range(4):
            ax = axs[h, k]
            ax.plot(rc, cp[:, k], "o-", color=SERIES[1], markersize=3, lw=1.2, label=f"{zc.size} x {rc.size}")
            ax.plot(rf, fp[:, k], "-", color=SERIES[0], lw=1.5, label=f"{zf.size} x {rf.size}")
            _grid(ax)
            ax.set_title(f"z = {z:g} m: {LABELS[k]}", loc="left", fontsize=9)
            ax.set_xlabel("r (m)")
            if h == 0 and k == 0:
                ax.legend(loc="best")
        ci = int(np.argmax(cp[:, 2]))
        fi = int(np.argmax(fp[:, 2]))
        for key, val in zip(
            core, [z, cp[ci, 2], fp[fi, 2], rc[ci], rf[fi], cp[-1, 3] - cp[0, 3], fp[-1, 3] - fp[0, 3]]
        ):
            core[key].append(val)
        for j in range(rc.size):
            ff = [np.interp(rc[j], rf, fp[:, k]) for k in range(4)]
            for key, val in zip(profileCols, [z, rc[j], *cp[j, :], *ff]):
                profiles[key].append(val)
    fig.suptitle(
        "Final-state grid comparison: radial profiles at matched physical heights", color=INK, fontweight="semibold"
    )
    _save(fig, os.path.join(outputDir, "radial_profiles.png"))
    comparison.coreMetrics = SimpleNamespace(**{k: np.array(v) for k, v in core.items()})
    write_table(os.path.join(outputDir, "field_differences.csv"), metrics)
    write_table(os.path.join(outputDir, "core_metrics.csv"), core)
    write_table(os.path.join(outputDir, "profiles_common_radii.csv"), profiles)
    savemat_struct(os.path.join(outputDir, "grid_comparison.mat"), comparison=comparison)
    d = comparison.combinedVelocityDifference
    print(f"Grid {zc.size}x{rc.size} vs {zf.size}x{rf.size}; combined velocity difference = {d:.6g} ({100 * d:.3f}%)")
    for k in range(4):
        print(
            f"  {VARS[k]:>12}: rel L2 {metrics['RelativeWeightedL2Difference'][k]:.4g}, "
            f"max abs {metrics['MaxAbsDifference'][k]:.4g}",
            flush=True,
        )
    return comparison
