"""Remaining analyses and comparisons of the tornado studies.

Ports of analyze_tornado_explicit_implicit.m, analyze_tornado_extended_errors.m,
analyze_tornado_unsteadiness.m, compare_tornado_implicit_conditioning.m,
compare_tornado_marching_grids.m, compare_tornado_ground_mesh.m and
inspect_tornado_circulation.m. Each reads saved trajectories; none reruns a flow.
"""

import os
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, onenormest, splu, spsolve

from .build import tornado_axial_grid, tornado_build, tornado_inlet_profile
from .conditioning import _interpolant, tornado_reduction
from .config import copy_config
from .core import (
    tornado_error,
    tornado_fields,
    tornado_homogeneous_projection,
    tornado_operator,
    tornado_project,
    weighted_velocity,
)
from .io import load_results, savemat_struct, write_table
from .perturbation import REALMIN, _cumtrapz, _index, load_run, tornado_circulation_history

Fv = lambda a: a.ravel(order="F")


def _response_history(m, times, base, pert, ref, refPert, own=None, ownPert=None, D0=None):
    vel = lambda y: weighted_velocity(m, y)
    last = min([times[-1]] + [r.t[-1] for r in (base, pert, ref, refPert) + ((own, ownPert) if own else ())])
    t = times[times <= last + 1e-8]
    n = t.size
    cols = {
        k: np.zeros(n)
        for k in (
            "VelocityErrorFine",
            "PressureErrorFine",
            "ResponseErrorFineCurrent",
            "ResponseErrorFineInitial",
            "FreezingVelocityErrorOwnN1",
            "FreezingResponseErrorOwnN1",
            "EnergyGain",
            "ReferenceEnergyGain",
            "OwnN1EnergyGain",
        )
    }
    for j in range(n):
        k = _index(base.t, t[j])
        kp = _index(pert.t, t[j])
        kr = _index(ref.t, t[j])
        kpr = _index(refPert.t, t[j])
        a = vel(base.snapshots[:, k])
        b = vel(pert.snapshots[:, kp])
        r = vel(ref.snapshots[:, kr])
        rp = vel(refPert.snapshots[:, kpr])
        d = b - a
        dr = rp - r
        cols["VelocityErrorFine"][j] = np.linalg.norm(a - r) / np.linalg.norm(r)
        cols["ResponseErrorFineCurrent"][j] = np.linalg.norm(d - dr) / max(np.linalg.norm(dr), REALMIN)
        cols["ResponseErrorFineInitial"][j] = np.linalg.norm(d - dr) / D0
        cols["EnergyGain"][j] = (np.linalg.norm(d) / D0) ** 2
        cols["ReferenceEnergyGain"][j] = (np.linalg.norm(dr) / D0) ** 2
        if own is not None:
            ko = _index(own.t, t[j])
            kop = _index(ownPert.t, t[j])
            o = vel(own.snapshots[:, ko])
            op = vel(ownPert.snapshots[:, kop])
            do = op - o
            cols["FreezingVelocityErrorOwnN1"][j] = np.linalg.norm(a - o) / np.linalg.norm(o)
            cols["FreezingResponseErrorOwnN1"][j] = np.linalg.norm(d - do) / max(np.linalg.norm(do), REALMIN)
            cols["OwnN1EnergyGain"][j] = (np.linalg.norm(do) / D0) ** 2
        cols["PressureErrorFine"][j] = np.linalg.norm(
            base.pressureSnapshots[:, k] - ref.pressureSnapshots[:, kr]
        ) / np.linalg.norm(ref.pressureSnapshots[:, kr])
    out = {"Time_s": t, "Elapsed_s": t - 200}
    out.update(cols)
    return out


def analyze_tornado_explicit_implicit(m, setup, outDir, oldDir):
    """Compare time integration and freezing separately, against a dt=0.000625 s explicit reference."""
    from .figures import plot_explicit_implicit

    fineBase = load_run(outDir, "reference_dt000625us_pert0.mat")
    finePert = load_run(outDir, "reference_dt000625us_pert1.mat")
    coarseBase = load_run(outDir, "reference_dt001250us_pert0.mat")
    coarsePert = load_run(outDir, "reference_dt001250us_pert1.mat")
    times = np.arange(200, 221, dtype=float)
    y0 = np.asarray(setup.initialVelocity, float)
    D0 = np.linalg.norm(
        weighted_velocity(m, y0 + np.asarray(setup.initialPerturbation, float)) - weighted_velocity(m, y0)
    )
    refHistory = _response_history(m, times, coarseBase, coarsePert, fineBase, finePert, D0=D0)
    refHistory["FreezingVelocityErrorOwnN1"][:] = np.nan
    refHistory["FreezingResponseErrorOwnN1"][:] = np.nan
    write_table(os.path.join(outDir, "reference_refinement.csv"), refHistory)
    summary = SimpleNamespace(
        referenceMaxVelocityDifference=refHistory["VelocityErrorFine"].max(),
        referenceMaxResponseDifference=refHistory["ResponseErrorFineCurrent"].max(),
    )

    def getcase(method, dt, N, disturbed):
        name = f"{method}_dt{round(dt * 1e6):06d}us_N{N:02d}_pert{int(disturbed)}.mat"
        if os.path.isfile(os.path.join(outDir, name)):
            return load_run(outDir, name)
        assert method == "explicit" and dt == 0.005, f"Missing new case: {name}"
        if disturbed:
            old = f"perturbed_N{N}_eps1e6_200to300.mat"
        elif N == 1:
            old = "reference_N1_200to600.mat"
        else:
            old = f"unperturbed_N{N}_200to300.mat"
        return load_run(oldDir, old)

    cols = [
        "Method",
        "dt",
        "N",
        "FrozenSeconds",
        "Complete",
        "EndTime_s",
        "MaximumVelocityErrorFine",
        "FinalVelocityErrorFine",
        "VelocityTimeRMSFine",
        "MaximumResponseErrorFine",
        "FinalResponseErrorFine",
        "MaximumResponseErrorInitial",
        "MaximumFreezingVelocityErrorOwnN1",
        "MaximumFreezingResponseErrorOwnN1",
        "PeakEnergyGain",
        "PeakEnergyTime_s",
        "MaximumPressureErrorFine",
        "MaximumPredictorResidual",
    ]
    rows = {k: [] for k in cols}
    checkpoints = None
    for method in ("explicit", "implicit"):
        for dt, N in ((0.005, 1), (0.005, 5), (0.005, 10), (0.01, 1), (0.02, 1)):
            base = getcase(method, dt, N, False)
            pert = getcase(method, dt, N, True)
            own = getcase(method, dt, 1, False)
            ownPert = getcase(method, dt, 1, True)
            for run, y in ((base, y0), (pert, y0 + np.asarray(setup.initialPerturbation, float))):
                assert np.linalg.norm(run.snapshots[:, 0] - y) / np.linalg.norm(y) < 1e-14, (
                    "Case did not use the same initial state."
                )
            h = _response_history(m, times, base, pert, fineBase, finePert, own, ownPert, D0)
            write_table(os.path.join(outDir, f"{method}_dt{round(dt * 1e6):06d}us_N{N:02d}_history.csv"), h)
            complete = str(base.status) == "complete" and str(pert.status) == "complete"
            ix = int(np.argmax(h["EnergyGain"]))
            residual = np.nanmax(base.predictorResidual) if hasattr(base, "predictorResidual") else np.nan
            elapsed = h["Time_s"] - h["Time_s"][0]
            rms = (
                np.sqrt(np.trapezoid(h["VelocityErrorFine"] ** 2, h["Time_s"]) / elapsed[-1])
                if elapsed[-1] > 0
                else np.nan
            )
            for key, val in zip(
                cols,
                [
                    method,
                    dt,
                    N,
                    dt * N,
                    int(complete),
                    h["Time_s"][-1],
                    h["VelocityErrorFine"].max(),
                    h["VelocityErrorFine"][-1],
                    rms,
                    h["ResponseErrorFineCurrent"].max(),
                    h["ResponseErrorFineCurrent"][-1],
                    h["ResponseErrorFineInitial"].max(),
                    h["FreezingVelocityErrorOwnN1"].max(),
                    h["FreezingResponseErrorOwnN1"].max(),
                    h["EnergyGain"][ix],
                    h["Time_s"][ix],
                    h["PressureErrorFine"].max(),
                    residual,
                ],
            ):
                rows[key].append(val)
            chosen = np.isin(h["Time_s"], [200, 205, 210, 215, 217, 220])
            cp = {k: np.asarray(v)[chosen] for k, v in h.items()}
            cp.update(
                Method=np.array([method] * chosen.sum()), dt=np.full(chosen.sum(), dt), N=np.full(chosen.sum(), N)
            )
            checkpoints = cp if checkpoints is None else {k: np.concatenate([checkpoints[k], cp[k]]) for k in cp}
    summary.summary = rows
    write_table(os.path.join(outDir, "accuracy_summary.csv"), rows)
    write_table(os.path.join(outDir, "accuracy_checkpoints.csv"), checkpoints)
    summary.config = setup.config
    summary.startTime = 200
    summary.endTime = 220
    summary.referenceDt = 0.000625
    summary.referenceCheckDt = 0.00125
    savemat_struct(os.path.join(outDir, "accuracy_analysis.mat"), summary=summary)
    plot_explicit_implicit(outDir)
    print(
        f"Fine-reference differences: bulk {summary.referenceMaxVelocityDifference:.6g}, "
        f"disturbance {summary.referenceMaxResponseDifference:.6g}."
    )
    return summary


def _extended_compare(m, base, pert, reference, refPert, D0):
    vel = lambda y: weighted_velocity(m, y)
    t = base.t
    n = t.size
    e = np.zeros(n)
    comp = np.zeros((n, 3))
    p = np.full(n, np.nan)
    rc = np.full(n, np.nan)
    ri = rc.copy()
    rg = rc.copy()
    gain = rc.copy()
    refGain = rc.copy()
    relAmp = rc.copy()
    for k in range(n):
        ix = _index(reference.t, t[k])
        v = vel(reference.snapshots[:, ix])
        u = vel(base.snapshots[:, k])
        e[k] = np.linalg.norm(u - v) / np.linalg.norm(v)
        for j in range(3):
            cells = slice(j * m.np, (j + 1) * m.np)
            comp[k, j] = np.linalg.norm(u[cells] - v[cells]) / max(np.linalg.norm(v[cells]), REALMIN)
        if hasattr(base, "pressureSnapshots"):
            p[k] = np.linalg.norm(base.pressureSnapshots[:, k] - reference.pressureSnapshots[:, ix]) / np.linalg.norm(
                reference.pressureSnapshots[:, ix]
            )
        if pert is not None:
            dr = vel(refPert.snapshots[:, ix]) - v
            d = vel(pert.snapshots[:, k]) - u
            error = np.linalg.norm(d - dr)
            rc[k] = error / max(np.linalg.norm(dr), REALMIN)
            ri[k] = error / D0
            rg[k] = error / np.linalg.norm(v)
            gain[k] = (np.linalg.norm(d) / D0) ** 2
            refGain[k] = (np.linalg.norm(dr) / D0) ** 2
            relAmp[k] = np.linalg.norm(dr) / np.linalg.norm(v)
    elapsed = t - t[0]
    valid = elapsed > 0
    rms = np.zeros(n)
    rms[valid] = np.sqrt(_cumtrapz(t, e**2)[valid] / elapsed[valid])
    respRms = np.full(n, np.nan)
    respRms[valid] = np.sqrt(_cumtrapz(t, ri**2)[valid] / elapsed[valid])
    if pert is not None:
        respRms[0] = 0
    return {
        "Time_s": t,
        "Elapsed_s": elapsed,
        "BaseVelocityError": e,
        "RunningMaxVelocityError": np.maximum.accumulate(e),
        "VelocityTimeRMS": rms,
        "BasePressureError": p,
        "ResponseErrorCurrent": rc,
        "ResponseErrorInitial": ri,
        "ResponseErrorGlobal": rg,
        "ResponseTimeRMSInitial": respRms,
        "EnergyGain": gain,
        "ReferenceEnergyGain": refGain,
        "ReferenceRelativeAmplitude": relAmp,
        "AxialVelocityError": comp[:, 0],
        "RadialVelocityError": comp[:, 1],
        "TangentialVelocityError": comp[:, 2],
    }


def _join(a, b):
    assert str(b.status) == "complete" and abs(a.t[-1] - b.t[0]) < 1e-8
    assert np.linalg.norm(a.final - b.initialVelocity) / max(np.linalg.norm(a.final), 1e-300) < 1e-14, (
        "Restart changed the state."
    )
    a.snapshots = np.hstack([a.snapshots, b.snapshots[:, 1:]])
    a.t = np.concatenate([a.t, b.t[1:]])
    if hasattr(a, "pressureSnapshots"):
        a.pressureSnapshots = np.hstack([a.pressureSnapshots, b.pressureSnapshots[:, 1:]])
    a.final = b.final
    a.endTime = b.endTime
    return a


def analyze_tornado_extended_errors(m, oldDir, outDir):
    """Instantaneous, running-maximum and RMS errors over 200 -> 600 s (frozen) and 200 -> 300 s (Carleman)."""
    from .figures import plot_extended_errors

    vel = lambda y: weighted_velocity(m, y)
    reference = load_run(oldDir, "reference_N1_200to600.mat")
    joined = lambda name: _join(load_run(oldDir, f"{name}_200to300.mat"), load_run(outDir, f"{name}_300to600.mat"))
    carjoined = lambda name: _join(load_run(oldDir, f"{name}.mat"), load_run(outDir, f"{name}_210to300.mat"))
    refPert = joined("perturbed_N1_eps1e6")
    times = reference.t
    n = times.size
    B = np.zeros(n)
    D = np.zeros(n)
    for j in range(n):
        v = vel(reference.snapshots[:, j])
        d = vel(refPert.snapshots[:, j]) - v
        B[j] = np.linalg.norm(v)
        D[j] = np.linalg.norm(d)
    D0 = D[0]
    summary = SimpleNamespace(initialDisturbanceNorm=D0, times=times, referenceDisturbanceRelativeAmplitude=D / B)
    fcols = [
        "N",
        "MaximumBaseVelocityError",
        "FinalBaseVelocityError",
        "VelocityTimeRMS",
        "MaximumBasePressureError",
        "MaximumResponseErrorCurrent",
        "FinalResponseErrorCurrent",
        "MaximumResponseErrorInitial",
        "FinalResponseErrorInitial",
        "PeakEnergyGain",
        "FinalEnergyGain",
    ]
    frows = {k: [] for k in fcols}
    checkpoints = None
    for N in (1, 5, 10):
        base, pert = (reference, refPert) if N == 1 else (joined(f"unperturbed_N{N}"), joined(f"perturbed_N{N}_eps1e6"))
        h = _extended_compare(m, base, pert, reference, refPert, D0)
        write_table(os.path.join(outDir, f"frozen_N{N}_error_history.csv"), h)
        for key, val in zip(
            fcols,
            [
                N,
                h["BaseVelocityError"].max(),
                h["BaseVelocityError"][-1],
                h["VelocityTimeRMS"][-1],
                np.nanmax(h["BasePressureError"]),
                np.nanmax(h["ResponseErrorCurrent"]),
                h["ResponseErrorCurrent"][-1],
                np.nanmax(h["ResponseErrorInitial"]),
                h["ResponseErrorInitial"][-1],
                np.nanmax(h["EnergyGain"]),
                h["EnergyGain"][-1],
            ],
        ):
            frows[key].append(val)
        chosen = np.isin(h["Time_s"], [200, 210, 225, 250, 300, 350, 400, 500, 600])
        cp = {k: np.asarray(v)[chosen] for k, v in h.items()}
        cp["Scheme"] = np.array([f"Frozen N={N}"] * chosen.sum())
        checkpoints = cp if checkpoints is None else {k: np.concatenate([checkpoints[k], cp[k]]) for k in cp}
    summary.frozen = frows
    write_table(os.path.join(outDir, "frozen_summary.csv"), frows)
    write_table(os.path.join(outDir, "frozen_error_checkpoints.csv"), checkpoints)
    # Larger-amplitude reference, carried forward from its own 300 s state.
    large = joined("perturbed_N1_eps1e4")
    scaled = np.zeros(n)
    scaledInitial = np.zeros(n)
    for j in range(n):
        v = vel(reference.snapshots[:, j])
        small = vel(refPert.snapshots[:, j]) - v
        big = vel(large.snapshots[:, j]) - v
        diff = np.linalg.norm(big / 100 - small)
        scaled[j] = diff / max(D[j], REALMIN)
        scaledInitial[j] = diff / D0
    write_table(
        os.path.join(outDir, "extended_amplitude_check.csv"),
        {
            "Time_s": times,
            "ReferenceRelativeAmplitude": D / B,
            "ReferenceEnergyGain": (D / D0) ** 2,
            "ScaledResponseErrorCurrent": scaled,
            "ScaledResponseErrorInitial": scaledInitial,
        },
    )
    summary.maximumAmplitudeCheckCurrent = scaled.max()
    summary.finalAmplitudeCheckCurrent = scaled[-1]
    summary.maximumAmplitudeCheckInitial = scaledInitial.max()
    # Carleman continues at completed local-window boundaries, with no NS reset.
    ccols = [
        "Window_s",
        "MaximumBaseVelocityError",
        "FinalBaseVelocityError",
        "VelocityTimeRMS",
        "MaximumResponseErrorCurrent",
        "FinalResponseErrorCurrent",
        "MaximumResponseErrorInitial",
        "FinalResponseErrorInitial",
    ]
    crows = {k: [] for k in ccols}
    checkpoints = None
    for window in (0.05, 0.1):
        name = f"restarted_carleman_window{round(window * 1000):03d}ms_perturbed0"
        base = carjoined(name)
        pert = carjoined("restarted_carleman_window050ms_perturbed1") if window == 0.05 else None
        h = _extended_compare(m, base, pert, reference, refPert, D0)
        write_table(os.path.join(outDir, f"carleman_window{round(1000 * window):03d}ms_error_history.csv"), h)
        for key, val in zip(
            ccols,
            [
                window,
                h["BaseVelocityError"].max(),
                h["BaseVelocityError"][-1],
                h["VelocityTimeRMS"][-1],
                np.nanmax(h["ResponseErrorCurrent"]),
                h["ResponseErrorCurrent"][-1],
                np.nanmax(h["ResponseErrorInitial"]),
                h["ResponseErrorInitial"][-1],
            ],
        ):
            crows[key].append(val)
        chosen = np.isin(h["Time_s"], [200, 210, 225, 250, 275, 300])
        cp = {k: np.asarray(v)[chosen] for k, v in h.items()}
        cp["Scheme"] = np.array([f"Carleman window={window:.2f} s"] * chosen.sum())
        checkpoints = cp if checkpoints is None else {k: np.concatenate([checkpoints[k], cp[k]]) for k in cp}
    summary.carleman = crows
    write_table(os.path.join(outDir, "carleman_summary.csv"), crows)
    write_table(os.path.join(outDir, "carleman_error_checkpoints.csv"), checkpoints)
    savemat_struct(os.path.join(outDir, "extended_analysis_summary.mat"), summary=summary)
    plot_extended_errors(outDir)
    print(
        f"Amplitude check maximum/current end: {summary.maximumAmplitudeCheckCurrent:.8g} "
        f"{summary.finalAmplitudeCheckCurrent:.8g}; initial-normalized max {summary.maximumAmplitudeCheckInitial:.8g}"
    )
    return summary


def _cell_fields(y, c, z, r):
    free = np.zeros((c.Nz + 1, c.Nr), bool)
    free[1 : c.Nz, :] = True
    free[c.Nz, r < c.r0] = True
    nu = int(free.sum())
    nv = c.Nz * (c.Nr - 1)
    u = np.zeros(free.size)
    u[np.flatnonzero(Fv(free))] = y[:nu]
    u = u.reshape(free.shape, order="F")
    radial = np.zeros((c.Nz, c.Nr + 1))
    radial[:, 1 : c.Nr] = y[nu : nu + nv].reshape((c.Nz, c.Nr - 1), order="F")
    inlet = z < c.h
    radial[inlet, -1] = tornado_inlet_profile(c, z[inlet])[0]
    uc = 0.5 * (u[:-1, :] + u[1:, :])
    vc = 0.5 * (radial[:, :-1] + radial[:, 1:])
    w = y[nu + nv :].reshape((c.Nz, c.Nr), order="F")
    return np.concatenate([Fv(uc), Fv(vc), Fv(w)]), uc, w


def _interp2(r, z, F, rq, zq):
    """MATLAB interp2(r, z, F, rq, zq, 'linear') at one point (F rows follow z)."""
    from scipy.interpolate import RegularGridInterpolator

    return float(RegularGridInterpolator((z, r), F)((zq, rq)))


def analyze_tornado_unsteadiness(files, labels, outputDir):
    """Field-change, drift and probe diagnostics from saved N=1 reference histories."""
    from .figures import plot_unsteadiness

    os.makedirs(outputDir, exist_ok=True)
    cases = []
    cols = [
        "Case",
        "MaximumSwirlAt150s",
        "MaximumSwirlAt200s",
        "MaximumSwirlChangeLast50s_percent",
        "MaximumSwirlChangeLast10s_percent",
        "KineticEnergyChangeLast50s_percent",
        "Mean1sFieldChangeLast50s_percent",
        "Mean10sFieldChangeLast50s_percent",
        "Max1sFieldChangeLast50s_percent",
        "Max10sFieldChangeLast50s_percent",
        "ProbeUzMinimumLast50s",
        "ProbeUzMaximumLast50s",
        "MaximumSwirlDrift_mps2",
        "MaximumSwirlDetrendedRMS_mps",
    ]
    rows = {k: [] for k in cols}
    for k, (path, label) in enumerate(zip(files, labels), start=1):
        result = load_results(path)
        c = result.config
        ref = result.reference
        _, z, dz, _ = tornado_axial_grid(c)
        dr = c.R / c.Nr
        r = (np.arange(1, c.Nr + 1) - 0.5) * dr
        weights = np.tile(Fv(np.outer(dz, r) * dr), 3)
        times = ref.snapshotSteps * c.dt
        n = times.size
        interval = np.median(np.diff(times))
        lag = int(round(10 / interval))
        assert abs(lag * interval - 10) < 1e-8 and lag >= 1
        change1 = np.full(n, np.nan)
        change10 = np.full(n, np.nan)
        probeUz = np.zeros(n)
        probeW = np.zeros(n)
        recent = np.zeros((weights.size, lag))
        previous = None
        for j in range(n):
            cell, uz, w = _cell_fields(ref.snapshots[:, j], c, z, r)
            denominator = np.sqrt(np.sum(weights * cell**2))
            if j > 0:
                change1[j] = np.sqrt(np.sum(weights * (cell - previous) ** 2)) / max(denominator, np.finfo(float).eps)
            slot = j % lag
            if j >= lag:
                change10[j] = np.sqrt(np.sum(weights * (cell - recent[:, slot]) ** 2)) / max(
                    denominator, np.finfo(float).eps
                )
            recent[:, slot] = cell
            previous = cell
            probeUz[j] = _interp2(r, z, uz, 0.5, 1.5)
            probeW[j] = _interp2(r, z, w, 1.5, 0.5)
        history = {
            "Time_s": times,
            "RelativeVelocityChange1s": change1,
            "RelativeVelocityChange10s": change10,
            "Uz_r05_z15_mps": probeUz,
            "Swirl_r15_z05_mps": probeW,
        }
        energy = np.pi * c.rho * np.sum(weights * cell**2)
        assert abs(energy - ref.kineticEnergy[-1]) / ref.kineticEnergy[-1] < 1e-12, (
            "Snapshot reconstruction must reproduce the stored final kinetic energy."
        )
        tail = ref.t >= c.T - 50
        tailSnap = times >= c.T - 50
        first = int(np.flatnonzero(tail)[0])
        ten = int(np.flatnonzero(ref.t >= c.T - 10)[0])
        s = SimpleNamespace(
            label=label,
            sourceFile=path,
            config=c,
            history=history,
            t=ref.t,
            maxSwirl=ref.maxSwirl,
            energy=ref.kineticEnergy,
            pressureMin=ref.pressureMin,
            pressureMax=ref.pressureMax,
        )
        s.swirl150 = ref.maxSwirl[first]
        s.swirl200 = ref.maxSwirl[-1]
        q = np.polyfit(ref.t[tail] - c.T, ref.maxSwirl[tail], 1)
        values = [
            label,
            s.swirl150,
            s.swirl200,
            100 * (s.swirl200 - s.swirl150) / max(abs(s.swirl150), np.finfo(float).eps),
            100 * (ref.maxSwirl[-1] - ref.maxSwirl[ten]) / max(abs(ref.maxSwirl[ten]), np.finfo(float).eps),
            100 * (ref.kineticEnergy[-1] - ref.kineticEnergy[first]) / ref.kineticEnergy[first],
            100 * np.nanmean(change1[tailSnap]),
            100 * np.nanmean(change10[tailSnap]),
            100 * np.nanmax(change1[tailSnap]),
            100 * np.nanmax(change10[tailSnap]),
            probeUz[tailSnap].min(),
            probeUz[tailSnap].max(),
            q[0],
            np.sqrt(np.mean((ref.maxSwirl[tail] - np.polyval(q, ref.t[tail] - c.T)) ** 2)),
        ]
        for key, val in zip(cols, values):
            rows[key].append(val)
        write_table(os.path.join(outputDir, f"case_{k}_history.csv"), history)
        cases.append(s)
    write_table(os.path.join(outputDir, "unsteadiness_summary.csv"), rows)
    plot_unsteadiness(cases, labels, outputDir)
    return SimpleNamespace(cases=cases, summary=rows)


def _condest(A):
    """1-norm condition estimate like MATLAB condest: ||A||_1 * est(||A^-1||_1)."""
    lu = splu(sp.csc_matrix(A))
    n = A.shape[0]
    inv = LinearOperator((n, n), matvec=lu.solve, rmatvec=lambda x: lu.solve(x, trans="T"), dtype=float)
    return sp.linalg.norm(A, 1) * onenormest(inv)


def compare_tornado_implicit_conditioning(sourceModel, sourceState, outDir):
    """Small transferred-grid (11x8) explicit vs implicit matrix diagnostic, N=10 windows."""
    c = copy_config(sourceModel.c)
    if hasattr(c, "zFaces"):
        del c.zFaces
    c.Nz = 11
    c.Nr = 8
    m = tornado_build(c)
    red = tornado_reduction(m)
    f = tornado_fields(sourceModel, sourceState)
    u = _interpolant((sourceModel.zf, sourceModel.r), f.uz)
    v = _interpolant((sourceModel.z, sourceModel.rf), f.ur)
    w = _interpolant((sourceModel.z, sourceModel.r), f.utheta)
    y = np.zeros(m.ny)
    o = m.opU
    y[o.rows] = u(m.zf[o.iz], m.r[o.jr])
    o = m.opV
    y[m.nuDof + o.rows] = v(m.z[o.iz], m.rf[o.jr])
    Zg, Rg = np.meshgrid(m.z, m.r, indexing="ij")
    y[m.nq :] = Fv(w(Zg, Rg))
    candidate = y
    y, _ = tornado_project(m, y)
    study = SimpleNamespace(
        transferCorrection=np.linalg.norm(red.sy * (y - candidate)) / np.linalg.norm(red.sy * candidate)
    )
    H, b, _ = tornado_operator(m, y)
    I = sp.eye(m.ny, format="csc")
    N = 10
    S = sp.eye(N, k=-1, format="csr")
    T = red.Z / red.sy[:, None]
    a0 = red.Z.T @ (red.sy * (y - red.lift))
    n = red.n
    cols = [
        "Method",
        "dt",
        "N",
        "PredictorSolveKappa2Weighted",
        "NativeFullCondest1",
        "ReducedKappa2",
        "TransformedKappa2",
        "NormK",
        "NormKpower5",
        "VelocityRecoveryError",
        "ReducedOriginalResidual",
        "NaiveImplicitReductionDifference",
    ]
    rows = {k: [] for k in cols}
    for dt in (0.005, 0.01, 0.02):
        for name in ("explicit", "implicit"):
            Z0 = sp.csr_matrix((m.np, m.np))
            if name == "explicit":
                A = (I + dt * H).tocsc()
                nxt = T + dt * (H @ T)
                liftNext = tornado_project(m, A @ red.lift + dt * b)[0]
                B0 = sp.bmat([[I, -m.Cy], [m.Dy, Z0]])
                B1 = sp.bmat([[-A, None], [None, Z0]])
                first = A @ y
                solveKappa = 1.0
                naive = np.nan
            else:
                M = (I - dt * H).tocsc()
                lu = splu(M)
                nxt = lu.solve(T)
                liftNext = tornado_project(m, lu.solve(red.lift + dt * b))[0]
                B0 = sp.bmat([[M, -(M @ m.Cy)], [m.Dy, Z0]])
                B1 = sp.bmat([[-I, None], [None, Z0]])
                first = y
                solveKappa = np.linalg.cond((red.sy[:, None] * M.toarray()) / red.sy[None, :], 2)
            K = red.Z.T @ (red.sy[:, None] * tornado_homogeneous_projection(m, nxt))
            if name == "implicit":
                projectedH = red.Z.T @ (red.sy[:, None] * (H @ T))
                Knaive = np.linalg.solve(np.eye(n) - dt * projectedH, np.eye(n))
                naive = np.linalg.norm(K - Knaive) / np.linalg.norm(K)
            g = red.Z.T @ (red.sy * (liftNext - red.lift))
            Ared = (sp.eye(N * n) - sp.kron(S, sp.csr_matrix(K))).tocsc()
            rr = np.tile(g, N)
            rr[:n] += K @ a0
            P = sp.eye(N * n, format="csr")
            Sj = sp.eye(N, format="csr")
            Kj = np.eye(n)
            for _ in range(4):
                Sj = Sj @ S
                Kj = Kj @ K
                P = P + sp.kron(Sj, sp.csr_matrix(Kj))
            A5 = (P @ Ared).tocsc()
            solved = spsolve(A5, P @ rr)
            recovered = red.lift + T @ solved[-n:]
            fullA = (sp.kron(sp.eye(N), B0) + sp.kron(S, B1)).tocsc()
            rhs = np.tile(np.concatenate([dt * b, -m.d]), N)
            rhs[: m.ny] += first
            fullSolution = spsolve(fullA, rhs).reshape((m.ny + m.np, N), order="F")
            recovery = tornado_error(m, recovered, fullSolution[: m.ny, -1])
            residual = np.linalg.norm(Ared @ solved - rr) / np.linalg.norm(rr)
            assert max(recovery, residual) < 1e-10
            power = np.linalg.norm(np.linalg.matrix_power(K, 5), 2)
            transformed = ((np.sqrt(power**2 + 4) + power) / 2) ** 2
            for key, val in zip(
                cols,
                [
                    name,
                    dt,
                    N,
                    solveKappa,
                    _condest(fullA),
                    np.linalg.cond(Ared.toarray(), 2),
                    transformed,
                    np.linalg.norm(K, 2),
                    power,
                    recovery,
                    residual,
                    naive,
                ],
            ):
                rows[key].append(val)
            print(
                f"Small-grid {name} dt={dt:g}: reduced kappa2 {rows['ReducedKappa2'][-1]:.6g}, "
                f"transformed {transformed:.6g}.",
                flush=True,
            )
    study.grid = [11, 8]
    study.stateTime = 200
    study.fullOrder = N * (m.ny + m.np)
    study.reducedOrder = N * n
    study.summary = rows
    write_table(os.path.join(outDir, "small_grid_conditioning.csv"), rows)
    savemat_struct(os.path.join(outDir, "small_grid_conditioning.mat"), study=study)
    return study


def _uniform_circulation(result):
    """Inner streamfunction minimum (r <= 1 m, z <= 3 m) on a uniform-mesh result."""
    c = result.config
    dz = c.H / c.Nz
    dr = c.R / c.Nr
    rf = np.arange(c.Nr + 1) * dr
    zf = np.arange(c.Nz + 1) * dz
    wrapped = SimpleNamespace(
        config=SimpleNamespace(**{k: v for k, v in vars(c).items() if k != "zFaces"}), reference=result.reference
    )
    history, psi, _, _ = tornado_circulation_history(wrapped, 1.0)
    return history, psi, rf, zf


def compare_tornado_marching_grids(coarseFile, fineFile, outputDir):
    """Matched-physics reference fields and inner circulation on two uniform grids."""
    from .compare_grids import compare_tornado_grids
    from .figures import plot_inner_circulation

    coarse = load_results(coarseFile)
    fine = load_results(fineFile)
    for cfg in (coarse.config, fine.config):
        assert tornado_axial_grid(cfg)[3], "Use compare_tornado_ground_mesh for nonuniform axial grids."
    for name in (
        "H",
        "R",
        "h",
        "r0",
        "nu",
        "rho",
        "dt",
        "T",
        "groundBC",
        "inletProfile",
        "udfLengthScale",
        "udfVelocityScale",
        "udfReferenceHeight",
        "uzIn",
    ):
        assert getattr(coarse.config, name) == getattr(fine.config, name), f"Comparison requires matching {name}."
    assert coarse.reference.N == 1 and fine.reference.N == 1
    os.makedirs(outputDir, exist_ok=True)
    comparison = compare_tornado_grids(
        os.path.join(os.path.dirname(coarseFile), "reference_final_fields.csv"),
        os.path.join(os.path.dirname(fineFile), "reference_final_fields.csv"),
        outputDir,
    )
    hc, pc, rc, zc = _uniform_circulation(coarse)
    hf, pf, rf, zf = _uniform_circulation(fine)
    common = np.intersect1d(hc["Time_s"], hf["Time_s"])
    assert common.size
    pick = lambda h: {k: np.asarray(v)[np.isin(h["Time_s"], common)] for k, v in h.items()}
    hc = pick(hc)
    hf = pick(hf)
    comparison.circulationHistory = {
        "Time_s": common,
        "CoarseInnerMinimumPsi": hc["InnerMinimumPsi"],
        "FineInnerMinimumPsi": hf["InnerMinimumPsi"],
        "CoarseMinimumRadius_m": hc["InnerMinimumRadius_m"],
        "FineMinimumRadius_m": hf["InnerMinimumRadius_m"],
        "CoarseMinimumHeight_m": hc["InnerMinimumHeight_m"],
        "FineMinimumHeight_m": hf["InnerMinimumHeight_m"],
    }
    comparison.coarseInletFlow = getattr(coarse, "inletFlow", np.nan)
    comparison.fineInletFlow = getattr(fine, "inletFlow", np.nan)
    comparison.coarseInnerPsiFinal = hc["InnerMinimumPsi"][-1]
    comparison.fineInnerPsiFinal = hf["InnerMinimumPsi"][-1]
    write_table(os.path.join(outputDir, "inner_circulation_history.csv"), comparison.circulationHistory)
    plot_inner_circulation(
        [
            (pc, rc, zc, f"{coarse.config.Nz} x {coarse.config.Nr}, t={coarse.config.T:g} s"),
            (pf, rf, zf, f"{fine.config.Nz} x {fine.config.Nr}, t={fine.config.T:g} s"),
        ],
        common,
        [hc["InnerMinimumPsi"], hf["InnerMinimumPsi"]],
        ["Coarse grid", "Fine grid"],
        [comparison.coarseInnerPsiFinal, comparison.fineInnerPsiFinal],
        outputDir,
    )
    savemat_struct(os.path.join(outputDir, "marching_comparison.mat"), comparison=comparison)
    print(
        f"Inner psi at final time: coarse {comparison.coarseInnerPsiFinal:.8g}, fine {comparison.fineInnerPsiFinal:.8g}"
    )
    return comparison


def compare_tornado_ground_mesh(uniformFile, gradedFile, outputDir):
    """Conservative axial remap of a ground-refined result onto a uniform one, plus circulation."""
    from .figures import plot_inner_circulation, plot_lower_region_profiles

    u = load_results(uniformFile)
    g = load_results(gradedFile)
    for name in (
        "H",
        "R",
        "h",
        "r0",
        "Nr",
        "nu",
        "rho",
        "dt",
        "T",
        "groundBC",
        "inletProfile",
        "udfLengthScale",
        "udfVelocityScale",
        "udfReferenceHeight",
    ):
        assert getattr(u.config, name) == getattr(g.config, name), f"Different {name}."
    assert u.reference.N == 1 and g.reference.N == 1
    os.makedirs(outputDir, exist_ok=True)
    zu, zcu, du, _ = tornado_axial_grid(u.config)
    zg, zcg, dg, _ = tornado_axial_grid(g.config)
    dr = u.config.R / u.config.Nr
    r = (np.arange(1, u.config.Nr + 1) - 0.5) * dr
    # Piecewise-constant FV remap: overlap lengths, normalized by target width.
    overlap = np.maximum(0, np.minimum(zu[1:, None], zg[None, 1:]) - np.maximum(zu[:-1, None], zg[None, :-1]))
    W = overlap / du[:, None]
    assert np.max(np.abs(W.sum(axis=1) - 1)) < 1e-10 and np.max(np.abs(du @ W - dg)) < 1e-10
    fields = ["uzCell", "urCell", "utheta", "pressure"]
    weights = np.outer(du, r) * dr
    U = []
    G = []
    A = []
    metrics = {
        k: [] for k in ("Field", "RelativeWeightedL2Difference", "WeightedRMSDifference", "MaximumAbsoluteDifference")
    }
    for k, name in enumerate(fields):
        if k < 3:
            U.append(np.asarray(getattr(u.reference.finalFields, name)))
            G.append(np.asarray(getattr(g.reference.finalFields, name)))
        else:
            U.append(np.reshape(u.reference.pressure, (u.config.Nz, u.config.Nr), order="F"))
            G.append(np.reshape(g.reference.pressure, (g.config.Nz, g.config.Nr), order="F"))
        A.append(W @ G[k])
        e = U[k] - A[k]
        for key, val in zip(
            metrics,
            [
                name,
                np.sqrt(np.sum(weights * e**2) / np.sum(weights * A[k] ** 2)),
                np.sqrt(np.sum(weights * e**2) / np.sum(weights)),
                np.max(np.abs(e)),
            ],
        ):
            metrics[key].append(val)
    e2 = sum((U[k] - A[k]) ** 2 for k in range(3))
    ref2 = sum(A[k] ** 2 for k in range(3))
    comparison = SimpleNamespace(
        uniformFile=uniformFile,
        gradedFile=gradedFile,
        fieldMetrics=metrics,
        combinedVelocityDifference=np.sqrt(np.sum(weights * e2) / np.sum(weights * ref2)),
    )
    write_table(os.path.join(outputDir, "field_differences.csv"), metrics)
    comparison.uniformMaximumSwirl = u.reference.maxSwirl[-1]
    comparison.gradedMaximumSwirl = g.reference.maxSwirl[-1]
    comparison.uniformMaxRateDt = u.reference.maxCFL.max()
    comparison.gradedMaxRateDt = g.reference.maxCFL.max()
    hu, pu, rf, zfu = tornado_circulation_history(u)
    hg, pg, _, zfg = tornado_circulation_history(g)
    assert np.array_equal(hu["Time_s"], hg["Time_s"])
    comparison.history = {
        "Time_s": hu["Time_s"],
        "UniformMinimumPsi": hu["InnerMinimumPsi"],
        "GradedMinimumPsi": hg["InnerMinimumPsi"],
        "UniformMinRadius_m": hu["InnerMinimumRadius_m"],
        "GradedMinRadius_m": hg["InnerMinimumRadius_m"],
        "UniformMinHeight_m": hu["InnerMinimumHeight_m"],
        "GradedMinHeight_m": hg["InnerMinimumHeight_m"],
    }
    write_table(os.path.join(outputDir, "inner_circulation_history.csv"), comparison.history)
    plot_inner_circulation(
        [(pu, rf, zfu, "Uniform axial mesh"), (pg, rf, zfg, "Ground-refined axial mesh")],
        hu["Time_s"],
        [hu["InnerMinimumPsi"], hg["InnerMinimumPsi"]],
        ["Uniform axial mesh", "Ground-refined axial mesh"],
        [hu["InnerMinimumPsi"][-1], hg["InnerMinimumPsi"][-1]],
        outputDir,
    )
    profiles = plot_lower_region_profiles(r, zcu, zcg, U, G, fields, outputDir)
    write_table(os.path.join(outputDir, "lower_region_profiles.csv"), profiles)
    savemat_struct(os.path.join(outputDir, "ground_mesh_comparison.mat"), comparison=comparison)
    print(f"Combined final velocity difference {100 * comparison.combinedVelocityDifference:.4f}%")
    print(
        f"Final max swirl: uniform {comparison.uniformMaximumSwirl:.8g}, graded {comparison.gradedMaximumSwirl:.8g} m/s"
    )
    return comparison


def inspect_tornado_circulation(inputFile, outputDir=None):
    """Discrete meridional streamfunction of a saved run, its contours and closed recirculation cells."""
    import contourpy

    from .figures import plot_meridional_streamfunction

    outputDir = outputDir or os.path.dirname(inputFile)
    result = load_results(inputFile)
    m = tornado_build(result.config)
    f = result.reference.finalFields
    psi = np.hstack([np.zeros((m.c.Nz + 1, 1)), np.cumsum(f.uz * m.r * m.dr, axis=1)])
    recovered = -np.diff(psi, axis=0)[:, 1:] / np.outer(m.dzCell, m.rf[1:])
    report = SimpleNamespace(
        minimum=psi.min(),
        maximum=psi.max(),
        topRange=[psi[-1, :].min(), psi[-1, :].max()],
        outletBackflowFraction=result.reference.backflowFraction[-1],
        negativeAxialCells=int(np.count_nonzero(f.uzCell < 0)),
        radialReconstructionError=np.max(np.abs(recovered - f.ur[:, 1:])),
    )
    levels = np.unique(np.concatenate([np.linspace(report.minimum, report.maximum, 31), [0]]))
    if report.minimum < 0:
        levels = np.unique(np.concatenate([levels, np.linspace(report.minimum, 0, 7)]))
    gen = contourpy.contour_generator(m.rf, m.zf, psi)
    closed = []
    for value in levels:
        for pts in gen.lines(value):
            if len(pts) > 3 and np.linalg.norm(pts[0] - pts[-1]) < 1e-8:
                closed.append([value, pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()])
    report.closedContours = np.array(closed) if closed else np.zeros((0, 5))
    plot_meridional_streamfunction(m, f, psi, levels, outputDir)
    savemat_struct(os.path.join(outputDir, "circulation_check.mat"), report=report, psi=psi)
    for k, v in vars(report).items():
        if k != "closedContours":
            print(f"  {k}: {v}")
    print(f"  closed contours: {len(closed)}")
    return report
