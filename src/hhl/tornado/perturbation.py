"""Localized disturbances, paired-response errors and circulation diagnostics.

Ports of tornado_localized_perturbation.m, tornado_compare_response.m,
tornado_circulation_history.m, run_tornado_long_perturbation_test.m and
analyze_tornado_long_perturbation.m.
"""

import os
from types import SimpleNamespace

import numpy as np

from .build import tornado_axial_grid, tornado_build
from .config import OUTPUT_DIR
from .core import tornado_error, tornado_fields, tornado_homogeneous_projection, weighted_velocity
from .io import load_results, loadmat_struct, savemat_struct, write_table

REALMIN = np.finfo(float).tiny
Fv = lambda a: a.ravel(order="F")


def tornado_localized_perturbation(m, y0, epsilon, lengthScale=1.0):
    """Smooth axisymmetric divergence-free seed; relative amplitude in the cylindrical-volume norm."""
    assert np.isfinite(lengthScale) and lengthScale > 0
    Z, R = np.meshgrid(m.zf, m.rf, indexing="ij")
    Z = Z / lengthScale
    R = R / lengthScale
    shape = (
        np.maximum(0, 1 - (R / 2) ** 2) ** 3
        * np.maximum(0, 1 - Z / 3) ** 3
        * np.exp(-(((R**2 - 0.75**2) / 0.6**2) ** 2) - ((Z - 1.0) / 0.8) ** 2)
    )
    psi = R**2 * Z**2 * shape
    du = np.diff(psi, axis=1) / (m.r * m.dr)[None, :]
    dv = np.zeros((m.c.Nz, m.c.Nr + 1))
    dv[:, 1:] = -np.diff(psi[:, 1:], axis=0) / np.outer(m.dzCell, m.rf[1:])
    Z, R = np.meshgrid(m.z, m.r, indexing="ij")
    Z = Z / lengthScale
    R = R / lengthScale
    dw = (
        R
        * Z**2
        * np.maximum(0, 1 - (R / 2) ** 2) ** 3
        * np.maximum(0, 1 - Z / 3) ** 3
        * np.exp(-(((R**2 - 0.75**2) / 0.6**2) ** 2) - ((Z - 1) / 0.8) ** 2)
    )
    q = np.zeros(m.nq)
    mask = m.U >= 0
    q[m.U[mask]] = du[mask]
    mask = m.V >= 0
    q[m.V[mask]] = dv[mask]
    dc = 0.5 * (du[:-1, :] + du[1:, :])
    vc = 0.5 * (dv[:, :-1] + dv[:, 1:])
    meridional = np.sum(m.vol * (Fv(dc) ** 2 + Fv(vc) ** 2))
    swirl = np.sum(m.vol * Fv(dw) ** 2)
    dw = dw * np.sqrt(meridional / swirl)
    raw = np.concatenate([q, Fv(dw)])
    homogeneous = tornado_homogeneous_projection(m, raw)
    info = SimpleNamespace()
    # Projection should change only floating-point residuals of discrete curl.
    info.projectionCorrection = np.linalg.norm(homogeneous - raw) / np.linalg.norm(raw)
    assert info.projectionCorrection < 1e-9
    zero = tornado_fields(m, np.zeros(m.ny))
    f = tornado_fields(m, homogeneous)
    base = tornado_fields(m, y0)
    normSeed = np.sqrt(
        np.sum(m.vol * (Fv(f.uzCell - zero.uzCell) ** 2 + Fv(f.urCell - zero.urCell) ** 2 + Fv(f.utheta) ** 2))
    )
    normBase = np.sqrt(np.sum(m.vol * (Fv(base.uzCell) ** 2 + Fv(base.urCell) ** 2 + Fv(base.utheta) ** 2)))
    delta = homogeneous * (epsilon * normBase / normSeed)
    info.requestedRelativeAmplitude = epsilon
    info.actualRelativeAmplitude = tornado_error(m, y0 + delta, y0)
    info.divergence = np.linalg.norm(m.Dy @ delta, np.inf)
    info.maximumStateIncrement = np.max(np.abs(delta))
    info.lengthScale = lengthScale
    info.support = (
        f"Initial discrete curl and swirl bump in r<{2 * lengthScale:g} m, z<{3 * lengthScale:g} m; "
        "no boundary forcing change."
    )
    assert abs(info.actualRelativeAmplitude / epsilon - 1) < 1e-8
    return delta, info


def _index(times, t):
    k = int(np.argmin(np.abs(np.asarray(times) - t)))
    assert abs(times[k] - t) < 1e-8
    return k


def _cumtrapz(t, y):
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum(0.5 * np.diff(t) * (y[1:] + y[:-1]))
    return out


def tornado_compare_response(m, base, pert, reference, refPert):
    """Matched-time weighted velocity errors and paired-response (disturbance) errors.

    Returns a dict of columns (the MATLAB table), one row per base snapshot.
    """
    vel = lambda y: weighted_velocity(m, y)
    t = np.asarray(base.t, dtype=float)
    n = t.size
    e = np.zeros(n)
    p = np.full(n, np.nan)
    rc = np.zeros(n)
    ri = np.zeros(n)
    rg = np.zeros(n)
    gain = np.zeros(n)
    refGain = np.zeros(n)
    refAmplitude = np.zeros(n)
    components = np.zeros((n, 3))
    D0 = np.linalg.norm(vel(refPert.snapshots[:, 0]) - vel(reference.snapshots[:, 0]))
    for k in range(n):
        idx = _index(reference.t, t[k])
        v = vel(reference.snapshots[:, idx])
        u = vel(base.snapshots[:, k])
        d = vel(pert.snapshots[:, k]) - u
        dr = vel(refPert.snapshots[:, idx]) - v
        e[k] = np.linalg.norm(u - v) / np.linalg.norm(v)
        error = np.linalg.norm(d - dr)
        rc[k] = error / max(np.linalg.norm(dr), REALMIN)
        ri[k] = error / D0
        rg[k] = error / np.linalg.norm(v)
        gain[k] = (np.linalg.norm(d) / D0) ** 2
        refGain[k] = (np.linalg.norm(dr) / D0) ** 2
        refAmplitude[k] = np.linalg.norm(dr) / np.linalg.norm(v)
        for j in range(3):
            cells = slice(j * m.np, (j + 1) * m.np)
            components[k, j] = np.linalg.norm(u[cells] - v[cells]) / max(np.linalg.norm(v[cells]), REALMIN)
        if hasattr(base, "pressureSnapshots") and hasattr(reference, "pressureSnapshots"):
            p[k] = np.linalg.norm(base.pressureSnapshots[:, k] - reference.pressureSnapshots[:, idx]) / np.linalg.norm(
                reference.pressureSnapshots[:, idx]
            )
    elapsed = t - t[0]
    rms = np.zeros(n)
    valid = elapsed > 0
    area = _cumtrapz(t, e**2)
    rms[valid] = np.sqrt(area[valid] / elapsed[valid])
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
        "EnergyGain": gain,
        "ReferenceEnergyGain": refGain,
        "ReferenceRelativeAmplitude": refAmplitude,
        "AxialVelocityError": components[:, 0],
        "RadialVelocityError": components[:, 1],
        "TangentialVelocityError": components[:, 2],
    }


def tornado_circulation_history(result, lengthScale=1.0):
    """Cylindrical flux streamfunction minimum in the inner region (r <= L, z <= 3L) over time.

    Returns (history dict, final psi, rf, zf). psi is on (axial face, radial face) corners.
    """
    c = result.config
    zf, _, _, _ = tornado_axial_grid(c)
    dr = c.R / c.Nr
    rf = np.arange(c.Nr + 1) * dr
    r = (np.arange(1, c.Nr + 1) - 0.5) * dr
    free = np.zeros((c.Nz + 1, c.Nr), bool)
    free[1 : c.Nz, :] = True
    free[c.Nz, r < c.r0] = True
    count = int(free.sum())
    times = np.asarray(result.reference.snapshotSteps) * c.dt
    snaps = np.asarray(result.reference.snapshots).reshape(-1, times.size)
    values = np.zeros(times.size)
    radii = np.zeros(times.size)
    heights = np.zeros(times.size)
    roi = (zf[:, None] <= 3 * lengthScale) & (rf[None, :] <= lengthScale)
    flat = np.flatnonzero(Fv(free))
    for j in range(times.size):
        uz = np.zeros(free.shape)
        uzF = uz.ravel(order="F")
        uzF[flat] = snaps[:count, j]
        uz = uzF.reshape(free.shape, order="F")
        psi = np.hstack([np.zeros((c.Nz + 1, 1)), np.cumsum(uz * r * dr, axis=1)])
        candidate = np.where(roi, psi, np.inf)
        index = int(np.argmin(Fv(candidate)))
        iz, ir = np.unravel_index(index, candidate.shape, order="F")
        values[j] = candidate[iz, ir]
        radii[j] = rf[ir]
        heights[j] = zf[iz]
    history = {
        "Time_s": times,
        "InnerMinimumPsi": values,
        "InnerMinimumRadius_m": radii,
        "InnerMinimumHeight_m": heights,
    }
    return history, psi, rf, zf


def run_tornado_long_perturbation_test(setupFile=None, outputDir=None):
    """Fixed inlet; paired 1e-6 disturbances on the ground-refined 176x128 UDF state from 200 s."""
    from .marching import run_tornado_continuation

    outputDir = outputDir or os.path.join(OUTPUT_DIR, "long_time_perturbation_test")
    os.makedirs(outputDir, exist_ok=True)
    sourceFile = os.path.join(OUTPUT_DIR, "results_udf_ground_refined_176x128_200s_dt005", "tornado_results.mat")
    if setupFile is not None:
        s = loadmat_struct(setupFile, "study")
        c = s.config
        y0 = np.asarray(s.initialVelocity)
        sourceFile = s.sourceFile
    elif os.path.isfile(sourceFile):
        res = load_results(sourceFile)
        c = res.config
        y0 = res.reference.final
    else:
        s = loadmat_struct(os.path.join(outputDir, "experiment_setup.mat"), "study")
        c = s.config
        y0 = np.asarray(s.initialVelocity)
        sourceFile = s.sourceFile
    m = tornado_build(c)
    study = SimpleNamespace(
        config=c,
        sourceFile=sourceFile,
        outputDir=outputDir,
        startTime=200,
        comparisonEnd=300,
        referenceEnd=600,
        perturbationAmplitude=1e-6,
        secondAmplitude=1e-4,
    )
    delta, seed = tornado_localized_perturbation(m, y0, study.perturbationAmplitude)
    study.seed = seed
    study.initialVelocity = y0
    study.initialPerturbation = delta
    savemat_struct(os.path.join(outputDir, "experiment_setup.mat"), study=study)
    opts = SimpleNamespace(
        snapshotSeconds=1.0, progressSeconds=20.0, outputFile=os.path.join(outputDir, "reference_N1_200to600.mat")
    )
    reference = run_tornado_continuation(m, y0, 200, 600, 1, opts)
    for N in (5, 10):
        opts.outputFile = os.path.join(outputDir, f"unperturbed_N{N}_200to300.mat")
        run_tornado_continuation(m, y0, 200, 300, N, opts, reference)
    for N in (1, 5, 10):
        opts.outputFile = os.path.join(outputDir, f"perturbed_N{N}_eps1e6_200to300.mat")
        run_tornado_continuation(m, y0 + delta, 200, 300, N, opts)
    opts.outputFile = os.path.join(outputDir, "perturbed_N1_eps1e4_200to300.mat")
    run_tornado_continuation(m, y0 + 100 * delta, 200, 300, 1, opts)
    print(f"Long reference and paired perturbation runs completed: {outputDir}")
    return study


def load_run(folder, name):
    run = loadmat_struct(os.path.join(folder, name), "run")
    for key in (
        "t",
        "snapshotSteps",
        "snapshotError",
        "maxSwirl",
        "kineticEnergy",
        "pressureMin",
        "pressureMax",
        "divergenceInf",
        "fluxRelativeError",
        "backflowFraction",
    ):
        if hasattr(run, key):
            setattr(run, key, np.atleast_1d(np.asarray(getattr(run, key), dtype=float)))
    for key in ("snapshots", "pressureSnapshots"):
        if hasattr(run, key):
            v = np.asarray(getattr(run, key), dtype=float)
            setattr(run, key, v.reshape(v.shape[0], -1))
    if hasattr(run, "config"):
        from .config import config_from_dict

        if not hasattr(run.config, "Nz") or isinstance(run.config, dict):
            run.config = config_from_dict(vars(run.config))
    return run


def analyze_tornado_long_perturbation(m, outputDir):
    """Paired responses and ongoing base-flow drift for the 200 -> 300 s perturbation study."""
    from .figures import plot_long_perturbation_fields, plot_perturbation_tables

    vel = lambda y: weighted_velocity(m, y)
    reference = load_run(outputDir, "reference_N1_200to600.mat")
    setup = loadmat_struct(os.path.join(outputDir, "experiment_setup.mat"), "study")
    times = np.arange(200, 301, dtype=float)
    index = np.round(times - reference.startTime).astype(int)
    ref = reference.snapshots[:, index]
    refPert = load_run(outputDir, "perturbed_N1_eps1e6_200to300.mat")
    refResponse = np.column_stack([vel(refPert.snapshots[:, j]) - vel(ref[:, j]) for j in range(times.size)])
    smallNorm = np.linalg.norm(refResponse, axis=0)
    smallEnergy = np.pi * m.c.rho * smallNorm**2
    summary = SimpleNamespace(config=m.c, seed=setup.seed, N=[1, 5, 10], paired={})
    cols = [
        "N",
        "MaximumBaseVelocityError",
        "FinalBaseVelocityError",
        "MaximumEnergyGain",
        "FinalEnergyGain",
        "MaximumResponseError",
        "FinalResponseError",
        "MaximumPressureError",
    ]
    rows = {k: [] for k in cols}
    for N in (1, 5, 10):
        if N == 1:
            baseSnapshots = ref
            pert = refPert
            base = None
        else:
            base = load_run(outputDir, f"unperturbed_N{N}_200to300.mat")
            baseSnapshots = base.snapshots
            pert = load_run(outputDir, f"perturbed_N{N}_eps1e6_200to300.mat")
        energy = np.zeros(times.size)
        relAmp = np.zeros(times.size)
        respErr = np.zeros(times.size)
        baseErr = np.zeros(times.size)
        presErr = np.zeros(times.size)
        for j in range(times.size):
            response = vel(pert.snapshots[:, j]) - vel(baseSnapshots[:, j])
            energy[j] = np.pi * m.c.rho * (response @ response)
            relAmp[j] = np.linalg.norm(response) / np.linalg.norm(vel(baseSnapshots[:, j]))
            respErr[j] = np.linalg.norm(response - refResponse[:, j]) / max(np.linalg.norm(refResponse[:, j]), REALMIN)
            baseErr[j] = tornado_error(m, baseSnapshots[:, j], ref[:, j])
            if N > 1:
                presErr[j] = np.linalg.norm(
                    base.pressureSnapshots[:, j] - reference.pressureSnapshots[:, index[j]]
                ) / np.linalg.norm(reference.pressureSnapshots[:, index[j]])
        history = {
            "Time_s": times,
            "DisturbanceEnergy_J": energy,
            "EnergyGain": energy / energy[0],
            "RelativeDisturbanceAmplitude": relAmp,
            "BaseVelocityError": baseErr,
            "DisturbanceResponseErrorNS": respErr,
            "BasePressureError": presErr,
        }
        write_table(os.path.join(outputDir, f"paired_response_N{N}.csv"), history)
        summary.paired[N] = history
        for key, val in zip(
            cols,
            [
                N,
                baseErr.max(),
                baseErr[-1],
                (energy / energy[0]).max(),
                energy[-1] / energy[0],
                respErr.max(),
                respErr[-1],
                presErr.max(),
            ],
        ):
            rows[key].append(val)
    summary.pairedSummary = rows
    write_table(os.path.join(outputDir, "paired_summary.csv"), rows)
    large = load_run(outputDir, "perturbed_N1_eps1e4_200to300.mat")
    scaledError = np.zeros(times.size)
    largeEnergy = np.zeros(times.size)
    for j in range(times.size):
        response = vel(large.snapshots[:, j]) - vel(ref[:, j])
        scaledError[j] = np.linalg.norm(response / 100 - refResponse[:, j]) / max(smallNorm[j], REALMIN)
        largeEnergy[j] = np.pi * m.c.rho * (response @ response)
    amplitude = {
        "Time_s": times,
        "EnergyGainEps1e6": smallEnergy / smallEnergy[0],
        "EnergyGainEps1e4": largeEnergy / largeEnergy[0],
        "ScaledResponseDifference": scaledError,
    }
    write_table(os.path.join(outputDir, "amplitude_check.csv"), amplitude)
    summary.amplitudeHistory = amplitude
    summary.maximumScaledResponseDifference = scaledError.max()
    wrapped = SimpleNamespace(config=m.c, reference=reference)
    circulation, _, _, _ = tornado_circulation_history(wrapped)
    lag = 10
    change = np.full(reference.t.size, np.nan)
    for j in range(lag, reference.t.size):
        change[j] = tornado_error(m, reference.snapshots[:, j], reference.snapshots[:, j - lag])
    history = {
        "Time_s": reference.t,
        "KineticEnergy_J": reference.kineticEnergy,
        "MaximumSwirl_mps": reference.maxSwirl,
        "MinimumPressure_Pa": reference.pressureMin,
        "MaximumPressure_Pa": reference.pressureMax,
        "VelocityChange10s": change,
        "InnerMinimumPsi": circulation["InnerMinimumPsi"],
        "DivergenceInfinity": reference.divergenceInf,
    }
    write_table(os.path.join(outputDir, "reference_long_history.csv"), history)
    wcols = [
        "Start_s",
        "End_s",
        "MeanEnergy_J",
        "EnergyStd_J",
        "EnergyEndToStartChange",
        "MeanMaxSwirl_mps",
        "MaxSwirlStd_mps",
        "VelocityEndToStartChange",
        "Mean10sVelocityChange",
    ]
    wrows = {k: [] for k in wcols}
    for lo, hi in ((200, 250), (250, 300), (500, 550), (550, 600)):
        chosen = (reference.t >= lo) & (reference.t <= hi)
        first = int(np.flatnonzero(chosen)[0])
        last = int(np.flatnonzero(chosen)[-1])
        E = reference.kineticEnergy[chosen]
        S = reference.maxSwirl[chosen]
        for key, val in zip(
            wcols,
            [
                lo,
                hi,
                E.mean(),
                E.std(ddof=1),
                (reference.kineticEnergy[last] - reference.kineticEnergy[first]) / reference.kineticEnergy[first],
                S.mean(),
                S.std(ddof=1),
                tornado_error(m, reference.snapshots[:, last], reference.snapshots[:, first]),
                np.nanmean(change[chosen]),
            ],
        ):
            wrows[key].append(val)
    summary.windowStatistics = wrows
    write_table(os.path.join(outputDir, "reference_window_statistics.csv"), wrows)
    summary.referenceFinalSwirl = reference.maxSwirl[-1]
    summary.referenceMaximumRateDt = reference.maximumRateDt
    summary.referenceMaximumDivergence = reference.divergenceInf.max()
    summary.referenceMaximumFluxError = reference.fluxRelativeError.max()
    plot_long_perturbation_fields(
        m, reference, setup, circulation, change, smallEnergy, largeEnergy, scaledError, times, outputDir
    )
    carleman = os.path.join(outputDir, "restarted_carleman_window050ms_perturbed1.mat")
    if os.path.isfile(carleman):
        b = load_run(outputDir, "restarted_carleman_window050ms_perturbed0.mat")
        p = load_run(outputDir, os.path.basename(carleman))
        e = np.zeros(11)
        gain = np.zeros(11)
        for j in range(11):
            response = vel(p.snapshots[:, j]) - vel(b.snapshots[:, j])
            e[j] = np.linalg.norm(response - refResponse[:, j]) / np.linalg.norm(refResponse[:, j])
            gain[j] = np.pi * m.c.rho * (response @ response) / smallEnergy[0]
        summary.carlemanResponse = {"Time_s": b.t, "ResponseErrorNS": e, "EnergyGain": gain}
        write_table(os.path.join(outputDir, "restarted_carleman_response.csv"), summary.carlemanResponse)
        b2 = load_run(outputDir, "restarted_carleman_window100ms_perturbed0.mat")
        summary.carlemanSummary = {
            "Window_s": [0.05, 0.1],
            "MaximumVelocityErrorNS": [b.snapshotError.max(), b2.snapshotError.max()],
            "FinalVelocityErrorNS": [b.snapshotError[-1], b2.snapshotError[-1]],
            "MaximumEndpointSignViolationCount": [b.maxBranchViolationCount, b2.maxBranchViolationCount],
            "MaximumEndpointViolatingSpeed_mps": [b.maxBranchViolationSpeed, b2.maxBranchViolationSpeed],
        }
        write_table(os.path.join(outputDir, "restarted_carleman_summary.csv"), summary.carlemanSummary)
    plot_perturbation_tables(outputDir)
    savemat_struct(
        os.path.join(outputDir, "analysis_summary.mat"),
        summary=SimpleNamespace(**{k: v for k, v in vars(summary).items() if k != "paired"}),
    )
    print(f"Maximum scaled-amplitude response difference: {summary.maximumScaledResponseDifference:.8g}")
    print(
        f"Maximum reference divergence: {summary.referenceMaximumDivergence:.8g}; flux error: "
        f"{summary.referenceMaximumFluxError:.8g}; rate*dt: {summary.referenceMaximumRateDt:.8g}"
    )
    return summary
