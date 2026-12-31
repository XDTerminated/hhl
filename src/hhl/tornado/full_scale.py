"""Full-scale case with half of the original UDF velocities (176 x 128 ground-refined grid).

Ports of START_FULL_SCALE_HALF_UDF.m, START_FULL_SCALE_CARLEMAN.m and
analyze_tornado_full_scale.m. Runs write into c.outputDir; the analysis reads
them back and writes the CSV tables and figures of docs/full-scale-results.md.
"""

import os
from types import SimpleNamespace

import numpy as np

from .build import tornado_build, tornado_inlet_profile
from .carleman import (
    run_tornado_carleman_continuation,
    tornado_carleman_physical_action,
    tornado_carleman_physical_context,
)
from .config import tornado_full_scale_config
from .core import tornado_error, tornado_project, weighted_velocity
from .io import loadmat_struct, savemat_struct, write_table
from .marching import run_tornado_continuation, tornado_increment_sampling
from .perturbation import (
    load_run,
    tornado_circulation_history,
    tornado_compare_response,
    tornado_localized_perturbation,
)


def full_scale_metadata(m):
    c = m.c
    ur, ut, _ = tornado_inlet_profile(c, m.z[m.inlet])
    meanUr = -np.sum(ur * m.dzCell[m.inlet]) / c.h
    meta = SimpleNamespace(
        meanRadialInlet=meanUr,
        ReRadius=meanUr * c.R / c.nu,
        ReInletHeight=meanUr * c.h / c.nu,
        minimumDz=m.dzCell.min(),
        maximumDz=m.dzCell.max(),
        dr=m.dr,
        geometryFactor=100,
        velocityFactorVsSimulator=50,
        timeFactor=2,
        ReFactorVsSimulator=5000,
        originalUDFVelocityFraction=0.5,
    )
    return meta, ur, ut


def run_full_scale_half_udf(outputDir=None, c=None):
    """Reference spin-up 0 -> 400 s, then reference, frozen and paired disturbance runs 400 -> 600 s.

    c overrides the case (default tornado_full_scale_config); smaller grids exercise the same pipeline.
    """
    from .checks import check_tornado_full_scale

    c = c or tornado_full_scale_config()
    outDir = outputDir or c.outputDir
    c.outputDir = outDir
    os.makedirs(outDir, exist_ok=True)
    report = check_tornado_full_scale()
    savemat_struct(os.path.join(outDir, "scale_checks.mat"), report=report)
    savemat_struct(os.path.join(outDir, "case_config.mat"), c=c)
    m = tornado_build(c)
    metadata, ur, ut = full_scale_metadata(m)
    write_table(
        os.path.join(outDir, "inlet_profile.csv"),
        {"Height_m": m.z[m.inlet], "RadialVelocity_mps": ur, "TangentialVelocity_mps": ut},
    )
    savemat_struct(os.path.join(outDir, "case_metadata.mat"), metadata=metadata)
    print(f"Full-scale half-UDF: Re_R={metadata.ReRadius:.9g}, mean inward inlet={metadata.meanRadialInlet:.9g} m/s.")
    y0, _ = tornado_project(m, np.zeros(m.ny))
    options = SimpleNamespace(
        snapshotSeconds=2.0, progressSeconds=40.0, outputFile=os.path.join(outDir, "reference_N1_0to400.mat")
    )
    spinup = run_tornado_continuation(m, y0, 0, 400, 1, options)
    y0 = spinup.final
    del spinup
    delta, seed = tornado_localized_perturbation(m, y0, 1e-6, c.R / 8)
    study = SimpleNamespace(
        config=c,
        startTime=400,
        endTime=600,
        snapshotSeconds=2,
        initialVelocity=y0,
        initialPerturbation=delta,
        seed=seed,
        metadata=metadata,
        referenceSource="reference_N1_0to400.mat",
    )
    savemat_struct(os.path.join(outDir, "experiment_setup.mat"), study=study)
    options.outputFile = os.path.join(outDir, "reference_N1_400to600.mat")
    reference = run_tornado_continuation(m, y0, 400, 600, 1, options)
    for N in (5, 10):
        options.outputFile = os.path.join(outDir, f"unperturbed_N{N}_400to600.mat")
        run_tornado_continuation(m, y0, 400, 600, N, options, reference)
    for N in (1, 5, 10):
        options.outputFile = os.path.join(outDir, f"perturbed_N{N}_eps1e6_400to600.mat")
        run_tornado_continuation(m, y0 + delta, 400, 600, N, options)
    options.outputFile = os.path.join(outDir, "perturbed_N1_eps1e4_400to600.mat")
    run_tornado_continuation(m, y0 + 100 * delta, 400, 600, 1, options)
    print("Full-scale marching and paired disturbance tests completed.")


def run_full_scale_carleman(outputDir=None, setupFile=None, c=None):
    """Paired own-state degree-2 Carleman runs, 0.10 s windows, 400 -> 600 s.

    setupFile defaults to outputDir/experiment_setup.mat (written by run_full_scale_half_udf);
    the bundled MATLAB experiment_setup.mat can be used directly.
    """
    c = c or tornado_full_scale_config()
    outDir = outputDir or c.outputDir
    os.makedirs(outDir, exist_ok=True)
    m = tornado_build(c)
    m.incrementSamples = tornado_increment_sampling(m)
    study = loadmat_struct(setupFile or os.path.join(outDir, "experiment_setup.mat"), "study")
    y0 = np.asarray(study.initialVelocity, float)
    delta = np.asarray(study.initialPerturbation, float)
    ctx = tornado_carleman_physical_context(m, y0)
    old = SimpleNamespace(**vars(ctx))
    old.m = SimpleNamespace(**vars(m))
    old.m.incrementSamples = None
    rng = np.random.default_rng(103)
    X = 0.001 * rng.standard_normal((m.ny, 3))
    errors = []
    for mode in ("linear", "quadratic"):
        a = tornado_carleman_physical_action(ctx, X, mode)
        b = tornado_carleman_physical_action(old, X, mode)
        errors.append(np.linalg.norm(a - b) / np.linalg.norm(b))
    assert max(errors) < 1e-11
    savemat_struct(
        os.path.join(outDir, "carleman_block_checks.mat"),
        report=SimpleNamespace(fullBlockActionErrors=np.array(errors)),
    )
    for perturbed in (False, True):
        options = SimpleNamespace(
            snapshotSeconds=2.0,
            progressSeconds=20.0,
            outputFile=os.path.join(outDir, f"carleman_window100ms_perturbed{int(perturbed)}_400to600.mat"),
        )
        run_tornado_carleman_continuation(m, y0 + perturbed * delta, 400, 600, 0.1, perturbed, options, None)
    print("Full-scale paired Carleman tests completed.")


def _complete(outDir, name):
    run = load_run(outDir, name)
    assert str(run.status) == "complete", f"{name} is not complete."
    return run


def analyze_tornado_full_scale(m, outDir):
    """Full-scale dynamics and matched-reference errors (tables, then figures)."""
    from .figures import plot_full_scale_fields, plot_full_scale_tables

    vel = lambda y: weighted_velocity(m, y)
    study = loadmat_struct(os.path.join(outDir, "experiment_setup.mat"), "study")
    reference = _complete(outDir, "reference_N1_400to600.mat")
    refPert = _complete(outDir, "perturbed_N1_eps1e6_400to600.mat")
    schemes = ["N1", "N5", "N10", "Carleman100ms"]
    cols = [
        "Scheme",
        "MaximumVelocityError",
        "FinalVelocityError",
        "VelocityTimeRMS",
        "MaximumPressureError",
        "MaximumResponseErrorCurrent",
        "FinalResponseErrorCurrent",
        "MaximumResponseErrorInitial",
        "FinalResponseErrorInitial",
        "PeakEnergyGain",
        "FinalEnergyGain",
    ]
    rows = {k: [] for k in cols}
    checkpoints = None
    for k, scheme in enumerate(schemes):
        if k == 0:
            base, pert = reference, refPert
        elif k < 3:
            N = (1, 5, 10)[k]
            base = _complete(outDir, f"unperturbed_N{N}_400to600.mat")
            pert = _complete(outDir, f"perturbed_N{N}_eps1e6_400to600.mat")
        else:
            base = _complete(outDir, "carleman_window100ms_perturbed0_400to600.mat")
            pert = _complete(outDir, "carleman_window100ms_perturbed1_400to600.mat")
        h = tornado_compare_response(m, base, pert, reference, refPert)
        write_table(os.path.join(outDir, f"{scheme}_error_history.csv"), h)
        for key, val in zip(
            cols,
            [
                scheme,
                h["BaseVelocityError"].max(),
                h["BaseVelocityError"][-1],
                h["VelocityTimeRMS"][-1],
                np.nanmax(h["BasePressureError"]) if np.any(np.isfinite(h["BasePressureError"])) else np.nan,
                h["ResponseErrorCurrent"].max(),
                h["ResponseErrorCurrent"][-1],
                h["ResponseErrorInitial"].max(),
                h["ResponseErrorInitial"][-1],
                h["EnergyGain"].max(),
                h["EnergyGain"][-1],
            ],
        ):
            rows[key].append(val)
        chosen = np.isin(h["Time_s"], [400, 420, 450, 500, 550, 600])
        cp = {key: np.asarray(v)[chosen] for key, v in h.items()}
        cp["Scheme"] = np.array([scheme] * chosen.sum())
        checkpoints = cp if checkpoints is None else {key: np.concatenate([checkpoints[key], cp[key]]) for key in cp}
    write_table(os.path.join(outDir, "error_summary.csv"), rows)
    write_table(os.path.join(outDir, "error_checkpoints.csv"), checkpoints)
    summary = SimpleNamespace(errors=rows)
    large = _complete(outDir, "perturbed_N1_eps1e4_400to600.mat")
    n = reference.t.size
    current = np.zeros(n)
    initial = np.zeros(n)
    D0 = np.linalg.norm(vel(refPert.snapshots[:, 0]) - vel(reference.snapshots[:, 0]))
    for k in range(n):
        v = vel(reference.snapshots[:, k])
        d = vel(refPert.snapshots[:, k]) - v
        big = vel(large.snapshots[:, k]) - v
        error = np.linalg.norm(big / 100 - d)
        current[k] = error / max(np.linalg.norm(d), np.finfo(float).tiny)
        initial[k] = error / D0
    write_table(
        os.path.join(outDir, "amplitude_check.csv"),
        {"Time_s": reference.t, "ScaledResponseErrorCurrent": current, "ScaledResponseErrorInitial": initial},
    )
    summary.maximumAmplitudeDifference = current.max()
    summary.finalAmplitudeDifference = current[-1]
    spinup = _complete(outDir, "reference_N1_0to400.mat")
    full = SimpleNamespace(
        snapshots=np.hstack([spinup.snapshots, reference.snapshots[:, 1:]]),
        t=np.concatenate([spinup.t, reference.t[1:]]),
    )
    full.snapshotSteps = np.round(full.t / m.c.dt).astype(int)
    for name in (
        "kineticEnergy",
        "maxSwirl",
        "pressureMin",
        "pressureMax",
        "divergenceInf",
        "fluxRelativeError",
        "backflowFraction",
    ):
        setattr(full, name, np.concatenate([getattr(spinup, name), getattr(reference, name)[1:]]))
    circulation, _, _, _ = tornado_circulation_history(SimpleNamespace(config=m.c, reference=full), m.c.R / 8)
    lag = 10
    change = np.full(full.t.size, np.nan)
    for k in range(lag, full.t.size):
        change[k] = tornado_error(m, full.snapshots[:, k], full.snapshots[:, k - lag])
    history = {
        "Time_s": full.t,
        "KineticEnergy_J": full.kineticEnergy,
        "MaximumSwirl_mps": full.maxSwirl,
        "MinimumPressure_Pa": full.pressureMin,
        "MaximumPressure_Pa": full.pressureMax,
        "DivergenceInfinity": full.divergenceInf,
        "RelativeFluxError": full.fluxRelativeError,
        "InnerMinimumPsi": circulation["InnerMinimumPsi"],
        "VelocityChange20s": change,
    }
    write_table(os.path.join(outDir, "reference_history.csv"), history)
    summary.metadata = study.metadata
    summary.config = m.c
    summary.seed = study.seed
    summary.finalSwirl = full.maxSwirl[-1]
    summary.maximumSwirl = full.maxSwirl.max()
    summary.maximumDivergence = full.divergenceInf.max()
    summary.maximumFluxError = full.fluxRelativeError.max()
    summary.maximumRateDt = max(spinup.maximumRateDt, reference.maximumRateDt)
    summary.finalVelocityChange20s = change[-1]
    summary.velocityChange400to600 = tornado_error(m, reference.final, np.asarray(study.initialVelocity, float))
    md = study.metadata
    write_table(
        os.path.join(outDir, "case_metrics.csv"),
        {
            "MeanRadialInlet_mps": [md.meanRadialInlet],
            "ReRadius": [md.ReRadius],
            "ReInletHeight": [md.ReInletHeight],
            "MaximumSwirl_mps": [summary.maximumSwirl],
            "FinalSwirl_mps": [summary.finalSwirl],
            "MaximumDivergence": [summary.maximumDivergence],
            "MaximumRelativeFluxError": [summary.maximumFluxError],
            "MaximumRateDt": [summary.maximumRateDt],
            "FinalVelocityChange20s": [summary.finalVelocityChange20s],
            "VelocityChange400to600": [summary.velocityChange400to600],
            "MaximumAmplitudeDifference": [summary.maximumAmplitudeDifference],
            "FinalAmplitudeDifference": [summary.finalAmplitudeDifference],
        },
    )
    # Parameter-change comparison, kept separate from numerical scheme errors.
    oldDir = os.path.join(os.path.dirname(outDir), "long_time_perturbation_test")
    if os.path.isfile(os.path.join(oldDir, "experiment_setup.mat")):
        old = loadmat_struct(os.path.join(oldDir, "experiment_setup.mat"), "study")
        row1 = tornado_error(m, spinup.final, 50 * np.asarray(old.initialVelocity, float))
        oldRun = load_run(oldDir, "reference_N1_200to600.mat")
        idx = int(np.argmin(np.abs(oldRun.t - 300)))
        row2 = tornado_error(m, reference.final, 50 * oldRun.snapshots[:, idx])
        summary.changedReComparison = {
            "FullScaleTime_s": [400, 600],
            "SimulatorTime_s": [200, 300],
            "DimensionlessVelocityDifference": [row1, row2],
        }
        write_table(os.path.join(outDir, "changed_Re_comparison.csv"), summary.changedReComparison)
    savemat_struct(os.path.join(outDir, "analysis_summary.mat"), summary=summary)
    plot_full_scale_tables(outDir)
    plot_full_scale_fields(m, reference.final, reference.pressure, study, outDir)
    for k, scheme in enumerate(rows["Scheme"]):
        print(
            f"  {scheme:<14} max velocity error {100 * rows['MaximumVelocityError'][k]:.6f}%  "
            f"final {100 * rows['FinalVelocityError'][k]:.6f}%"
        )
    print(
        f"Full-scale Re_R {md.ReRadius:.9g}; maximum swirl {summary.maximumSwirl:.8g}; final {summary.finalSwirl:.8g}."
    )
    return summary
