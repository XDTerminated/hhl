"""Compare this port against the MATLAB reference results in data/.

Nothing here reruns long simulations: each check steps a short interval from a
saved MATLAB state, or rebuilds a saved matrix, and reports relative differences.
"""

import os
import time
from types import SimpleNamespace

import numpy as np

from .build import tornado_build, tornado_inlet_profile
from .config import DATA_DIR, OUTPUT_DIR
from .core import tornado_operator, tornado_project
from .io import load_results, loadmat_struct

rel = lambda a, b: float(np.linalg.norm(np.ravel(a - b)) / np.linalg.norm(np.ravel(b)))


def _row(name, value, tol):
    status = "ok" if value <= tol else "FAIL"
    print(f"  [{status:>4}] {name:<62} {value:.3e}  (tol {tol:.0e})", flush=True)
    return value <= tol


def validate_88x64_package():
    """88x64 and 11x8 cases: snapshot stepping and the HHL exports."""
    from .export import export_tornado_exact_coarse_hhl, export_tornado_hhl

    P = DATA_DIR
    ok = True
    print("Simulator scale: N=1 stepping between saved MATLAB snapshots")
    for name, path in (
        ("coarse 11x8 (all 40,000 steps)", os.path.join(P, "hhl_exact_coarse_source", "tornado_results.mat")),
        ("88x64 (last 1,000 steps)", os.path.join(P, "results_noslip_88x64_200s_dt005", "tornado_results.mat")),
    ):
        res = load_results(path)
        m = tornado_build(res.config)
        ref = res.reference
        y0, _ = tornado_project(m, np.zeros(m.ny))
        ok &= _row(f"{name}: initial projected state", rel(y0, ref.snapshots[:, 0]), 1e-12)
        start = 0 if "coarse" in name else ref.snapshots.shape[1] - 2
        y = ref.snapshots[:, start].copy()
        for _ in range(int(ref.snapshotSteps[-1] - ref.snapshotSteps[start])):
            H, b, _ = tornado_operator(m, y)
            y, pi = tornado_project(m, y + m.c.dt * (H @ y + b))
        ok &= _row(f"{name}: final state", rel(y, ref.snapshots[:, -1]), 1e-12)
        ok &= _row(f"{name}: final pressure", rel(m.c.rho * pi / m.c.dt, ref.pressure), 1e-11)
    print("Simulator scale: HHL exports")
    out = os.path.join(OUTPUT_DIR, "validation")
    _, full, tiny = export_tornado_hhl(
        os.path.join(P, "results_noslip_88x64_200s_dt005", "tornado_results.mat"),
        SimpleNamespace(stateTime=200, N=10, smallN=4, outputDir=os.path.join(out, "hhl_handoff")),
        verbose=False,
    )
    M = loadmat_struct(
        os.path.join(P, "results_noslip_88x64_200s_dt005", "hhl_handoff", "full_frozen_system.mat"), "fullSystem"
    )
    ok &= _row("full frozen system A (224,000 x 224,000)", abs(full.A - M.A).max() / abs(M.A).max(), 1e-14)
    ok &= _row("full frozen system reference solution", rel(full.reference, M.reference), 1e-13)
    T = loadmat_struct(
        os.path.join(P, "results_noslip_88x64_200s_dt005", "hhl_handoff", "tiny_hhl_systems.mat"), "tiny"
    )
    ok &= _row(
        "two-mode Ared / Atrans",
        max(rel(tiny.Ared.toarray(), T.Ared.toarray()), rel(tiny.Atrans.toarray(), T.Atrans.toarray())),
        1e-13,
    )
    _, ex = export_tornado_exact_coarse_hhl(
        os.path.join(P, "hhl_exact_coarse_source", "tornado_results.mat"),
        os.path.join(out, "exact_coarse"),
        verbose=False,
    )
    E = loadmat_struct(os.path.join(P, "hhl_exact_coarse_source", "handoff", "exact_coarse_hhl.mat"), "exact")
    ok &= _row(
        "exact coarse kappa2(Ared), kappa2(Atrans)",
        max(abs(ex.kappa2Red / E.kappa2Red - 1), abs(ex.kappa2Trans / E.kappa2Trans - 1)),
        1e-12,
    )
    recon = lambda X, a: X.lift[:, None] + X.Uref * (X.Z @ a.reshape(int(X.N), int(X.n)).T) / X.sy[:, None]
    ok &= _row(
        "exact coarse reconstructed physical states",
        rel(recon(ex, ex.referenceTrans), recon(E, E.referenceTrans)),
        1e-13,
    )
    return ok


def validate_full_scale(seconds=2.0):
    """Full-scale half-UDF case: step 400 s -> 400+seconds with each scheme.

    Compares against the bundled 2-second histories (reference_history.csv and
    the per-scheme *_error_history.csv files).
    """
    from .carleman import run_tornado_carleman_continuation
    from .config import tornado_full_scale_config
    from .io import read_table
    from .marching import run_tornado_continuation
    from .perturbation import tornado_compare_response

    D = os.path.join(DATA_DIR, "full_scale_half_udf")
    ok = True
    print(f"Full-scale half-UDF case: 400 -> {400 + seconds:g} s from the bundled 400 s state")
    saved = loadmat_struct(os.path.join(D, "case_config.mat"), "c")
    c = tornado_full_scale_config()
    ok &= _row("configuration zFaces vs MATLAB case_config.mat", rel(c.zFaces, saved.zFaces), 1e-15)
    setup = loadmat_struct(os.path.join(D, "experiment_setup.mat"), "study")
    clock = time.perf_counter()
    m = tornado_build(c)
    print(f"  built {c.Nz} x {c.Nr} model ({m.ny:,} velocity DOFs) in {time.perf_counter() - clock:.1f} s")
    meta = loadmat_struct(os.path.join(D, "case_metadata.mat"), "metadata")
    ur, _, _ = tornado_inlet_profile(c, m.z[m.inlet])
    meanUr = -np.sum(ur * m.dzCell[m.inlet]) / c.h
    ok &= _row("mean inward inlet speed vs case_metadata.mat", abs(meanUr / meta.meanRadialInlet - 1), 1e-14)
    inlet = read_table(os.path.join(D, "inlet_profile.csv"))
    ok &= _row("inlet profile vs inlet_profile.csv", rel(ur, inlet["RadialVelocity_mps"]), 1e-14)
    y0 = setup.initialVelocity
    delta = setup.initialPerturbation
    opts = SimpleNamespace(snapshotSeconds=seconds, progressSeconds=1e9, outputFile="")
    runs = {}
    for key, N, y in (
        ("N1", 1, y0),
        ("N1p", 1, y0 + delta),
        ("N5", 5, y0),
        ("N5p", 5, y0 + delta),
        ("N10", 10, y0),
        ("N10p", 10, y0 + delta),
    ):
        clock = time.perf_counter()
        runs[key] = run_tornado_continuation(m, y, 400, 400 + seconds, N, opts, quiet=True)
        print(f"  ran {key:<4} ({time.perf_counter() - clock:.1f} s)", flush=True)
    from .marching import tornado_increment_sampling

    m.incrementSamples = tornado_increment_sampling(m)
    for key, y, perturbed in (("C", y0, False), ("Cp", y0 + delta, True)):
        clock = time.perf_counter()
        runs[key] = run_tornado_carleman_continuation(
            m,
            y,
            400,
            400 + seconds,
            0.1,
            perturbed,
            SimpleNamespace(snapshotSeconds=seconds, outputFile=""),
            None,
            quiet=True,
        )
        print(f"  ran Carleman {key:<2} ({time.perf_counter() - clock:.1f} s)", flush=True)
    hist = read_table(os.path.join(D, "reference_history.csv"))
    k = int(np.argmin(np.abs(hist["Time_s"] - (400 + seconds))))
    ref = runs["N1"]
    ok &= _row(
        "N=1 kinetic energy vs reference_history.csv",
        abs(ref.kineticEnergy[-1] / hist["KineticEnergy_J"][k] - 1),
        1e-11,
    )
    ok &= _row(
        "N=1 maximum swirl vs reference_history.csv", abs(ref.maxSwirl[-1] / hist["MaximumSwirl_mps"][k] - 1), 1e-11
    )
    ok &= _row(
        "N=1 minimum pressure vs reference_history.csv",
        abs(ref.pressureMin[-1] / hist["MinimumPressure_Pa"][k] - 1),
        1e-9,
    )
    ok &= _row(
        "N=1 maximum pressure vs reference_history.csv",
        abs(ref.pressureMax[-1] / hist["MaximumPressure_Pa"][k] - 1),
        1e-10,
    )
    for scheme, b, p in (
        ("N1", "N1", "N1p"),
        ("N5", "N5", "N5p"),
        ("N10", "N10", "N10p"),
        ("Carleman100ms", "C", "Cp"),
    ):
        h = tornado_compare_response(m, runs[b], runs[p], runs["N1"], runs["N1p"])
        mat = read_table(os.path.join(D, f"{scheme}_error_history.csv"))
        j = int(np.argmin(np.abs(mat["Time_s"] - (400 + seconds))))
        for col, tol in (("BaseVelocityError", 1e-6), ("ResponseErrorCurrent", 1e-6), ("EnergyGain", 1e-7)):
            mine, theirs = h[col][-1], mat[col][j]
            diff = abs(mine - theirs) / max(abs(theirs), 1e-30) if theirs != 0 else abs(mine)
            ok &= _row(f"{scheme:<13} {col} at {400 + seconds:g} s ({theirs:.6g})", diff, tol)
    return ok
