"""Time stepping, the trial driver and the all-at-once space-time check.

Ports of tornado_run.m, run_tornado_trial.m and tornado_all_at_once.m.
"""

import os
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .build import tornado_build
from .config import tornado_config
from .core import tornado_error, tornado_fields, tornado_marching_rhs, tornado_operator, tornado_project
from .io import savemat_struct, write_table

EPS = np.finfo(float).eps


class StabilityError(RuntimeError):
    pass


def tornado_run(m, N, reference=None):
    """Sequential Euler/projection steps with coefficient refresh N.

    reference is optional, for trajectory errors against the same-grid N=1 run.
    """
    c = m.c
    nt = int(round(c.T / c.dt))
    assert abs(nt * c.dt - c.T) < 1e-10, "T/dt must be an integer."
    assert N >= 1 and N == int(N)
    assert c.solveMode in ("sequential", "all-at-once"), "Unknown solveMode."
    spaceTime = c.solveMode == "all-at-once" and N > 1
    matrixFree = N == 1 and getattr(c, "marchingPredictor", "assembled") == "matrix-free"
    y, _ = tornado_project(m, np.zeros(m.ny))
    saveSteps = np.unique(np.concatenate([np.arange(0, nt + 1, c.snapshotEvery), [nt]]))
    run = SimpleNamespace()
    run.snapshots = np.zeros((m.ny, saveSteps.size))
    run.snapshots[:, 0] = y
    run.snapshotSteps = saveSteps
    run.t = np.arange(nt + 1) * c.dt
    run.N = N
    names = [
        "divergenceInf",
        "fluxRelativeError",
        "outletFlow",
        "maxSwirl",
        "kineticEnergy",
        "maxCFL",
        "pressureMin",
        "pressureMax",
        "backflowFraction",
    ]
    for name in names:
        setattr(run, name, np.zeros(nt + 1))
    run.snapshotError = np.full(saveSteps.size, np.nan)
    run.snapshotError[0] = 0
    outletR = m.r[m.outlet]
    qin = -2 * np.pi * c.R * np.sum(m.vb[:, -1] * m.dzCell)

    def record(k, impulse, cfl):
        f = tornado_fields(m, y)
        run.divergenceInf[k] = np.linalg.norm(m.Dy @ y + m.d, np.inf)
        qout = 2 * np.pi * np.sum(outletR * f.uz[-1, m.outlet]) * m.dr
        run.outletFlow[k] = qout
        run.fluxRelativeError[k] = abs(qout - qin) / qin
        run.maxSwirl[k] = np.max(np.abs(f.utheta))
        run.kineticEnergy[k] = (
            np.pi * c.rho * np.sum(m.vol * (f.uzCell**2 + f.urCell**2 + f.utheta**2).ravel(order="F"))
        )
        run.maxCFL[k] = cfl
        run.pressureMin[k] = np.min(c.rho * impulse / c.dt)
        run.pressureMax[k] = np.max(c.rho * impulse / c.dt)
        run.backflowFraction[k] = np.mean(f.uz[-1, m.outlet] < -1e-10)

    record(0, np.zeros(m.np), 0.0)
    clock = time.perf_counter()
    count = 0
    pi = np.zeros(m.np)
    for step in range(1, nt + 1):
        if matrixFree:
            rhs, st, f = tornado_marching_rhs(m, y)
        elif (step - 1) % N == 0:
            H, b, st = tornado_operator(m, y)
            if spaceTime:
                window = tornado_all_at_once(m, y, min(N, nt - step + 1))
        # Also check the evolving state inside a frozen window, using the actual
        # velocities rather than only the older frozen coefficients.
        if not matrixFree:
            f = tornado_fields(m, y)
        currentRate = np.max(np.abs(f.uzCell) / m.dzCell[:, None] + np.abs(f.urCell) / m.dr) + 2 * np.max(
            np.abs(f.utheta.ravel(order="F") / m.opW.rad)
        )
        cfl = c.dt * max(st.rate, currentRate)
        if not np.isfinite(cfl) or cfl > c.cflLimit:
            raise StabilityError(
                f"N={N}, t={(step - 1) * c.dt:.4g}: explicit rate*dt={cfl:.3g} exceeds {c.cflLimit:.3g}. Reduce dt."
            )
        if spaceTime:
            j = (step - 1) % N
            y = window.states[:, j]
            pi = window.pressureImpulses[:, j]
        elif matrixFree:
            y, pi = tornado_project(m, y + c.dt * rhs)
        else:
            y, pi = tornado_project(m, y + c.dt * (H @ y + b))
        assert np.all(np.isfinite(y)), "Nonfinite velocity encountered."
        record(step, pi, cfl)
        if count < saveSteps.size - 1 and step == saveSteps[count + 1]:
            count += 1
            run.snapshots[:, count] = y
            if reference is not None:
                run.snapshotError[count] = tornado_error(m, y, reference.snapshots[:, count])
        if c.progressEvery > 0 and step % c.progressEvery == 0:
            print(
                f"N={N}: t={step * c.dt:g} s, max|swirl|={run.maxSwirl[step]:g} m/s, "
                f"flux mismatch={run.fluxRelativeError[step]:.2e}",
                flush=True,
            )
    run.seconds = time.perf_counter() - clock
    run.final = y.copy()
    run.pressure = c.rho * pi / c.dt
    run.finalFields = _fields_struct(tornado_fields(m, y))
    return run


def _fields_struct(f):
    return SimpleNamespace(uz=f.uz, ur=f.ur, utheta=f.utheta, uzCell=f.uzCell, urCell=f.urCell)


def tornado_all_at_once(m, y0, N):
    """Actual sparse space-time solve for one frozen interval.

    Unknown at every fine step: [corrected velocities and swirl; pressure impulse].
    B0*x_j + B1*x_(j-1) = [dt*b;-d]. The pressure boundary matches the
    sequential projection exactly; there is no explicit dense projection matrix.
    """
    dt = m.c.dt
    ny = m.ny
    nP = m.np
    block = ny + nP
    H, b, _ = tornado_operator(m, y0)
    A = sp.eye(ny, format="csr") + dt * H
    B0 = sp.bmat([[sp.eye(ny), -m.Cy], [m.Dy, sp.csr_matrix((nP, nP))]])
    B1 = sp.bmat([[-A, sp.csr_matrix((ny, nP))], [sp.csr_matrix((nP, ny)), sp.csr_matrix((nP, nP))]])
    shift = sp.eye(N, k=-1)
    M = (sp.kron(sp.eye(N), B0) + sp.kron(shift, B1)).tocsc()
    rhs = np.tile(np.concatenate([dt * b, -m.d]), N)
    rhs[:ny] += A @ y0
    clock = time.perf_counter()
    x = spsolve(M, rhs)
    solveSeconds = time.perf_counter() - clock
    states = x.reshape((block, N), order="F")
    seq = np.zeros((ny, N))
    y = y0
    for j in range(N):
        y, _ = tornado_project(m, A @ y + dt * b)
        seq[:, j] = y
    check = SimpleNamespace(solveSeconds=solveSeconds)
    check.matrixOrder = M.shape[0]
    check.nonzeros = M.nnz
    check.relativeResidual = np.linalg.norm(M @ x - rhs) / max(np.linalg.norm(rhs), EPS)
    check.relativeStateDifference = np.linalg.norm(states[:ny, :] - seq) / max(np.linalg.norm(seq), EPS)
    check.finalVelocityError = tornado_error(m, states[:ny, -1], seq[:, -1])
    check.final = states[:ny, -1].copy()
    check.N = N
    check.states = states[:ny, :].copy()
    check.pressureImpulses = states[ny:, :].copy()
    # Do not report an uncomputed 2-norm condition number as established evidence.
    return check


def run_tornado_trial(c=None):
    """Reference, frozen comparisons, and one space-time check."""
    if c is None:
        c = tornado_config()
    os.makedirs(c.outputDir, exist_ok=True)
    m = tornado_build(c)
    c = m.c  # retain explicit ground setting, including legacy default
    print(f"Axisymmetric swirl: H={c.H:g}, R={c.R:g}, h={c.h:g}, r0={c.r0:g} m")
    print(f"Grid {c.Nz} x {c.Nr}; velocity/swirl DOFs {m.ny}; pressure DOFs {m.np}")
    print(f"Ground boundary: {c.groundBC}")
    inletUr = m.vb[m.inlet, -1]
    inletSwirl = m.inletSwirl[m.inlet]
    print(f"Inlet profile: {c.inletProfile}; radial inflow Q={m.inletFlow:.8g} m3/s")
    print(f"Reference Re_R={abs(c.urIn) * c.R / c.nu:.4g} (reference speed {abs(c.urIn):.4g} m/s)")
    print(
        f"Inlet face-centre ranges: ur=[{inletUr.min():.5g},{inletUr.max():.5g}], "
        f"utheta=[{inletSwirl.min():.5g},{inletSwirl.max():.5g}] m/s; uz=0"
    )
    results = SimpleNamespace(config=c)
    profile = {"z_m": m.z[m.inlet], "ur_mps": inletUr, "utheta_mps": inletSwirl, "uz_mps": np.zeros(inletUr.size)}
    results.inletProfile = SimpleNamespace(**profile)
    results.inletFlow = m.inletFlow
    write_table(os.path.join(c.outputDir, "inlet_profiles.csv"), profile)
    print("Running non-frozen reference (N=1)...", flush=True)
    results.reference = tornado_run(m, 1)
    Ns = sorted(set(int(n) for n in c.frozenSteps))
    results.frozen = []
    for n in Ns:
        if n == 1:
            frozen = SimpleNamespace(**vars(results.reference))
            frozen.snapshotError = np.zeros_like(results.reference.snapshotError)
        else:
            print(f"Running frozen interval N={n}...", flush=True)
            frozen = tornado_run(m, n, results.reference)
        results.frozen.append(frozen)
    if c.checkAllAtOnce:
        # Test with developed swirl, not only the zero-swirl initial condition.
        a = tornado_all_at_once(m, results.reference.final, c.allAtOnceSteps)
        results.allAtOnce = a
        print(
            f"All-at-once order {a.matrixOrder}: residual {a.relativeResidual:.3e}; "
            f"sequential difference {a.relativeStateDifference:.3e}"
        )
    rows = {
        k: []
        for k in (
            "N",
            "FrozenSeconds",
            "RelativeVelocityError",
            "MaxDivergence",
            "MaxRelativeFluxError",
            "FinalMaxSwirl",
            "WallSeconds",
        )
    }
    for n, r in zip(Ns, results.frozen):
        rows["N"].append(n)
        rows["FrozenSeconds"].append(n * c.dt)
        rows["RelativeVelocityError"].append(tornado_error(m, r.final, results.reference.final))
        rows["MaxDivergence"].append(float(np.max(r.divergenceInf)))
        rows["MaxRelativeFluxError"].append(float(np.max(r.fluxRelativeError)))
        rows["FinalMaxSwirl"].append(float(r.maxSwirl[-1]))
        rows["WallSeconds"].append(r.seconds)
    results.summary = SimpleNamespace(**{k: np.array(v) for k, v in rows.items()})
    _print_table(rows)
    write_table(os.path.join(c.outputDir, "summary.csv"), rows)
    Z, R = np.meshgrid(m.z, m.r, indexing="ij")
    f = results.reference.finalFields
    F = lambda a: a.ravel(order="F")
    write_table(
        os.path.join(c.outputDir, "reference_final_fields.csv"),
        {
            "z_m": F(Z),
            "r_m": F(R),
            "uz_mps": F(f.uzCell),
            "ur_mps": F(f.urCell),
            "utheta_mps": F(f.utheta),
            "pressure_Pa": results.reference.pressure,
        },
    )
    savemat_struct(os.path.join(c.outputDir, "tornado_results.mat"), results=results)
    if c.makePlots:
        from .plots import tornado_plot

        tornado_plot(m, results)
    return results


def _print_table(rows):
    names = list(rows)
    print("  ".join(f"{n:>22}" for n in names))
    for k in range(len(rows[names[0]])):
        print("  ".join(f"{rows[n][k]:>22.6g}" for n in names))
