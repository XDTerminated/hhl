"""Divergence-free reduction, time transformation and conditioning probes.

Ports of tornado_reduction.m, tornado_condition_window.m and
run_tornado_conditioning.m.
"""

import os
import time
from types import SimpleNamespace

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import factorized, matrix_power, spsolve
from scipy.sparse.linalg import norm as spnorm

from .actions import tornado_full_action, tornado_kappa2, tornado_time_action
from .build import tornado_build
from .config import OUTPUT_DIR, copy_config
from .core import tornado_error, tornado_fields, tornado_operator, tornado_project
from .io import load_results, savemat_struct, write_table
from .run import tornado_all_at_once

EPS = np.finfo(float).eps


def tornado_reduction(m):
    """Boundary-compatible cylindrical energy coordinates.

    D*q+d=0 is affine, so y=lift+Uref*diag(1./sqrt(weight))*Z*a.
    The outlet axial face has a HALF axial control volume. These face weights
    make diag(faceWeight)*C = D'*diag(cellWeight), including the open cap.
    """
    c = m.c
    Lref = c.R
    Uref = abs(c.urIn)
    red = SimpleNamespace()
    red.weight = np.concatenate([_face_weights(m), m.vol]) / Lref**3
    red.cellWeight = m.vol / Lref**3
    red.sy = np.sqrt(red.weight)
    red.sp = np.sqrt(red.cellWeight)
    Sy = sp.diags(red.sy)
    iSp = sp.diags(1 / red.sp)
    Sp = sp.diags(red.sp)
    iSy = sp.diags(1 / red.sy)
    red.C = (Sy @ (Lref * m.Cy) @ iSp).tocsr()
    red.D = (Sp @ (Lref * m.Dy) @ iSy).tocsr()
    red.adjointError = spnorm(red.C - red.D.T) / spnorm(red.C)
    assert red.adjointError < 1e-12, "Face/cell weights do not give the required adjoint identity."
    # Dense basis is intentional for this classical diagnostic prototype.
    # It is not claimed to be an efficient quantum encoding.
    clock = time.perf_counter()
    Zq = scipy.linalg.null_space(red.D[:, : m.nq].toarray())
    assert Zq.shape[1] == m.nq - m.np, "Unexpected divergence rank."
    red.Z = scipy.linalg.block_diag(Zq, np.eye(m.np))
    red.basisSeconds = time.perf_counter() - clock
    red.n = red.Z.shape[1]
    red.Lref = Lref
    red.Uref = Uref
    red.nullError = np.linalg.norm(red.D @ red.Z) / max(spnorm(red.D), EPS)
    red.orthogonalityError = np.linalg.norm(red.Z.T @ red.Z - np.eye(red.n))
    assert red.nullError < 1e-11 and red.orthogonalityError < 1e-9
    red.lift, _ = tornado_project(m, np.zeros(m.ny))
    red.liftDivergence = np.linalg.norm(m.Dy @ red.lift + m.d, np.inf)
    return red


def _face_weights(m):
    c = m.c
    w = np.zeros(m.nq)
    for j in range(c.Nr):
        w[m.U[1 : c.Nz, j]] = m.r[j] * m.zDual[1 : c.Nz] * m.dr
        if m.outlet[j]:
            w[m.U[c.Nz, j]] = 0.5 * m.r[j] * m.dzCell[-1] * m.dr
    for j in range(1, c.Nr):
        w[m.V[:, j]] = m.rf[j] * m.dzCell * m.dr
    assert np.all(w > 0)
    return w


def tornado_condition_window(m, red, y0, N, opts):
    """Reduced/time-transformed solve and conditioning."""
    assert N % 2 == 0, "Use even N so m=N/2 gives two-level temporal chains."
    dt = m.c.dt
    p = N // 2
    n = red.n
    H, b, _ = tornado_operator(m, y0)
    A = sp.eye(m.ny, format="csr") + dt * H
    Sy = sp.diags(red.sy)
    iSy = sp.diags(1 / red.sy)
    Aenergy = (Sy @ A @ iSy).tocsr()
    K = red.Z.T @ (Aenergy @ red.Z)
    g = red.Z.T @ (red.sy * (dt * (H @ red.lift + b) / red.Uref))
    a0 = red.Z.T @ (red.sy * ((y0 - red.lift) / red.Uref))
    assert np.linalg.norm(red.lift + red.Uref * (red.Z @ a0) / red.sy - y0) / max(np.linalg.norm(y0), EPS) < 1e-9, (
        "Starting state does not satisfy the affine constraint to the required tolerance."
    )
    rhs = np.tile(g, N)
    rhs[:n] += K @ a0
    Kp = np.linalg.matrix_power(K, p)
    # P_p*rhs = rhs + X*rhs + ... + X^(p-1)*rhs, X=S (x) K.
    transformedRhs = rhs.copy()
    term = rhs.copy()
    for _ in range(p - 1):
        term = term - tornado_time_action(term, "notransp", K, N, 1, False)
        transformedRhs = transformedRhs + term
    result = SimpleNamespace()
    if n * N <= opts.explicitOrderLimit:
        S = sp.eye(N, k=-1, format="csr")
        Ar = (sp.eye(n * N) - sp.kron(S, sp.csr_matrix(K))).tocsc()
        At = (sp.eye(n * N) - sp.kron(matrix_power(S, p), sp.csr_matrix(Kp))).tocsc()
        a = spsolve(Ar, rhs)
        at = spsolve(At, transformedRhs)
        result.explicitTimeMatrices = True
    else:
        a = tornado_time_action(rhs, "notransp", K, N, 1, True)
        at = tornado_time_action(transformedRhs, "notransp", Kp, N, p, True)
        result.explicitTimeMatrices = False
    recon = lambda coeffs: red.lift[:, None] + red.Uref * (red.Z @ coeffs.reshape(N, n).T) / red.sy[:, None]
    states = recon(a)
    transformedStates = recon(at)
    sequential = np.zeros((m.ny, N))
    impulses = np.zeros((m.np, N))
    y = y0
    for j in range(N):
        y, impulses[:, j] = tornado_project(m, A @ y + dt * b)
        sequential[:, j] = y

    # Recover pressure from EACH reconstructed state history and check the original
    # momentum and continuity equations, including its inhomogeneous boundary d.
    def originalResidual(Y):
        press = np.zeros((m.np, N))
        momentum = np.zeros_like(Y)
        div = np.zeros((m.np, N))
        old = y0
        for k in range(N):
            predictor = A @ old + dt * b
            press[:, k] = m.pressureSolve.solve(-m.mass @ (m.Dy @ predictor + m.d))
            momentum[:, k] = Y[:, k] - m.Cy @ press[:, k] - predictor
            div[:, k] = m.Dy @ Y[:, k] + m.d
            old = Y[:, k]
        res = np.linalg.norm(np.vstack([momentum, div])) / max(
            np.linalg.norm(np.vstack([Y, np.tile(m.d[:, None], (1, N))])), EPS
        )
        return res, press, np.max(np.abs(div))

    resR, pR, divR = originalResidual(states)
    resT, pT, divT = originalResidual(transformedStates)
    result.N = N
    result.polynomialDegree = p - 1
    result.timeStride = p
    result.fullOrder = N * (m.ny + m.np)
    result.reducedOrder = N * n
    result.balancedFullOrder = result.fullOrder
    result.basisSeconds = red.basisSeconds
    result.reducedStateError = np.linalg.norm(states - sequential) / np.linalg.norm(sequential)
    result.transformedStateError = np.linalg.norm(transformedStates - sequential) / np.linalg.norm(sequential)
    result.transformationCoordinateError = np.linalg.norm(at - a) / max(np.linalg.norm(a), EPS)
    result.reducedOriginalResidual = resR
    result.transformedOriginalResidual = resT
    result.reducedDivergence = divR
    result.transformedDivergence = divT
    result.pressureRecoveryError = np.linalg.norm(pT - impulses) / max(np.linalg.norm(impulses), EPS)
    result.reducedPressureRecoveryError = np.linalg.norm(pR - impulses) / max(np.linalg.norm(impulses), EPS)
    result.finalVelocityError = tornado_error(m, transformedStates[:, -1], sequential[:, -1])
    result.actualFullSolve = False
    if result.fullOrder <= opts.fullSolveOrderLimit:
        full = tornado_all_at_once(m, y0, N)
        result.actualFullSolve = True
        result.fullSolveError = np.linalg.norm(full.states - transformedStates) / np.linalg.norm(full.states)
    else:
        result.fullSolveError = np.nan
    assert (
        max(result.reducedStateError, result.transformedStateError, resR, resT, result.pressureRecoveryError) < 1e-8
    ), "Reduction or transformation does not preserve the original discrete equations."

    # Native-dimensional full system, followed by the explicitly documented
    # nondimensional/cylindrical-energy full system. Keep these metrics separate.
    F = SimpleNamespace(A=A, C=m.Cy, D=m.Dy)
    F.solve = lambda x: m.pressureSolve.solve(m.mass @ x)
    F.solveTranspose = lambda x: m.mass @ m.pressureSolve.solve(x)
    result.nativeFull = tornado_kappa2(
        lambda x, t: tornado_full_action(x, t, F, N, False),
        lambda x, t: tornado_full_action(x, t, F, N, True),
        result.fullOrder,
        opts,
    )
    Fe = SimpleNamespace(A=Aenergy, C=red.C, D=red.D)
    Le = red.D @ red.C
    Le = (0.5 * (Le + Le.T)).tocsc()
    fact = factorized(Le)
    Fe.solve = lambda x: _solve_columns(fact, x)
    Fe.solveTranspose = Fe.solve
    result.energyFull = tornado_kappa2(
        lambda x, t: tornado_full_action(x, t, Fe, N, False),
        lambda x, t: tornado_full_action(x, t, Fe, N, True),
        result.fullOrder,
        opts,
    )
    result.reduced = tornado_kappa2(
        lambda x, t: tornado_time_action(x, t, K, N, 1, False),
        lambda x, t: tornado_time_action(x, t, K, N, 1, True),
        result.reducedOrder,
        opts,
    )

    # When N=2p, time permutation gives p copies of [I,0;-K^p,I].
    # Its kappa2 is exactly ((sqrt(4+s^2)+s)/2)^2, s=||K^p||2, even when s>1.
    # An SVD of this much smaller dense block avoids a large time-matrix SVD.
    s = np.linalg.svd(Kp, compute_uv=False)
    result.normKpower = s[0]
    result.transformedKappa2 = ((np.sqrt(4 + s[0] ** 2) + s[0]) / 2) ** 2
    result.normK = np.linalg.norm(K, 2)
    result.transformedSigmaMax = (np.sqrt(4 + s[0] ** 2) + s[0]) / 2
    result.transformedSigmaMin = 1 / result.transformedSigmaMax
    result.nonzerosK = int(np.count_nonzero(K))
    result.densityK = result.nonzerosK / K.size
    result.allEstimatesConverged = (
        result.nativeFull.converged and result.energyFull.converged and result.reduced.converged
    )
    result.final = transformedStates[:, -1]
    return result


def _solve_columns(fact, x):
    if x.ndim == 1:
        return fact(x)
    return np.column_stack([fact(x[:, k]) for k in range(x.shape[1])])


def _interpolant(points, values):
    """Linear interpolation with nearest extrapolation (MATLAB griddedInterpolant 'linear','nearest')."""
    interp = RegularGridInterpolator(points, values, method="linear")
    lo = [p[0] for p in points]
    hi = [p[-1] for p in points]

    def evaluate(*coords):
        coords = [np.clip(np.asarray(q, dtype=float), l, h) for q, l, h in zip(coords, lo, hi)]
        shape = np.broadcast(*coords).shape
        pts = np.column_stack([np.broadcast_to(q, shape).ravel() for q in coords])
        return interp(pts).reshape(shape)

    return evaluate


def conditioning_defaults():
    o = SimpleNamespace()
    o.grid = [22, 16]
    o.sampleTimes = [0, 80, 200]
    o.N = [10, 20]
    o.svdTolerance = 1e-7
    o.svdIterations = 300
    o.svdSubspace = 30
    o.explicitOrderLimit = 8000
    o.fullSolveOrderLimit = 30000
    o.outputDir = os.path.join(OUTPUT_DIR, "conditioning_results")
    return o


def run_tornado_conditioning(inputFile, opts=None):
    """Probe fixed windows; does NOT rerun the flow history."""
    defaults = conditioning_defaults()
    if opts is not None:
        for k, v in vars(opts).items():
            setattr(defaults, k, v)
    opts = defaults
    source = load_results(inputFile)
    assert len(opts.grid) == 2 and all(n % 2 == 0 for n in opts.N)
    if np.size(getattr(source.config, "zFaces", [])) > 0:
        assert opts.grid[0] == source.config.Nz, "A graded source requires matching axial faces in this diagnostic."
    sourceModel = tornado_build(source.config)
    c = copy_config(source.config)
    c.Nz, c.Nr = int(opts.grid[0]), int(opts.grid[1])
    m = tornado_build(c)
    print(f"Constructing weighted divergence-free basis on {c.Nz} x {c.Nr} cells...", flush=True)
    red = tornado_reduction(m)
    print(f"Free velocity/swirl coordinates {m.ny} -> {red.n}; weighted adjoint residual {red.adjointError:.3e}")
    study = SimpleNamespace(sourceFile=inputFile, options=opts, config=c, probes=[])
    study.reduction = SimpleNamespace(**{k: v for k, v in vars(red).items() if k not in ("Z", "C", "D")})
    times = source.reference.snapshotSteps * source.config.dt
    requested = [t for t in opts.sampleTimes if t <= times.max() + 1e-10]
    if len(requested) < len(opts.sampleTimes):
        print(f"Source ends at {times.max():g} s; later requested states will not be fabricated.")
    cols = [
        "Nz",
        "Nr",
        "StateTime",
        "dt",
        "N",
        "FrozenSeconds",
        "FullOrder",
        "ReducedOrder",
        "NativeFullKappa2Estimate",
        "EnergyFullKappa2Estimate",
        "ReducedKappa2Estimate",
        "TransformedKappa2",
        "NormK",
        "NormKpower",
        "VelocityRecoveryError",
        "OriginalResidual",
        "AllEstimatesConverged",
        "TransferProjectionCorrection",
    ]
    rows = {k: [] for k in cols}
    for requestedTime in requested:
        index = int(np.argmin(np.abs(times - requestedTime)))
        assert abs(times[index] - requestedTime) < 1e-8, f"Requested time {requestedTime} is not a stored snapshot."
        ySource = source.reference.snapshots[:, index]
        if c.Nz == source.config.Nz and c.Nr == source.config.Nr:
            y0 = ySource
            transfer = 0.0
        else:
            f = tornado_fields(sourceModel, ySource)
            a = _interpolant((sourceModel.zf, sourceModel.r), f.uz)
            b = _interpolant((sourceModel.z, sourceModel.rf), f.ur)
            w = _interpolant((sourceModel.z, sourceModel.r), f.utheta)
            y0 = np.zeros(m.ny)
            o = m.opU
            y0[o.rows] = a(m.zf[o.iz], m.r[o.jr])
            o = m.opV
            y0[m.nuDof + o.rows] = b(m.z[o.iz], m.rf[o.jr])
            Zg, Rg = np.meshgrid(m.z, m.r, indexing="ij")
            y0[m.nq :] = w(Zg, Rg).ravel(order="F")
            candidate = y0
            y0, _ = tornado_project(m, candidate)
            transfer = np.linalg.norm(red.sy * (y0 - candidate)) / max(np.linalg.norm(red.sy * candidate), EPS)
        for N in opts.N:
            print(f"Conditioning probe at t={requestedTime:g} s, N={N} ...", flush=True)
            r = tornado_condition_window(m, red, y0, N, opts)
            r.stateTime = requestedTime
            r.interpolationProjectionCorrection = transfer
            study.probes.append(r)
            for k, v in zip(
                cols,
                [
                    c.Nz,
                    c.Nr,
                    requestedTime,
                    c.dt,
                    N,
                    N * c.dt,
                    r.fullOrder,
                    r.reducedOrder,
                    r.nativeFull.value,
                    r.energyFull.value,
                    r.reduced.value,
                    r.transformedKappa2,
                    r.normK,
                    r.normKpower,
                    r.finalVelocityError,
                    r.transformedOriginalResidual,
                    int(r.allEstimatesConverged),
                    transfer,
                ],
            ):
                rows[k].append(v)
            print(
                f"  kappa2: native full {r.nativeFull.value:.5g}, energy full {r.energyFull.value:.5g}, "
                f"reduced {r.reduced.value:.5g}, transformed {r.transformedKappa2:.5g}"
            )
    study.summary = SimpleNamespace(**{k: np.array(v) for k, v in rows.items()})
    os.makedirs(opts.outputDir, exist_ok=True)
    write_table(os.path.join(opts.outputDir, "conditioning_summary.csv"), rows)
    savemat_struct(os.path.join(opts.outputDir, "conditioning_study.mat"), study=study)
    from .plots import plot_conditioning

    plot_conditioning(study, opts.outputDir)
    return study
