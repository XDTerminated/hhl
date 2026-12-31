"""HHL matrix exports. Ports of export_tornado_hhl.m and export_tornado_exact_coarse_hhl.m."""

import os
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import matrix_power, spsolve
from scipy.sparse.linalg import norm as spnorm

from .build import tornado_build
from .conditioning import _face_weights, tornado_reduction
from .core import tornado_operator, tornado_project
from .io import load_results, savemat_struct, write_matrix

EPS = np.finfo(float).eps


def _snapshot(source, stateTime):
    times = source.reference.snapshotSteps * source.config.dt
    index = int(np.argmin(np.abs(times - stateTime)))
    assert abs(times[index] - stateTime) < 1e-8, "The requested starting time is not a saved snapshot."
    return source.reference.snapshots[:, index]


def _shift(N):
    return sp.eye(N, k=-1, format="csr")


def export_tornado_hhl(inputFile, opts=None, verbose=True):
    """Full sparse system and explicitly labelled tiny surrogate.

    No dense full-grid null-space basis, full-grid SVD or quantum solve.
    """
    opts = SimpleNamespace(**vars(opts)) if opts is not None else SimpleNamespace()
    opts.stateTime = getattr(opts, "stateTime", 200)
    opts.N = getattr(opts, "N", 10)
    opts.smallN = getattr(opts, "smallN", 4)
    opts.fullOnly = getattr(opts, "fullOnly", False)  # skip the two-mode surrogate
    if not hasattr(opts, "outputDir"):
        opts.outputDir = os.path.join(os.path.dirname(inputFile), "hhl_handoff")
    assert opts.N >= 1 and opts.N == int(opts.N)
    assert opts.fullOnly or (opts.smallN >= 2 and opts.smallN % 2 == 0)
    source = load_results(inputFile)
    m = tornado_build(source.config)
    c = m.c
    y0 = _snapshot(source, opts.stateTime)
    H, b, _ = tornado_operator(m, y0)
    Astep = sp.eye(m.ny, format="csr") + c.dt * H
    N = opts.N
    B0 = sp.bmat([[sp.eye(m.ny), -m.Cy], [m.Dy, sp.csr_matrix((m.np, m.np))]])
    B1 = sp.bmat([[-Astep, sp.csr_matrix((m.ny, m.np))], [sp.csr_matrix((m.np, m.ny)), sp.csr_matrix((m.np, m.np))]])
    native = sp.kron(sp.eye(N), B0) + sp.kron(_shift(N), B1)
    rhs = np.tile(np.concatenate([c.dt * b, -m.d]), N)
    rhs[: m.ny] += Astep @ y0
    states = np.zeros((m.ny, N))
    impulses = np.zeros((m.np, N))
    y = y0
    for j in range(N):
        y, impulses[:, j] = tornado_project(m, Astep @ y + c.dt * b)
        states[:, j] = y
    physicalReference = np.vstack([states, impulses]).ravel(order="F")
    # Same energy coordinates as tornado_reduction, without its dense null basis.
    face = _face_weights(m)
    Lref = c.R
    Uref = abs(c.urIn)
    sy = np.sqrt(np.concatenate([face, m.vol]) / Lref**3)
    spw = np.sqrt(m.vol / Lref**3)
    rowScale = np.tile(np.concatenate([sy / Uref, spw * Lref / Uref]), N)
    columnScale = np.tile(np.concatenate([Uref / sy, Uref * Lref / spw]), N)
    fullSystem = SimpleNamespace()
    fullSystem.A = (sp.diags(rowScale) @ native @ sp.diags(columnScale)).tocsc()
    fullSystem.rhs = rowScale * rhs
    fullSystem.reference = physicalReference / columnScale
    fullSystem.rowScale = rowScale
    fullSystem.columnScale = columnScale
    fullSystem.initialVelocity = y0
    fullSystem.states = states
    fullSystem.pressureImpulses = impulses
    fullSystem.config = c
    fullSystem.stateTime = opts.stateTime
    fullSystem.N = N
    fullSystem.sourceFile = inputFile
    fullSystem.ny = m.ny
    fullSystem.np = m.np
    fullSystem.Lref = Lref
    fullSystem.Uref = Uref
    fullSystem.relativeResidual = np.linalg.norm(fullSystem.A @ fullSystem.reference - fullSystem.rhs) / np.linalg.norm(
        fullSystem.rhs
    )
    assert fullSystem.relativeResidual < 1e-10
    fullSystem.description = (
        "Exact full frozen saddle system in weighted nondimensional coordinates; no spatial reduction."
    )
    if opts.fullOnly:
        savemat_struct(os.path.join(opts.outputDir, "full_frozen_system.mat"), fullSystem=fullSystem)
        handoff = SimpleNamespace(
            fullOrder=fullSystem.A.shape[0],
            fullNonzeros=fullSystem.A.nnz,
            fullResidual=fullSystem.relativeResidual,
            outputDir=opts.outputDir,
        )
        return handoff, fullSystem, None

    # A tiny Galerkin model derived from this same frozen operator. This is a
    # two-mode spatial approximation, NOT an exact reduction of the full flow.
    lift, _ = tornado_project(m, np.zeros(m.ny))
    seed = np.zeros(m.ny)
    o = m.opU
    seed[o.rows] = np.sin(np.pi * m.zf[o.iz] / c.H) * (1 - (m.r[o.jr] / c.R) ** 2)
    homogeneous = tornado_project(m, seed)[0] - lift
    z, r = np.meshgrid(m.z, m.r, indexing="ij")
    swirl = np.zeros(m.ny)
    swirl[m.nq :] = ((r / c.R) * (1 - r / c.R) * np.sin(np.pi * z / c.H)).ravel(order="F")
    # Include the actual initial deviation first, then an independent mode.
    # This preserves the initial state in the tiny subspace when nonzero;
    # subsequent spatial truncation is still an approximation.
    candidates = [sy * (y0 - lift), sy * homogeneous, sy * swirl]
    Z = np.zeros((m.ny, 0))
    for v in candidates:
        originalNorm = np.linalg.norm(v)
        v = v - Z @ (Z.T @ v)
        if np.linalg.norm(v) > max(1e-12, 1e-10 * originalNorm):
            Z = np.column_stack([Z, v / np.linalg.norm(v)])
        if Z.shape[1] == 2:
            break
    assert Z.shape[1] == 2, "Could not construct independent trial modes."
    tiny = SimpleNamespace(basis=Z, sy=sy, lift=lift, Uref=Uref)
    tiny.nullResidual = np.linalg.norm(m.Dy @ (Z / sy[:, None])) / max(spnorm(m.Dy), EPS)
    assert tiny.nullResidual < 1e-10
    K = Z.T @ (sy[:, None] * (Astep @ (Z / sy[:, None])))
    g = Z.T @ (sy * (c.dt * (H @ lift + b) / Uref))
    a0 = Z.T @ (sy * ((y0 - lift) / Uref))
    Nt = opts.smallN
    p = Nt // 2
    St = _shift(Nt)
    X = sp.kron(St, sp.csr_matrix(K)).tocsr()
    I = sp.eye(2 * Nt, format="csr")
    tiny.Ared = (I - X).tocsc()
    tiny.rhs = np.tile(g, Nt)
    tiny.rhs[:2] += K @ a0
    P = I.copy()
    term = I.copy()
    for _ in range(p - 1):
        term = term @ X
        P = P + term
    tiny.Atrans = (I - sp.kron(matrix_power(St, p), sp.csr_matrix(np.linalg.matrix_power(K, p)))).tocsc()
    tiny.rhsTrans = P @ tiny.rhs
    tiny.reference = spsolve(tiny.Ared, tiny.rhs)
    tiny.referenceTrans = spsolve(tiny.Atrans, tiny.rhsTrans)
    tiny.transformDifference = np.linalg.norm(tiny.reference - tiny.referenceTrans) / max(
        np.linalg.norm(tiny.reference), EPS
    )
    assert tiny.transformDifference < 1e-10
    target = sy * ((y0 - lift) / Uref)
    tiny.initialSpatialProjectionError = np.linalg.norm(Z @ a0 - target) / max(np.linalg.norm(target), EPS)
    tiny.kappa2Red = np.linalg.cond(tiny.Ared.toarray(), 2)
    tiny.kappa2Trans = np.linalg.cond(tiny.Atrans.toarray(), 2)
    tiny.K = K
    tiny.g = g
    tiny.a0 = a0
    tiny.N = Nt
    tiny.p = p
    tiny.config = c
    tiny.stateTime = opts.stateTime
    tiny.description = "Two-mode Galerkin surrogate of source-grid operator; not the exact 88x64 flow solution."
    tiny.hermitianRed = _embedding(tiny.Ared, tiny.rhs, tiny.reference, "two")
    tiny.hermitianTrans = _embedding(tiny.Atrans, tiny.rhsTrans, tiny.referenceTrans, "two")
    out = opts.outputDir
    os.makedirs(out, exist_ok=True)
    if verbose:
        print("Saving full_frozen_system.mat ...", flush=True)
    savemat_struct(os.path.join(out, "full_frozen_system.mat"), fullSystem=fullSystem)
    savemat_struct(os.path.join(out, "tiny_hhl_systems.mat"), tiny=tiny)
    # Additional plain CSV representations of the small matrices and vectors.
    write_matrix(os.path.join(out, "tiny_Ared.csv"), tiny.Ared.toarray())
    write_matrix(os.path.join(out, "tiny_Atrans.csv"), tiny.Atrans.toarray())
    write_matrix(
        os.path.join(out, "tiny_vectors.csv"),
        np.column_stack([tiny.rhs, tiny.reference, tiny.rhsTrans, tiny.referenceTrans]),
    )
    for name in ("Red", "Trans"):
        E = getattr(tiny, "hermitian" + name)
        write_matrix(os.path.join(out, f"H_{name.lower()}.csv"), E.Hscaled.toarray())
        write_matrix(
            os.path.join(out, f"H_{name.lower()}_vectors.csv"),
            np.column_stack([E.rhsNormalized, E.referenceNormalized]),
        )
    handoff = SimpleNamespace(
        fullOrder=fullSystem.A.shape[0],
        fullNonzeros=fullSystem.A.nnz,
        fullResidual=fullSystem.relativeResidual,
        tinyOrder=tiny.Ared.shape[0],
        hermitianOrder=tiny.hermitianRed.Hscaled.shape[0],
        kappa2Red=tiny.kappa2Red,
        kappa2Trans=tiny.kappa2Trans,
        spatialProjectionError=tiny.initialSpatialProjectionError,
        transformDifference=tiny.transformDifference,
        outputDir=out,
    )
    savemat_struct(os.path.join(out, "handoff_summary.mat"), handoff=handoff)
    for k, v in vars(handoff).items() if verbose else ():
        print(f"  {k}: {v}")
    return handoff, fullSystem, tiny


def _embedding(A, b, x, scaleNorm):
    """Hermitian embedding H=[0 A;A' 0], identity-padded to a power-of-two order."""
    n = A.shape[0]
    E = SimpleNamespace()
    E.H = sp.bmat([[sp.csr_matrix((n, n)), A], [A.T, sp.csr_matrix((n, n))]])
    E.rhs = np.concatenate([b, np.zeros(n)])
    E.reference = np.concatenate([np.zeros(n), x])
    # Identity padding, rather than zero padding, preserves nonsingularity.
    q = int(2 ** np.ceil(np.log2(2 * n)))
    E.H = sp.block_diag([E.H, sp.eye(q - 2 * n)], format="csc") if q > 2 * n else E.H.tocsc()
    E.rhs = np.concatenate([E.rhs, np.zeros(q - 2 * n)])
    E.reference = np.concatenate([E.reference, np.zeros(q - 2 * n)])
    if scaleNorm == "two":
        E.spectralScale = np.linalg.norm(E.H.toarray(), 2)
    else:
        # One-norm bound safely scales the Hermitian spectrum into [-1,1].
        E.spectralScale = spnorm(E.H, 1)
    E.Hscaled = E.H / E.spectralScale
    E.rhsNorm = np.linalg.norm(E.rhs)
    E.referenceNorm = np.linalg.norm(E.reference)
    E.rhsNormalized = E.rhs / E.rhsNorm
    E.referenceNormalized = E.reference / E.referenceNorm
    E.scaledSolution = E.spectralScale * E.reference / E.rhsNorm
    assert np.linalg.norm(E.Hscaled @ E.scaledSolution - E.rhsNormalized) < 1e-10
    if scaleNorm == "two":
        E.kappa2 = np.linalg.cond(E.H.toarray(), 2)
    return E


def export_tornado_exact_coarse_hhl(inputFile, outputDir, verbose=True):
    """Exact divergence-free/time transforms. Use only a small source grid: the null-space basis is dense."""
    source = load_results(inputFile)
    c = source.config
    assert c.Nz * c.Nr <= 352, "Use a small grid for this dense diagnostic."
    m = tornado_build(c)
    red = tornado_reduction(m)
    N = 4
    p = N // 2
    y0 = source.reference.final
    H, b, _ = tornado_operator(m, y0)
    Astep = sp.eye(m.ny, format="csr") + c.dt * H
    sy = red.sy[:, None]
    K = red.Z.T @ (sy * (Astep @ (red.Z / sy)))
    g = red.Z.T @ (red.sy * (c.dt * (H @ red.lift + b) / red.Uref))
    a0 = red.Z.T @ (red.sy * ((y0 - red.lift) / red.Uref))
    n = red.n
    S = _shift(N)
    X = sp.kron(S, sp.csr_matrix(K)).tocsr()
    exact = SimpleNamespace()
    exact.Ared = (sp.eye(n * N) - X).tocsc()
    exact.Atrans = (sp.eye(n * N) - sp.kron(matrix_power(S, p), sp.csr_matrix(np.linalg.matrix_power(K, p)))).tocsc()
    exact.rhs = np.tile(g, N)
    exact.rhs[:n] += K @ a0
    P = sp.eye(n * N, format="csr")
    term = P.copy()
    for _ in range(p - 1):
        term = term @ X
        P = P + term
    exact.rhsTrans = P @ exact.rhs
    exact.reference = spsolve(exact.Ared, exact.rhs)
    exact.referenceTrans = spsolve(exact.Atrans, exact.rhsTrans)
    exact.Z = red.Z
    exact.sy = red.sy
    exact.lift = red.lift
    exact.Uref = red.Uref
    exact.config = c
    exact.N = N
    exact.p = p
    exact.n = n
    exact.stateTime = c.T
    exact.sourceFile = inputFile
    Y = red.lift[:, None] + red.Uref * (red.Z @ exact.referenceTrans.reshape(N, n).T) / sy
    seq = np.zeros((m.ny, N))
    y = y0
    for j in range(N):
        y, _ = tornado_project(m, Astep @ y + c.dt * b)
        seq[:, j] = y
    exact.velocityRecoveryError = np.linalg.norm(Y - seq) / np.linalg.norm(seq)
    assert exact.velocityRecoveryError < 1e-10
    exact.kappa2Red = np.linalg.cond(exact.Ared.toarray(), 2)
    exact.kappa2Trans = np.linalg.cond(exact.Atrans.toarray(), 2)
    exact.red = _embedding(exact.Ared, exact.rhs, exact.reference, "one")
    exact.trans = _embedding(exact.Atrans, exact.rhsTrans, exact.referenceTrans, "one")
    exact.description = (
        "Exact reduction of a separate coarse-grid frozen discretization; "
        "not an approximation exported as the 88x64 solution."
    )
    os.makedirs(outputDir, exist_ok=True)
    savemat_struct(os.path.join(outputDir, "exact_coarse_hhl.mat"), exact=exact)
    report = SimpleNamespace(
        grid=[c.Nz, c.Nr],
        reducedOrder=n * N,
        paddedHermitianOrder=exact.red.H.shape[0],
        velocityRecoveryError=exact.velocityRecoveryError,
        kappa2Red=exact.kappa2Red,
        kappa2Trans=exact.kappa2Trans,
    )
    savemat_struct(os.path.join(outputDir, "summary.mat"), report=report)
    for k, v in vars(report).items() if verbose else ():
        print(f"  {k}: {v}")
    return report, exact
