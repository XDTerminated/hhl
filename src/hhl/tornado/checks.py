"""Implementation checks: ports of the check_tornado*.m suites.

These verify implementation, not grid convergence or tornado fidelity.
"""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.linalg import matrix_power, spsolve

from .actions import tornado_full_action, tornado_time_action
from .build import tornado_build, tornado_inlet_profile
from .conditioning import tornado_condition_window, tornado_reduction
from .config import OUTPUT_DIR, copy_config, tornado_config, tornado_ground_mesh
from .core import (
    KINDS,
    tornado_error,
    tornado_fields,
    tornado_homogeneous_projection,
    tornado_marching_rhs,
    tornado_operator,
    tornado_project,
    tornado_transport_samples,
)
from .run import tornado_all_at_once, tornado_run


def _report(report, message):
    for k, v in vars(report).items():
        print(f"  {k}: {v}")
    print(message)
    return report


def check_tornado():
    """Algebraic and physical-consistency checks on a small grid."""
    c = tornado_config()
    c.Nz = 22
    c.Nr = 16
    c.dt = 0.01
    c.T = 1.0
    c.snapshotEvery = 10
    c.progressEvery = 0
    c.makePlots = False
    c.checkAllAtOnce = False
    m = tornado_build(c)
    report = SimpleNamespace()
    y, _ = tornado_project(m, np.zeros(m.ny))
    report.initialDivergence = np.linalg.norm(m.Dy @ y + m.d, np.inf)
    again, _ = tornado_project(m, y)
    report.projectionIdempotence = np.linalg.norm(again - y) / np.linalg.norm(y)
    assert report.initialDivergence < 1e-10
    assert report.projectionIdempotence < 1e-10

    # Regular solid-body rotation has zero vector radial Laplacian: Delta w-w/r^2=0.
    # Test all axial locations and radii excluding only the prescribed outer inlet.
    w = np.tile(m.r, (c.Nz, 1))
    lap = m.opW.lap @ w.ravel(order="F")
    mask = np.ones((c.Nz, c.Nr), bool)
    mask[:, -1] = False
    report.solidBodyViscousResidual = np.linalg.norm(lap[mask.ravel(order="F")], np.inf)
    assert report.solidBodyViscousResidual < 1e-10

    # Radial vector field v=r has zero vector Laplacian away from the outer
    # prescribed face; this also exercises the exact axis value v(0)=0.
    v = np.tile(m.rf[1:-1], (c.Nz, 1))
    lap = m.opV.lap @ v.ravel(order="F")
    mask = np.ones((c.Nz, c.Nr - 1), bool)
    mask[:, -1] = False
    report.radialLinearViscousResidual = np.linalg.norm(lap[mask.ravel(order="F")], np.inf)
    assert report.radialLinearViscousResidual < 1e-10

    # Reference and frozen time-stepping: unchanged spatial discretization.
    ref = tornado_run(m, 1)
    a = tornado_all_at_once(m, ref.final, 5)
    report.spaceTimeOrder = a.matrixOrder
    report.spaceTimeResidual = a.relativeResidual
    report.spaceTimeSequentialDifference = a.relativeStateDifference
    assert a.relativeResidual < 1e-10 and a.relativeStateDifference < 1e-10

    seq = tornado_run(m, 5, ref)
    c.solveMode = "all-at-once"
    mm = tornado_build(c)
    block = tornado_run(mm, 5, ref)
    report.fullRunSequentialDifference = tornado_error(m, block.final, seq.final)
    assert report.fullRunSequentialDifference < 1e-10
    report.maxFluxMismatch = np.max(ref.fluxRelativeError)
    report.maxDivergence = np.max(ref.divergenceInf)
    assert report.maxFluxMismatch < 1e-10 and report.maxDivergence < 1e-10

    # Holding convection for ten steps should approach the N=1 calculation when
    # dt and physical frozen duration shrink. Compare against non-frozen runs
    # separately at each dt so time discretization is not counted as freezing.
    coarse = tornado_run(m, 10, ref)
    c.solveMode = "sequential"
    c.dt = c.dt / 2
    c.snapshotEvery = 20
    fineModel = tornado_build(c)
    fineRef = tornado_run(fineModel, 1)
    fine = tornado_run(fineModel, 10, fineRef)
    report.coarseFreezingError = tornado_error(m, coarse.final, ref.final)
    report.fineFreezingError = tornado_error(fineModel, fine.final, fineRef.final)
    assert report.fineFreezingError < report.coarseFreezingError
    return _report(report, "All implementation checks passed. Spatial/temporal convergence remains to be studied.")


def _svd_opts(tol):
    return SimpleNamespace(
        svdTolerance=tol, svdIterations=300, svdSubspace=30, explicitOrderLimit=8000, fullSolveOrderLimit=30000
    )


def _space_time(m, A, C, D, N):
    B0 = sp.bmat([[sp.eye(m.ny), -C], [D, sp.csr_matrix((m.np, m.np))]])
    B1 = sp.bmat([[-A, sp.csr_matrix((m.ny, m.np))], [sp.csr_matrix((m.np, m.ny)), sp.csr_matrix((m.np, m.np))]])
    S = sp.eye(N, k=-1)
    return (sp.kron(sp.eye(N), B0) + sp.kron(S, B1)).tocsr()


def check_tornado_conditioning():
    """Independent explicit-SVD/operator checks."""
    c = tornado_config()
    c.Nz = 11
    c.Nr = 8
    m = tornado_build(c)
    red = tornado_reduction(m)
    y0 = red.lift.copy()
    z, r = np.meshgrid(m.z, m.r, indexing="ij")
    y0[m.nq :] = (0.3 * (r / c.R) * np.exp(-z / c.H)).ravel(order="F")
    opts = _svd_opts(1e-9)
    N = 2
    check = tornado_condition_window(m, red, y0, N, opts)
    H, _, _ = tornado_operator(m, y0)
    A = sp.eye(m.ny, format="csr") + c.dt * H
    M = _space_time(m, A, m.Cy, m.Dy, N)
    Sy = sp.diags(red.sy)
    iSy = sp.diags(1 / red.sy)
    Ae = (Sy @ A @ iSy).tocsr()
    Me = _space_time(m, Ae, red.C, red.D, N)
    K = red.Z.T @ (Ae @ red.Z)
    Mr = sp.eye(red.n * N) - sp.kron(sp.eye(N, k=-1), sp.csr_matrix(K))
    report = SimpleNamespace()
    report.nativeFullExact = np.linalg.cond(M.toarray(), 2)
    report.energyFullExact = np.linalg.cond(Me.toarray(), 2)
    report.reducedExact = np.linalg.cond(Mr.toarray(), 2)
    report.nativeFullEstimate = check.nativeFull.value
    report.energyFullEstimate = check.energyFull.value
    report.reducedEstimate = check.reduced.value
    exact = np.array([report.nativeFullExact, report.energyFullExact, report.reducedExact])
    est = np.array([report.nativeFullEstimate, report.energyFullEstimate, report.reducedEstimate])
    report.conditionEstimateRelativeErrors = np.abs(exact - est) / exact
    assert np.all(report.conditionEstimateRelativeErrors < 1e-6) and check.allEstimatesConverged
    F = SimpleNamespace(A=A, C=m.Cy, D=m.Dy)
    F.solve = lambda x: m.pressureSolve.solve(m.mass @ x)
    F.solveTranspose = lambda x: m.mass @ m.pressureSolve.solve(x)
    rng = np.random.default_rng(12)
    x = rng.standard_normal((M.shape[0], 2))
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    report.fullActionError = rel(tornado_full_action(x, "notransp", F, N, False), M @ x)
    report.fullTransposeError = rel(tornado_full_action(x, "transp", F, N, False), M.T @ x)
    report.fullInverseError = rel(M @ tornado_full_action(x, "notransp", F, N, True), x)
    report.fullInverseTransposeError = rel(M.T @ tornado_full_action(x, "transp", F, N, True), x)
    assert (
        max(
            report.fullActionError, report.fullTransposeError, report.fullInverseError, report.fullInverseTransposeError
        )
        < 1e-10
    )
    # A deliberately non-normal, amplifying block: do not assume ||K^p||<=1.
    Kt = np.array([[1, 0.2], [0, 0.95]])
    Nt = 10
    p = 5
    St = sp.eye(Nt, k=-1, format="csr")
    Ktp = np.linalg.matrix_power(Kt, p)
    Mt = sp.eye(2 * Nt) - sp.kron(matrix_power(St, p), sp.csr_matrix(Ktp))
    s = np.linalg.norm(Ktp, 2)
    report.amplifyingBlockNorm = s
    report.transformedFormula = ((np.sqrt(4 + s**2) + s) / 2) ** 2
    report.transformedExact = np.linalg.cond(Mt.toarray(), 2)
    assert abs(report.transformedFormula / report.transformedExact - 1) < 1e-12
    v = rng.standard_normal((2 * Nt, 2))
    assert np.linalg.norm(tornado_time_action(v, "notransp", Ktp, Nt, p, False) - Mt @ v) < 1e-12
    assert np.linalg.norm(tornado_time_action(v, "transp", Ktp, Nt, p, False) - Mt.T @ v) < 1e-12
    assert np.linalg.norm(Mt @ tornado_time_action(v, "notransp", Ktp, Nt, p, True) - v) < 1e-12
    assert np.linalg.norm(Mt.T @ tornado_time_action(v, "transp", Ktp, Nt, p, True) - v) < 1e-12
    report.velocityRecoveryError = check.finalVelocityError
    report.originalResidual = check.transformedOriginalResidual
    report.pressureRecoveryError = check.pressureRecoveryError
    return _report(report, "Conditioning/reconstruction checks passed, including independent full SVDs.")


def check_tornado_no_slip():
    """Boundary consistency and transformed-solution checks."""
    c = tornado_config()
    c.Nz = 11
    c.Nr = 8
    slip = tornado_build(c)
    c.groundBC = "no-slip"
    wall = tornado_build(c)
    legacy = copy_config(c)
    del legacy.groundBC
    old = tornado_build(legacy)
    assert (slip.opW.lap - old.opW.lap).count_nonzero() == 0
    assert (slip.Dy != wall.Dy).nnz == 0 and (slip.Cy != wall.Cy).nnz == 0
    assert (slip.opU.lap != wall.opU.lap).nnz == 0
    # v=z*r and w=z*r satisfy zero wall speed and have zero axial second
    # derivative. At the first row, odd ghosts must reproduce that derivative.
    checks = np.zeros(2)
    differences = np.zeros(2)
    for k, kind in enumerate(("opV", "opW")):
        a = getattr(wall, kind)
        b = getattr(slip, kind)
        values = wall.z[a.iz] * a.rad
        bottom = a.rows[a.iz == 0]
        axialSecond = (a.zp - a.zm) @ values / wall.dz
        checks[k] = np.max(np.abs(axialSecond[bottom]))
        expected = np.zeros_like(values)
        expected[bottom] = -2 * values[bottom] / wall.dz**2
        differences[k] = np.linalg.norm((a.lap - b.lap) @ values - expected, np.inf)
    assert max(checks.max(), differences.max()) < 1e-12
    report = SimpleNamespace(axialLinearProfileResidual=checks, wallStencilDifferenceResidual=differences)
    # Nonzero interior swirl, compatible meridional flow; both boundary
    # treatments start with identical flux lifting but evolve differently.
    red = tornado_reduction(wall)
    y0 = red.lift.copy()
    z, r = np.meshgrid(wall.z, wall.r, indexing="ij")
    y0[wall.nq :] = (0.3 * (r / c.R) * np.sin(np.pi * z / (2 * c.H))).ravel(order="F")
    Hw, bw, _ = tornado_operator(wall, y0)
    Hs, bs, _ = tornado_operator(slip, y0)
    report.predictorBoundaryEffect = np.linalg.norm((Hw - Hs) @ y0 + bw - bs)
    assert report.predictorBoundaryEffect > 1e-8
    p = tornado_condition_window(wall, red, y0, 10, _svd_opts(1e-8))
    report.velocityRecoveryError = p.finalVelocityError
    report.pressureRecoveryError = p.pressureRecoveryError
    report.originalResidual = p.transformedOriginalResidual
    report.fullAllAtOnceDifference = p.fullSolveError
    report.transformedKappa2 = p.transformedKappa2
    assert p.actualFullSolve and p.allEstimatesConverged
    return _report(report, "No-slip boundary and transformed-system checks passed.")


# ---------------------------------------------------------------- later studies


def _udf_small(graded=False, Nr=8):
    c = tornado_config()
    c.Nz = 11
    c.Nr = Nr
    c.inletProfile = "udf"
    c.groundBC = "no-slip"
    c.dt = 0.005
    if graded:
        c = tornado_ground_mesh(c, 10, 12)
    return c


def _swirl_state(m, scale=0.3):
    y, _ = tornado_project(m, np.zeros(m.ny))
    z, r = np.meshgrid(m.z, m.r, indexing="ij")
    y[m.nq :] = (scale * r / m.c.R * np.sin(np.pi * z / m.c.H)).ravel(order="F")
    return y


def check_tornado_marching_rhs():
    """Independent assembled-vs-direct momentum action, all inlet/ground combinations."""
    c = tornado_config()
    c.Nz = 22
    c.Nr = 16
    c.dt = 0.005
    c.T = 1.0
    c.snapshotEvery = 20
    c.progressEvery = 0
    report = SimpleNamespace(actionErrors=np.zeros(4), rateErrors=np.zeros(4))
    for k, (profile, ground) in enumerate(
        (("constant", "free-slip"), ("constant", "no-slip"), ("udf", "free-slip"), ("udf", "no-slip"))
    ):
        c.inletProfile = profile
        c.groundBC = ground
        m = tornado_build(c)
        y = _swirl_state(m)
        H, b, st = tornado_operator(m, y)
        rhs, s, _ = tornado_marching_rhs(m, y)
        report.actionErrors[k] = np.linalg.norm(rhs - H @ y - b) / max(np.linalg.norm(H @ y + b), np.finfo(float).eps)
        report.rateErrors[k] = abs(st.rate - s.rate)
    assert report.actionErrors.max() < 1e-12 and report.rateErrors.max() < 1e-12
    c.inletProfile = "udf"
    c.groundBC = "no-slip"
    m = tornado_build(c)
    a = tornado_run(m, 1)
    c.marchingPredictor = "matrix-free"
    b = tornado_run(tornado_build(c), 1)
    report.fullRunDifference = tornado_error(m, a.final, b.final)
    report.historyDifference = np.linalg.norm(a.maxSwirl - b.maxSwirl, np.inf)
    assert report.fullRunDifference < 1e-11 and report.historyDifference < 1e-11
    return _report(report, "Direct marching RHS matches the assembled reference.")


def check_tornado_inlet_profile():
    """UDF formula, affine boundary, legacy configuration and matrix checks."""
    c = tornado_config()
    old = copy_config(c)
    for name in ("inletProfile", "udfLengthScale", "udfVelocityScale", "udfReferenceHeight"):
        delattr(old, name)
    legacy = tornado_build(old)
    constant = tornado_build(c)
    assert np.array_equal(legacy.d, constant.d) and np.array_equal(legacy.opW.brp, constant.opW.brp)
    c.inletProfile = "udf"
    c.groundBC = "no-slip"
    z = np.array([0, 0.1, 0.2, 1, 3.0])
    u, w, v = tornado_inlet_profile(c, z)
    expectedU = np.array(
        [0, -0.3211 * 0.5**0.1429, -0.3211, 0.01 * (49.26 * 5**0.1736 - 81.37), 0.01 * (49.26 * 15**0.1736 - 81.37)]
    )
    expectedW = 0.203 * (z / 0.2) ** 0.1816
    report = SimpleNamespace(
        radialFormulaError=np.linalg.norm(u - expectedU, np.inf),
        swirlFormulaError=np.linalg.norm(w - expectedW, np.inf),
    )
    assert max(report.radialFormulaError, report.swirlFormulaError) < 1e-13 and np.all(v == 0)
    # Value is continuous at the UDF piecewise join; the slope can change.
    left = tornado_inlet_profile(c, np.array([0.2 * (1 - 1e-10)]))[0][0]
    right = tornado_inlet_profile(c, np.array([0.2 * (1 + 1e-10)]))[0][0]
    report.joinDifference = abs(right - left)
    assert report.joinDifference < 1e-9
    c.Nz = 22
    c.Nr = 16
    c.dt = 0.005
    c.T = 0.2
    c.progressEvery = 0
    c.snapshotEvery = 10
    m = tornado_build(c)
    inletCells = np.flatnonzero(m.inlet)
    ur, wt, _ = tornado_inlet_profile(c, m.z[inletCells])
    assert np.linalg.norm(m.vb[m.inlet, -1] - ur, np.inf) == 0
    for k, i in enumerate(inletCells):
        assert abs(m.opW.brp[m.W[i, -1] - m.nq] - 2 * wt[k] / m.dr) < 1e-12
    y0, _ = tornado_project(m, np.zeros(m.ny))
    report.initialDivergence = np.linalg.norm(m.Dy @ y0 + m.d, np.inf)
    assert report.initialDivergence < 1e-10
    ref = tornado_run(m, 1)
    seq = tornado_run(m, 5, ref)
    c.solveMode = "all-at-once"
    block = tornado_run(tornado_build(c), 5, ref)
    report.fullRunAllAtOnceDifference = tornado_error(m, block.final, seq.final)
    assert report.fullRunAllAtOnceDifference < 1e-10
    report.shortRunFreezingError = tornado_error(m, seq.final, ref.final)
    report.maxFluxMismatch = ref.fluxRelativeError.max()
    assert report.maxFluxMismatch < 1e-10
    # The profile changes affine forcing, not the divergence/gradient operators.
    cc = copy_config(m.c)
    cc.inletProfile = "constant"
    mc = tornado_build(cc)
    assert (m.Dy != mc.Dy).nnz == 0 and (m.Cy != mc.Cy).nnz == 0
    red = tornado_reduction(m)
    p = tornado_condition_window(m, red, ref.final, 10, _svd_opts(1e-8))
    report.transformedVelocityError = p.finalVelocityError
    report.originalEquationResidual = p.transformedOriginalResidual
    report.transformedKappa2 = p.transformedKappa2
    assert p.allEstimatesConverged
    return _report(report, "UDF inlet formula, affine boundary and matrix checks passed.")


def check_tornado_graded_mesh():
    """Graded-mesh geometry, manufactured fields, projection and matrix equivalence."""
    c = tornado_config()
    c.Nz = 22
    c.Nr = 16
    c.inletProfile = "udf"
    c.groundBC = "no-slip"
    u = tornado_build(c)
    explicit = copy_config(c)
    explicit.zFaces = np.linspace(0, c.H, c.Nz + 1)
    uu = tornado_build(explicit)
    assert (u.Dy != uu.Dy).nnz == 0 and (u.Cy != uu.Cy).nnz == 0 and (u.opW.lap != uu.opW.lap).nnz == 0
    report = SimpleNamespace(quadraticErrors=np.zeros(2))
    for k in range(2):
        cc = tornado_ground_mesh(c, 10 * 2**k, 12 * 2**k)
        m = tornado_build(cc)
        Z, R = np.meshgrid(m.z, m.r, indexing="ij")
        L = m.opW.lap @ (Z * R).ravel(order="F")
        mask = np.ones((cc.Nz, cc.Nr), bool)
        mask[-1, :] = False
        mask[:, -1] = False
        assert np.max(np.abs(L[mask.ravel(order="F")])) < 1e-10
        Q = m.opW.lap @ (Z**2 * R).ravel(order="F")
        mask = ((Z > 0.5) & (Z < 2.5)) | ((Z > 4) & (Z < 10))
        mask[:, -1] = False
        mf = mask.ravel(order="F")
        error = Q - 2 * R.ravel(order="F")
        report.quadraticErrors[k] = np.sqrt(np.sum(m.vol[mf] * error[mf] ** 2) / np.sum(m.vol[mf]))
    assert report.quadraticErrors[1] < 0.4 * report.quadraticErrors[0]
    cc = tornado_ground_mesh(c, 10, 12)
    cc.dt = 0.005
    cc.T = 0.2
    cc.snapshotEvery = 10
    cc.progressEvery = 0
    m = tornado_build(cc)
    y, _ = tornado_project(m, np.zeros(m.ny))
    report.initialDivergence = np.linalg.norm(m.Dy @ y + m.d, np.inf)
    assert report.initialDivergence < 1e-10
    f = tornado_fields(m, y)
    report.fluxError = abs(2 * np.pi * np.sum(m.r[m.outlet] * f.uz[-1, m.outlet]) * m.dr - m.inletFlow) / m.inletFlow
    assert report.fluxError < 1e-10
    y = _swirl_state(m)
    H, b, s = tornado_operator(m, y)
    rhs, ss, _ = tornado_marching_rhs(m, y)
    report.directRhsError = np.linalg.norm(H @ y + b - rhs) / np.linalg.norm(rhs)
    assert report.directRhsError < 1e-12
    assert abs(s.rate - ss.rate) < 1e-12
    ref = tornado_run(m, 1)
    cc.marchingPredictor = "matrix-free"
    direct = tornado_run(tornado_build(cc), 1)
    report.marchingError = tornado_error(m, ref.final, direct.final)
    assert report.marchingError < 1e-11
    red = tornado_reduction(m)
    report.weightedAdjointError = red.adjointError
    p = tornado_condition_window(m, red, ref.final, 4, _svd_opts(1e-8))
    report.transformedRecoveryError = p.finalVelocityError
    report.originalResidual = p.transformedOriginalResidual
    assert p.allEstimatesConverged
    return _report(report, "Graded-mesh geometry, stencil, projection and equivalence checks passed.")


def check_tornado_continuation():
    """Restart, frozen-action and perturbation checks on a small graded grid."""
    from .marching import run_tornado_continuation, tornado_frozen_marching_context, tornado_frozen_marching_rhs
    from .perturbation import tornado_localized_perturbation

    c = tornado_ground_mesh(tornado_config(), 10, 12)
    c.Nr = 16
    c.inletProfile = "udf"
    c.groundBC = "no-slip"
    c.dt = 0.005
    c.T = 0.2
    c.snapshotEvery = 10
    c.progressEvery = 0
    m = tornado_build(c)
    y0, _ = tornado_project(m, np.zeros(m.ny))
    frozen = _swirl_state(m)
    ctx = tornado_frozen_marching_context(m, frozen)
    H, b, _ = tornado_operator(m, frozen)
    x = frozen + 0.01 * np.sin(np.arange(1, m.ny + 1))
    rhs = tornado_frozen_marching_rhs(m, x, ctx)
    expected = H @ x + b
    report = SimpleNamespace(frozenActionError=np.linalg.norm(rhs - expected) / np.linalg.norm(expected))
    assert report.frozenActionError < 1e-12
    opts = SimpleNamespace(snapshotSeconds=0.05, progressSeconds=10.0)
    report.restartErrors = np.zeros(3)
    report.legacyErrors = np.zeros(3)
    for j, N in enumerate((1, 5, 10)):
        full = run_tornado_continuation(m, y0, 0, 0.2, N, opts, quiet=True)
        first = run_tornado_continuation(m, y0, 0, 0.1, N, opts, quiet=True)
        second = run_tornado_continuation(m, first.final, 0.1, 0.2, N, opts, quiet=True)
        report.restartErrors[j] = tornado_error(m, second.final, full.final)
        report.legacyErrors[j] = tornado_error(m, tornado_run(m, N).final, full.final)
    assert max(report.restartErrors.max(), report.legacyErrors.max()) < 1e-11
    delta, info = tornado_localized_perturbation(m, y0, 1e-6)
    report.perturbation = info
    assert np.linalg.norm(m.Dy @ delta, np.inf) < 1e-10
    return _report(report, "Restart, frozen-action and perturbation checks passed.")


def check_tornado_implicit():
    """Independent assembly, monolithic solve, full-time and restart checks of the implicit predictor."""
    from .marching import (
        run_tornado_implicit,
        tornado_implicit_context,
        tornado_implicit_predictor,
        tornado_predictor_blocks,
    )

    c = tornado_ground_mesh(tornado_config(), 10, 12)
    c.Nr = 16
    c.inletProfile = "udf"
    c.groundBC = "no-slip"
    c.dt = 0.005
    m = tornado_build(c)
    y = _swirl_state(m)
    blocks = tornado_predictor_blocks(m, y)
    H, b, _ = tornado_operator(m, y)
    C = sp.diags(blocks.centrifugalCoefficient) @ m.wToV
    Hb = sp.bmat(
        [
            [sp.block_diag([blocks.HU, blocks.HV]), sp.vstack([sp.csr_matrix((m.nuDof, m.np)), C])],
            [sp.csr_matrix((m.np, m.nq)), blocks.HW],
        ]
    )
    bb = np.concatenate([blocks.bU, blocks.bV, blocks.bW])
    report = SimpleNamespace(
        operatorError=sp.linalg.norm(H - Hb) / sp.linalg.norm(H),
        boundaryError=np.linalg.norm(b - bb) / np.linalg.norm(b),
    )
    ctx = tornado_implicit_context(m, y)
    a, report.predictorResidual = tornado_implicit_predictor(m, y, ctx, True)
    expected = spsolve((sp.eye(m.ny) - c.dt * H).tocsc(), y + c.dt * b)
    report.monolithicPredictorError = np.linalg.norm(a - expected) / np.linalg.norm(expected)
    # A prescribed frozen history must give identical sequential/full-time solves.
    N = 5
    M = (sp.eye(m.ny) - c.dt * H).tocsr()
    Z0 = sp.csr_matrix((m.np, m.np))
    B0 = sp.bmat([[M, -(M @ m.Cy)], [m.Dy, Z0]])
    B1 = sp.bmat([[-sp.eye(m.ny), None], [None, Z0]])
    A = (sp.kron(sp.eye(N), B0) + sp.kron(sp.eye(N, k=-1), B1)).tocsc()
    rhs = np.tile(np.concatenate([c.dt * b, -m.d]), N)
    rhs[: m.ny] += y
    x = spsolve(A, rhs).reshape((m.ny + m.np, N), order="F")
    seq = y
    for _ in range(N):
        seq = tornado_project(m, tornado_implicit_predictor(m, seq, ctx)[0])[0]
    report.spaceTimeVelocityError = tornado_error(m, x[: m.ny, -1], seq)
    report.spaceTimeResidual = np.linalg.norm(A @ x.ravel(order="F") - rhs) / np.linalg.norm(rhs)
    opts = SimpleNamespace(snapshotSeconds=0.05, progressSeconds=10.0, outputFile="")
    full = run_tornado_implicit(m, y, 0, 0.2, 5, opts, quiet=True)
    first = run_tornado_implicit(m, y, 0, 0.1, 5, opts, quiet=True)
    second = run_tornado_implicit(m, first.final, 0.1, 0.2, 5, opts, quiet=True)
    report.restartError = tornado_error(m, second.final, full.final)
    assert max(vars(report).values()) < 1e-10
    return _report(report, "Implicit assembly, monolithic, full-time and restart checks passed.")


def check_tornado_full_scale():
    """Unit consistency under x*100, u*50, t*2 (with 1/5000 viscosity on the small case)."""
    from .perturbation import tornado_localized_perturbation

    a = tornado_ground_mesh(tornado_config(), 10, 12)
    a.Nr = 16
    a.inletProfile = "udf"
    a.groundBC = "no-slip"
    a.dt = 0.005
    # Equivalent small-coordinate viscosity for the physical full-scale case.
    a.nu = 1.5e-5 / 5000
    b = copy_config(a)
    b.H = 100 * a.H
    b.R = 100 * a.R
    b.h = 100 * a.h
    b.r0 = 100 * a.r0
    b.zFaces = 100 * a.zFaces
    b.udfLengthScale = 1.0
    b.udfVelocityScale = 0.5
    b.urIn = 50 * a.urIn
    b.uthetaIn = 50 * a.uthetaIn
    b.dt = 2 * a.dt
    b.nu = 1.5e-5
    m = tornado_build(a)
    M = tornado_build(b)
    y, _ = tornado_project(m, np.zeros(m.ny))
    y[m.nq :] = 0.3 * np.sin(np.arange(1, m.np + 1) / m.np * np.pi)
    Y = 50 * y
    f, _, _ = tornado_marching_rhs(m, y)
    Fm, _, _ = tornado_marching_rhs(M, Y)
    report = SimpleNamespace(rhsScalingError=np.linalg.norm(Fm / 25 - f) / np.linalg.norm(f))
    nxt = tornado_project(m, y + a.dt * f)[0]
    NXT = tornado_project(M, Y + b.dt * Fm)[0]
    report.stepScalingError = np.linalg.norm(NXT / 50 - nxt) / np.linalg.norm(nxt)
    d, info = tornado_localized_perturbation(m, y, 1e-6)
    D, INFO = tornado_localized_perturbation(M, Y, 1e-6, 100)
    report.seedScalingError = np.linalg.norm(D / 50 - d) / np.linalg.norm(d)
    report.smallSeed = info
    report.fullSeed = INFO
    assert max(report.rhsScalingError, report.stepScalingError, report.seedScalingError) < 1e-11
    return _report(report, "Full-scale units, stepping and seed-scaling checks passed.")


def check_tornado_carleman_lift():
    """Polynomial-coefficient verification of the dense discrete lift (degrees 2 and 3)."""
    from .carleman import tornado_carleman_map_step

    rng = np.random.default_rng(7)
    n = 2
    d = 0.1 * rng.standard_normal(n)
    B = 0.8 * np.eye(n) + 0.1 * rng.standard_normal((n, n))
    Q = 0.1 * rng.standard_normal((n, n * n))
    x = rng.standard_normal(n)
    M = np.outer(x, x)
    T = np.reshape(np.kron(x, np.kron(x, x)), (n, n, n), order="F")
    a, mm, t = tornado_carleman_map_step(d, B, Q, x, M, T, 3)
    # Independent Vandermonde fit of the exact cube polynomial (degree <= 6).
    s = np.arange(-3, 4) / 3
    Y = np.zeros((7, n**3))
    Y2 = np.zeros((7, n**2))
    for j in range(7):
        z = s[j] * x
        y = d + B @ z + Q @ np.kron(z, z)
        Y[j] = np.kron(y, np.kron(y, y))
        Y2[j] = np.kron(y, y)
    V = s[:, None] ** np.arange(7)
    coeff = np.linalg.solve(V, Y)
    coeff2 = np.linalg.solve(V, Y2)
    report = SimpleNamespace(
        cubeCoefficientError=np.linalg.norm(t.ravel(order="F") - coeff[:4].sum(axis=0)),
        squareCoefficientError=np.linalg.norm(mm.ravel(order="F") - coeff2[:4].sum(axis=0)),
        firstLevelError=np.linalg.norm(a - (d + B @ x + Q @ np.kron(x, x))),
    )
    assert max(vars(report).values()) < 1e-11
    _, m2, _ = tornado_carleman_map_step(d, B, Q, x, M, None, 2)
    report.order2CoefficientError = np.linalg.norm(m2.ravel(order="F") - coeff2[:3].sum(axis=0))
    assert report.order2CoefficientError < 1e-11
    return _report(report, "Discrete Carleman lift coefficient checks passed.")


def check_tornado_carleman_factors():
    """Matrix-free branch actions and factored moments against an independent dense lift."""
    from .carleman import (
        tornado_carleman_factor_step,
        tornado_carleman_map_step,
        tornado_carleman_physical_action,
        tornado_carleman_physical_context,
    )

    c = _udf_small()
    m = tornado_build(c)
    red = tornado_reduction(m)
    y0 = red.lift.copy()
    z, r = np.meshgrid(m.z, m.r, indexing="ij")
    y0[m.nq :] = (0.3 * r / c.R * np.sin(np.pi * z / c.H)).ravel(order="F")
    ctx = tornado_carleman_physical_context(m, y0)
    x = 0.01 * np.random.default_rng(9).standard_normal(m.ny)
    Jx = tornado_carleman_physical_action(ctx, x, "linear")
    Qx = tornado_carleman_physical_action(ctx, x, "quadratic")
    H, b, _ = tornado_operator(m, y0 + x, ctx.branch)
    report = SimpleNamespace(
        polynomialActionError=np.linalg.norm(H @ (y0 + x) + b - ctx.f0 - Jx - Qx) / np.linalg.norm(H @ (y0 + x) + b)
    )
    assert report.polynomialActionError < 1e-11
    # Build dense physical B, Q independently from polynomial operator evaluations.
    n = m.ny
    B = np.zeros((n, n))
    Q = np.zeros((n, n * n))
    H0, b0, _ = tornado_operator(m, y0, ctx.branch)
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1
        Hi, bi, _ = tornado_operator(m, y0 + e, ctx.branch)
        Hi = Hi - H0
        bi = bi - b0
        B[:, i] = tornado_homogeneous_projection(m, e + c.dt * (H0 @ e + Hi @ y0 + bi))
        Q[:, i * n : (i + 1) * n] = c.dt * tornado_homogeneous_projection(m, Hi.toarray())
    a = np.zeros(n)
    M = np.zeros((n, n))
    af = a.copy()
    S = None
    weights = None
    for _ in range(10):
        a, M, _ = tornado_carleman_map_step(ctx.d, B, Q, a, M, None, 2)
        af, S, weights = tornado_carleman_factor_step(ctx, af, S, weights, 2)
    report.denseFirstMomentError = np.linalg.norm(a - af) / max(np.linalg.norm(a), np.finfo(float).eps)
    report.denseSecondMomentError = np.linalg.norm(M - S @ np.diag(weights) @ S.T) / max(
        np.linalg.norm(M), np.finfo(float).eps
    )
    report.factorColumns = S.shape[1]
    assert report.denseFirstMomentError < 1e-9 and report.denseSecondMomentError < 1e-9
    return _report(report, "Full-coordinate factored Carleman checks passed.")


def check_tornado_carleman_blocks():
    """Sparse increment-sampling block actions against the original column-by-column actions."""
    from .carleman import (
        tornado_carleman_factor_step,
        tornado_carleman_physical_action,
        tornado_carleman_physical_context,
    )
    from .marching import tornado_increment_sampling

    report = SimpleNamespace()
    for label, graded in (("uniform", False), ("graded", True)):
        m = tornado_build(_udf_small(graded))
        y, _ = tornado_project(m, np.zeros(m.ny))
        y[m.nq :] = 0.3 * np.sin(np.arange(1, m.np + 1) / m.np * np.pi)
        old = tornado_carleman_physical_context(m, y)
        mb = SimpleNamespace(**vars(m))
        mb.incrementSamples = tornado_increment_sampling(m)
        ctx = SimpleNamespace(**vars(old))
        ctx.m = mb
        X = 0.01 * np.random.default_rng(91).standard_normal((m.ny, 7))
        errors = np.zeros(3)
        for k, mode in enumerate(("linear", "quadratic")):
            a = tornado_carleman_physical_action(old, X, mode)
            b = tornado_carleman_physical_action(ctx, X, mode)
            errors[k] = np.linalg.norm(a - b) / np.linalg.norm(a)
        a = np.zeros(m.ny)
        b = a.copy()
        S = T = w = v = None
        for _ in range(20):
            a, S, w = tornado_carleman_factor_step(old, a, S, w, 2)
            b, T, v = tornado_carleman_factor_step(ctx, b, T, v, 2)
        errors[2] = np.linalg.norm(a - b) / np.linalg.norm(a)
        assert errors.max() < 1e-11
        setattr(report, label, errors)
    return _report(report, "Block Carleman actions match the column implementation.")


def check_tornado_perturbation_growth(studyFile=None):
    """Local linear gain of the frozen-branch Jacobian on the coarse Carleman-test state (not a turbulence test)."""
    import os

    from .io import loadmat_struct, write_table

    studyFile = studyFile or os.path.join(OUTPUT_DIR, "carleman_spinup_10s", "carleman_study.mat")
    study = loadmat_struct(studyFile, "study")
    c = study.config
    y0 = np.asarray(study.initialVelocity, float)
    m = tornado_build(c)
    red = tornado_reduction(m)
    n = red.n
    V = red.Uref * (red.Z / red.sy[:, None])
    R = (red.Z.T * red.sy[None, :]) / red.Uref
    s = tornado_transport_samples(m, y0)
    branch = {k: SimpleNamespace(u=s[k].u >= 0, v=s[k].v >= 0) for k in KINDS}
    H, b, _ = tornado_operator(m, y0, branch)
    J = np.zeros((n, n))
    for i in range(n):
        Hi, bi, _ = tornado_operator(m, y0 + V[:, i], branch)
        J[:, i] = R @ (H @ V[:, i] + (Hi - H) @ y0 + bi - b)
    horizon = 1.0
    steps = int(round(horizon / c.dt))
    B = np.eye(n) + c.dt * J
    _, S, Wt = np.linalg.svd(np.linalg.matrix_power(B, steps))
    direction = Wt[0]
    report = SimpleNamespace(
        spatialDimension=n,
        baseTime=float(study.centerTime),
        horizon=horizon,
        maximumRealJacobianEigenvalue=np.max(np.linalg.eigvals(J).real),
        linearAmplitudeGain=S[0],
        linearEnergyGain=S[0] ** 2,
        eulerSpectralRadius=np.max(np.abs(np.linalg.eigvals(B))),
        continuousTimeAmplitudeGain=np.linalg.norm(expm(horizon * J), 2),
        normalityResidual=np.linalg.norm(J.T @ J - J @ J.T) / np.linalg.norm(J) ** 2,
    )
    baseNorm = np.linalg.norm(red.sy * y0) / red.Uref
    rows = {
        k: []
        for k in (
            "InitialRelativePerturbation",
            "NonlinearAmplitudeGain",
            "FixedJacobianAmplitudeGain",
            "RelativeResponseDifference",
        )
    }
    for epsilon in (1e-6, 1e-4, 1e-2):
        da = epsilon * baseNorm * direction
        base = y0.copy()
        pert = y0 + V @ da
        delta = da.copy()
        for _ in range(steps):
            base = tornado_project(m, base + c.dt * tornado_marching_rhs(m, base)[0])[0]
            pert = tornado_project(m, pert + c.dt * tornado_marching_rhs(m, pert)[0])[0]
            delta = B @ delta
        actual = R @ (pert - base)
        for key, val in zip(
            rows,
            [
                epsilon,
                np.linalg.norm(actual) / np.linalg.norm(da),
                np.linalg.norm(delta) / np.linalg.norm(da),
                np.linalg.norm(actual - delta) / max(np.linalg.norm(actual), np.finfo(float).eps),
            ],
        ):
            rows[key].append(val)
    report.experiments = rows
    outputDir = os.path.join(OUTPUT_DIR, "perturbation_literature_check")
    os.makedirs(outputDir, exist_ok=True)
    write_table(os.path.join(outputDir, "perturbation_gain.csv"), rows)
    return _report(report, "Perturbation-gain diagnostics written.")
