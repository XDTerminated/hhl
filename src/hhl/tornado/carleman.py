"""Discrete-time Carleman linearization of the upwind Navier-Stokes step.

Around a centre state y0 the upwind direction ("branch") is frozen, which makes
one projected Euler step an exact quadratic map of the increment a=y-y0:

    a' = d + P(a + dt*J a) + dt*P(F2(a, a))

(P is the homogeneous pressure projection). Degree-2 Carleman propagates the
first moment a and the second moment M=E[a a'] in factored form S*diag(w)*S',
with no rank truncation. Restarted runs re-centre on their own predicted state.

Ports of tornado_carleman_physical_context.m, tornado_carleman_physical_action.m,
tornado_carleman_block_action.m, tornado_carleman_factor_step.m,
tornado_carleman_map_step.m, run_tornado_carleman_test.m,
run_tornado_restarted_carleman.m, run_tornado_carleman_continuation.m,
run_tornado_fine_carleman.m and summarize_tornado_fine_carleman.m.
"""

import os
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from .build import tornado_build
from .config import OUTPUT_DIR, tornado_config
from .core import (
    KINDS,
    _split,
    tornado_error,
    tornado_homogeneous_projection,
    tornado_marching_rhs,
    tornado_operator,
    tornado_project,
    tornado_transport_samples,
)
from .io import load_results, loadmat_struct, savemat_struct, write_table
from .marching import _existing_run, _finish, _restore, _save_partial

EPS = np.finfo(float).eps
F = lambda a, shape: np.reshape(a, shape, order="F")  # MATLAB reshape


def tornado_carleman_physical_context(m, y0):
    """Matrix-free branch Jacobian/quadratic actions about the centre y0."""
    ctx = SimpleNamespace(
        m=m,
        y0=y0,
        base=tornado_transport_samples(m, y0),
        zero=tornado_transport_samples(m, np.zeros(m.ny)),
        branch={},
        ops={},
    )
    for kind, value in zip(KINDS, _split(m, y0)):
        o = getattr(m, "op" + kind)
        a = ctx.base[kind]
        mask = SimpleNamespace(u=a.u >= 0, v=a.v >= 0)
        ctx.branch[kind] = mask
        Z = sp.diags(mask.u.astype(float)) @ o.zm + sp.diags((~mask.u).astype(float)) @ o.zp
        R = sp.diags(mask.v.astype(float)) @ o.rm + sp.diags((~mask.v).astype(float)) @ o.rp
        az = mask.u * o.bzm + (~mask.u) * o.bzp
        ar = mask.v * o.brm + (~mask.v) * o.brp
        ctx.ops[kind] = SimpleNamespace(Z=Z.tocsr(), R=R.tocsr(), baseDz=Z @ value + az, baseDr=R @ value + ar)
    ctx.w0 = y0[m.nq :]
    ctx.wFace0 = m.wToV @ ctx.w0
    # At the centre the selected branch equals the original upwind predictor.
    # Direct stencil actions avoid assembling a full H at every restart.
    ctx.f0, _, _ = tornado_marching_rhs(m, y0)
    ctx.d = tornado_project(m, y0 + m.c.dt * ctx.f0)[0] - y0
    return ctx


def _combine(ctx, values, du, dv, vr, mode):
    """Shared assembly of J*X (mode 'linear') or F2(X,X) (mode 'quadratic'), column-wise."""
    m = ctx.m
    out = []
    for kind, x, a, b in zip(KINDS, values, du, dv):
        o = getattr(m, "op" + kind)
        op = ctx.ops[kind]
        base = ctx.base[kind]
        dz = op.Z @ x
        dr = op.R @ x
        if mode == "linear":
            out.append(
                -base.u[:, None] * dz
                - a * op.baseDz[:, None]
                - base.v[:, None] * dr
                - b * op.baseDr[:, None]
                + m.c.nu * (o.lap @ x)
            )
        else:
            out.append(-a * dz - b * dr)
    w = values[2]
    wf = m.wToV @ w
    rad = m.opW.rad[:, None]
    if mode == "linear":
        out[1] = out[1] + 2 * ctx.wFace0[:, None] * wf / m.rV[:, None]
        out[2] = out[2] - (ctx.base["W"].v[:, None] * w + vr * ctx.w0[:, None]) / rad
    else:
        out[1] = out[1] + wf**2 / m.rV[:, None]
        out[2] = out[2] - vr * w / rad
    return np.vstack(out)


def tornado_carleman_physical_action(ctx, X, mode):
    """J*X or the diagonal quadratic F2(x,x), all spatial coordinates retained.

    Uses the sparse increment-sampling maps when the model carries them
    (tornado_carleman_block_action); otherwise samples each column directly.
    """
    m = ctx.m
    vector = X.ndim == 1
    X = X.reshape(m.ny, -1)
    values = _split(m, X)
    if getattr(m, "incrementSamples", None) is not None:
        S = m.incrementSamples
        du = [S[k].u @ X for k in KINDS]
        dv = [S[k].v @ X for k in KINDS]
        vr = dv[2]
    else:
        du = [np.zeros((getattr(m, "op" + k).rows.size, X.shape[1])) for k in KINDS]
        dv = [d.copy() for d in du]
        for j in range(X.shape[1]):
            s = tornado_transport_samples(m, X[:, j])
            for k, kind in enumerate(KINDS):
                du[k][:, j] = s[kind].u - ctx.zero[kind].u
                dv[k][:, j] = s[kind].v - ctx.zero[kind].v
        vr = dv[2]
    Y = _combine(ctx, values, du, dv, vr, mode)
    return Y[:, 0] if vector else Y


def tornado_carleman_factor_step(ctx, a, S, weights, order):
    """Exact degree-2 discrete lift in factored moments, M=S*diag(weights)*S'.

    No rank truncation or spatial mode selection is used. S and weights are
    None (or empty) at the start of a window.
    """
    m = ctx.m
    dt = m.c.dt
    act = lambda X, mode: tornado_carleman_physical_action(ctx, X, mode)
    u = tornado_homogeneous_projection(m, a + dt * act(a, "linear"))
    empty = S is None or S.shape[1] == 0
    q = np.zeros_like(a)
    if order == 2 and not empty:
        q = dt * tornado_homogeneous_projection(m, act(S, "quadratic") @ weights)
    aNew = ctx.d + u + q
    if order == 1:
        return aNew, None, None
    BS = np.zeros((m.ny, 0)) if empty else tornado_homogeneous_projection(m, S + dt * act(S, "linear"))
    # d*d' + d*(u+q)' + (u+q)*d' has a fixed rank-two signed factorization.
    L, E = np.linalg.eigh(np.array([[1.0, 1.0], [1.0, 0.0]]))
    Snew = np.hstack([BS, np.column_stack([ctx.d, u + q]) @ E])
    weightsNew = np.concatenate([np.zeros(0) if empty else weights, L])
    return aNew, Snew, weightsNew


def tornado_carleman_map_step(d, B, Q, a, M, T, order):
    """Degree<=3 truncation of the discrete quadratic map a'=d+B*a+Q*(a kron a).

    Constant, affine and quadratic terms of the DISCRETE Euler map are lifted.
    M is the dense second moment, T the dense third moment (n x n x n).
    """
    n = a.size
    u = B @ a
    q = Q @ F(M, -1) if order >= 2 else np.zeros(n)
    aNew = d + u + q
    if order == 1:
        return aNew, None, None
    C = np.zeros((n, n))
    if order >= 3:
        C = B @ F(T, (n, n * n)) @ Q.T
    pair = B @ M @ B.T + C + C.T
    Mnew = np.outer(d, d) + np.outer(u, d) + np.outer(d, u) + np.outer(q, d) + np.outer(d, q) + pair
    if order < 3:
        return aNew, Mnew, None
    # Terms of total input degree <=3 in the tensor cube of the quadratic map.
    W = F(B @ F(T, (n, n * n)), (n, n, n))
    W = np.transpose(F(B @ F(np.transpose(W, (1, 0, 2)), (n, n * n)), (n, n, n)), (1, 0, 2))
    W = np.transpose(F(B @ F(np.transpose(W, (2, 0, 1)), (n, n * n)), (n, n, n)), (1, 2, 0))
    c1 = d.reshape(n, 1, 1)
    c2 = d.reshape(1, n, 1)
    c3 = d.reshape(1, 1, n)
    v = u + q
    Tnew = (
        W
        + c1 * c2 * c3
        + v.reshape(n, 1, 1) * c2 * c3
        + c1 * v.reshape(1, n, 1) * c3
        + c1 * c2 * v.reshape(1, 1, n)
        + pair.reshape(n, n, 1) * c3
        + pair.reshape(n, 1, n) * c2
        + pair.reshape(1, n, n) * c1
    )
    return aNew, Mnew, Tnew


def _sign_violations(m, ctx_branch, y):
    """Count transport velocities whose sign disagrees with the frozen upwind branch."""
    sample = tornado_transport_samples(m, y)
    count = 0
    speed = 0.0
    for kind in KINDS:
        for comp in ("u", "v"):
            v = getattr(sample[kind], comp)
            mask = getattr(ctx_branch[kind], comp)
            bad = v * (2 * mask - 1) < -1e-10
            count += int(np.count_nonzero(bad))
            if np.any(bad):
                speed = max(speed, float(np.max(np.abs(v[bad]))))
    return count, speed


def run_tornado_carleman_continuation(
    m, y0, startTime, endTime, window, perturbed, options=None, reference=None, quiet=False
):
    """Restarted order-2 Carleman: own-state re-centring every `window` seconds."""
    options = SimpleNamespace(**vars(options)) if options is not None else SimpleNamespace()
    options.snapshotSeconds = getattr(options, "snapshotSeconds", 1.0)
    options.progressSeconds = getattr(options, "progressSeconds", 10.0)
    options.outputFile = getattr(options, "outputFile", "")
    dt = m.c.dt
    nw = int(round(window / dt))
    steps = int(round((endTime - startTime) / dt))
    assert abs(nw * dt - window) < 1e-10 and steps % nw == 0
    assert round(startTime / dt) % nw == 0, "Continuation must be on a completed window."
    stride = int(round(options.snapshotSeconds / dt))
    saved = np.arange(0, steps + 1, stride)
    assert saved[-1] == steps and stride % nw == 0, "Snapshots must fall on completed windows."
    done, partial = _existing_run(
        options.outputFile, y0, startTime=startTime, endTime=endTime, windowSeconds=window, dt=dt
    )
    if done is not None:
        if not quiet:
            print(f"Already complete: {os.path.normpath(options.outputFile)}", flush=True)
        return done
    cfg = SimpleNamespace(**vars(m.c))
    cfg.T = endTime
    run = SimpleNamespace(
        config=cfg, startTime=startTime, endTime=endTime, windowSeconds=window, perturbed=bool(perturbed), order=2
    )
    run.t = startTime + saved * dt
    run.snapshotSteps = np.round(run.t / dt).astype(int)
    run.snapshots = np.zeros((m.ny, saved.size))
    run.snapshots[:, 0] = y0
    run.spatialTruncation = False
    run.momentRankTruncation = False
    run.referenceUsedForRefresh = False
    run.snapshotError = np.full(saved.size, np.nan)
    run.maximumRateDt = 0.0
    run.referenceErrorEvaluated = reference is not None and not perturbed
    run.maxBranchViolationCount = 0
    run.maxBranchViolationSpeed = 0.0
    run.initialVelocity = y0
    run.status = "running"
    timer = time.perf_counter()
    y = y0.copy()

    def record(j):
        run.snapshots[:, j] = y
        if not perturbed and reference is not None:
            idx = int(np.argmin(np.abs(reference.t - run.t[j])))
            assert abs(reference.t[idx] - run.t[j]) < 1e-8
            run.snapshotError[j] = tornado_error(m, y, reference.snapshots[:, idx])

    record(0)
    start = 0
    lastSave = timer
    if partial is not None:
        j = _restore(
            run,
            partial,
            ["snapshots", "snapshotError"],
            ["maximumRateDt", "maxBranchViolationCount", "maxBranchViolationSpeed"],
        )
        y = run.snapshots[:, j].copy()
        start = int(saved[j])
        print(f"Resuming {os.path.basename(options.outputFile)} from t={run.t[j]:g} s", flush=True)
    for k in range(start + 1, steps + 1):
        if (k - 1) % nw == 0:
            center = y
            ctx = tornado_carleman_physical_context(m, center)
            a = np.zeros(m.ny)
            S = None
            weights = None
        a, S, weights = tornado_carleman_factor_step(ctx, a, S, weights, 2)
        y = center + a
        assert np.all(np.isfinite(y)), "Nonfinite restarted Carleman state."
        if k % nw == 0:
            _, rate, _ = tornado_marching_rhs(m, y)
            rateDt = dt * rate.rate
            run.maximumRateDt = max(run.maximumRateDt, rateDt)
            assert rateDt < m.c.cflLimit, "Carleman explicit-rate safeguard exceeded."
            count, speed = _sign_violations(m, ctx.branch, y)
            run.maxBranchViolationCount = max(run.maxBranchViolationCount, count)
            run.maxBranchViolationSpeed = max(run.maxBranchViolationSpeed, speed)
        if k % stride == 0:
            record(k // stride)
            lastSave = _save_partial(run, options.outputFile, k // stride, saved.size, lastSave)
        if k % int(round(options.progressSeconds / dt)) == 0:
            if options.outputFile:
                savemat_struct(
                    options.outputFile + ".checkpoint.mat",
                    checkpoint=SimpleNamespace(
                        config=m.c, time=startTime + k * dt, windowSeconds=window, perturbed=bool(perturbed), y=y
                    ),
                )
            if not quiet:
                print(
                    f"Extended Carleman window={window:g} perturbed={int(perturbed)}: t={startTime + k * dt:g} / "
                    f"{endTime:g} s, elapsed {time.perf_counter() - timer:.1f} s.",
                    flush=True,
                )
    run.final = y
    run.status = "complete"
    run.seconds = time.perf_counter() - timer
    run.maxFactorColumns = 2 * nw
    _finish(run, options.outputFile)
    return run


def run_tornado_restarted_carleman(m, setup, reference, outputDir):
    """Own-state order-2 lifts reset by windows, 200 -> 210 s (0.05 s, 0.10 s, perturbed 0.05 s)."""
    studies = []
    from .perturbation import load_run

    for window, amplitude in ((0.05, 0), (0.1, 0), (0.05, 1)):
        name = f"restarted_carleman_window{round(1000 * window):03d}ms_perturbed{int(bool(amplitude))}.mat"
        if os.path.isfile(os.path.join(outputDir, name)):
            studies.append(load_run(outputDir, name))
            print(f"Already complete: {name}", flush=True)
            continue
        y0 = setup.initialVelocity + amplitude * setup.initialPerturbation
        run = run_tornado_carleman_continuation(
            m,
            y0,
            200,
            210,
            window,
            bool(amplitude),
            SimpleNamespace(snapshotSeconds=1.0, progressSeconds=1.0),
            None if amplitude else reference,
        )
        run.N = np.nan
        run.snapshotError = np.nan_to_num(run.snapshotError)
        savemat_struct(os.path.join(outputDir, name), run=run)
        studies.append(run)
        print(f"Saved {name}", flush=True)
    return studies


def _branch_from_state(m, y):
    s = tornado_transport_samples(m, y)
    return {k: SimpleNamespace(u=s[k].u >= 0, v=s[k].v >= 0) for k in KINDS}


def run_tornado_carleman_test(opts=None):
    """Exact coarse spatial reduction, dense local discrete lift of orders 1..3 (11x8 grid)."""
    from .conditioning import tornado_reduction
    from .run import run_tornado_trial

    opts = SimpleNamespace(**vars(opts)) if opts is not None else SimpleNamespace()
    opts.horizon = getattr(opts, "horizon", 1.0)
    opts.orders = list(getattr(opts, "orders", [1, 2, 3]))
    opts.centerTime = getattr(opts, "centerTime", 200.0)
    opts.outputDir = getattr(opts, "outputDir", os.path.join(OUTPUT_DIR, "carleman_test"))
    os.makedirs(opts.outputDir, exist_ok=True)
    c = tornado_config()
    c.Nz = 11
    c.Nr = 8
    c.inletProfile = "udf"
    c.groundBC = "no-slip"
    c.dt = 0.005
    c.T = 200.0
    c.frozenSteps = [1]
    c.checkAllAtOnce = False
    c.marchingPredictor = "matrix-free"
    c.snapshotEvery = 2000
    c.progressEvery = 0
    c.makePlots = False
    c.outputDir = os.path.join(opts.outputDir, "coarse_reference")
    source = run_tornado_trial(c)
    m = tornado_build(c)
    red = tornado_reduction(m)
    times = source.reference.snapshotSteps * c.dt
    index = int(np.argmin(np.abs(times - opts.centerTime)))
    assert abs(times[index] - opts.centerTime) < 1e-8
    y0 = source.reference.snapshots[:, index]
    n = red.n
    V = red.Uref * (red.Z / red.sy[:, None])
    R = (red.Z.T * red.sy[None, :]) / red.Uref
    branch = _branch_from_state(m, y0)
    H0, b0, _ = tornado_operator(m, y0, branch)
    g = R @ (H0 @ y0 + b0)
    J = np.zeros((n, n))
    F2 = np.zeros((n, n * n))
    for i in range(n):
        Hi, bi, _ = tornado_operator(m, y0 + V[:, i], branch)
        Hi = Hi - H0
        bi = bi - b0
        J[:, i] = R @ (H0 @ V[:, i] + Hi @ y0 + bi)
        F2[:, i * n : (i + 1) * n] = R @ (Hi @ V)
    # Polynomial identity is checked against independently evaluated branch RHS.
    rng = np.random.default_rng(4)
    errors = np.zeros(3)
    for j in range(3):
        a = rng.standard_normal(n)
        a *= 0.01 * np.linalg.norm(y0) / np.linalg.norm(V @ a)
        y = y0 + V @ a
        H, b, _ = tornado_operator(m, y, branch)
        direct = R @ (H @ y + b)
        approx = g + J @ a + F2 @ np.kron(a, a)
        errors[j] = np.linalg.norm(approx - direct) / max(np.linalg.norm(direct), EPS)
    assert errors.max() < 1e-10
    steps = int(round(opts.horizon / c.dt))
    assert abs(steps * c.dt - opts.horizon) < 1e-10
    d = c.dt * g
    B = np.eye(n) + c.dt * J
    Q = c.dt * F2
    orders = opts.orders
    A = [np.zeros(n) for _ in orders]
    M = [np.zeros((n, n)) if p >= 2 else None for p in orders]
    T = [np.zeros((n, n, n)) if p >= 3 else None for p in orders]
    ref = y0.copy()
    aBranch = np.zeros(n)
    cols = [
        "ElapsedTime_s",
        "CarlemanOrder",
        "ErrorAgainstUpwindNS",
        "ErrorAgainstBranchModel",
        "BranchModelError",
        "SignViolationCount",
        "MaximumViolatingSpeed_mps",
    ]
    rows = {k: [] for k in cols}
    previousY = [None] * len(orders)
    print(f"Carleman test: full coarse reduced dimension {n}; {steps} steps.", flush=True)
    for step in range(1, steps + 1):
        rhs, _, _ = tornado_marching_rhs(m, ref)
        ref, referenceImpulse = tornado_project(m, ref + c.dt * rhs)
        aBranch = d + B @ aBranch + Q @ np.kron(aBranch, aBranch)
        violations, magnitude = _sign_violations(m, branch, ref)
        branchState = y0 + V @ aBranch
        branchError = tornado_error(m, branchState, ref)
        for j, p in enumerate(orders):
            if step == steps:
                previousY[j] = y0 + V @ A[j]
            A[j], M[j], T[j] = tornado_carleman_map_step(d, B, Q, A[j], M[j], T[j], p)
            y = y0 + V @ A[j]
            for key, val in zip(
                cols,
                [
                    step * c.dt,
                    p,
                    tornado_error(m, y, ref),
                    tornado_error(m, y, branchState),
                    branchError,
                    violations,
                    magnitude,
                ],
            ):
                rows[key].append(val)
        if step % max(20, round(steps / 10)) == 0:
            print(f"Carleman window {step * c.dt:.3g} / {opts.horizon:.3g} s", flush=True)
    study = SimpleNamespace(
        history=SimpleNamespace(**{k: np.array(v) for k, v in rows.items()}),
        config=c,
        options=opts,
        centerTime=opts.centerTime,
        spatialDimension=n,
        polynomialIdentityErrors=errors,
        fullSpatialBasis=True,
        liftDimensions=[int(sum(n ** np.arange(p + 1))) for p in orders],
        lastStates=A,
        initialVelocity=y0,
        velocityBasis=V,
        branch=branch,
    )
    study.finalCarleman = np.column_stack([y0 + V @ a for a in A])
    study.finalReference = ref
    study.finalBranch = branchState
    study.referencePressure = c.rho * referenceImpulse / c.dt
    study.carlemanPressures = np.zeros((m.np, len(orders)))
    study.pressureErrors = np.zeros(len(orders))
    for j in range(len(orders)):
        rhs, _, _ = tornado_marching_rhs(m, previousY[j])
        _, impulse = tornado_project(m, previousY[j] + c.dt * rhs)
        study.carlemanPressures[:, j] = c.rho * impulse / c.dt
        study.pressureErrors[j] = np.linalg.norm(
            study.carlemanPressures[:, j] - study.referencePressure
        ) / np.linalg.norm(study.referencePressure)
    write_table(os.path.join(opts.outputDir, "carleman_history.csv"), rows)
    savemat_struct(
        os.path.join(opts.outputDir, "carleman_study.mat"),
        study=SimpleNamespace(**{k: v for k, v in vars(study).items() if k != "branch"}),
    )
    from .figures import plot_carleman_comparison

    plot_carleman_comparison(study, opts.outputDir)
    last = np.array(rows["ElapsedTime_s"]) == opts.horizon
    for k in np.flatnonzero(last):
        print(
            f"  order {rows['CarlemanOrder'][k]}: error vs upwind NS {rows['ErrorAgainstUpwindNS'][k]:.4e}, "
            f"vs branch {rows['ErrorAgainstBranchModel'][k]:.4e}"
        )
    print("Final pressure relative errors by order: " + " ".join(f"{e:.6g}" for e in study.pressureErrors))
    return study


def run_tornado_fine_carleman(inputFile, opts=None):
    """Full-grid orders 1, 2 using exact signed moment factors, from a saved state."""
    opts = SimpleNamespace(**vars(opts)) if opts is not None else SimpleNamespace()
    opts.horizon = getattr(opts, "horizon", 0.5)
    opts.centerTime = getattr(opts, "centerTime", 200.0)
    opts.outputDir = getattr(opts, "outputDir", os.path.join(os.path.dirname(inputFile), "carleman_fine"))
    opts.maxFactorBytes = getattr(opts, "maxFactorBytes", 2 * 1024**3)
    assert opts.horizon > 0, "Use a positive test interval."
    os.makedirs(opts.outputDir, exist_ok=True)
    import scipy.io

    names = scipy.io.whosmat(inputFile)
    if any(nm == "results" for nm, _, _ in names):
        source = load_results(inputFile)
        c = source.config
        times = source.reference.snapshotSteps * c.dt
        index = int(np.argmin(np.abs(times - opts.centerTime)))
        assert abs(times[index] - opts.centerTime) < 1e-8
        y0 = source.reference.snapshots[:, index]
        originalSource = inputFile
    else:
        seed = loadmat_struct(inputFile, "study")
        c = seed.config
        assert seed.options.centerTime == opts.centerTime, "Saved initial state is at a different time."
        y0 = np.asarray(seed.initialVelocity, dtype=float)
        originalSource = seed.sourceFile
    print(f"Building full-grid Carleman context: {c.Nz} x {c.Nr} cells.", flush=True)
    m = tornado_build(c)
    ctx = tornado_carleman_physical_context(m, y0)
    steps = int(round(opts.horizon / c.dt))
    assert abs(steps * c.dt - opts.horizon) < 1e-10
    assert 8 * m.ny * (2 * steps) <= opts.maxFactorBytes, (
        "Moment factors exceed maxFactorBytes. Reduce horizon or set an explicit larger budget."
    )
    # Independent polynomial map check with a homogeneous random increment.
    rng = np.random.default_rng(5)
    x = tornado_homogeneous_projection(m, rng.standard_normal(m.ny))
    x *= 0.001 * np.linalg.norm(y0) / np.linalg.norm(x)
    H, b, _ = tornado_operator(m, y0 + x, ctx.branch)
    expected = tornado_project(m, y0 + x + c.dt * (H @ (y0 + x) + b))[0] - y0
    act = lambda X, mode: tornado_carleman_physical_action(ctx, X, mode)
    actual = (
        ctx.d
        + tornado_homogeneous_projection(m, x + c.dt * act(x, "linear"))
        + c.dt * tornado_homogeneous_projection(m, act(x, "quadratic"))
    )
    study = SimpleNamespace(polynomialMapError=np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), EPS))
    assert study.polynomialMapError < 1e-9
    ref = y0.copy()
    branchIncrement = np.zeros(m.ny)
    a1 = branchIncrement.copy()
    a2 = a1.copy()
    S = None
    weights = None
    clock = time.perf_counter()
    cols = [
        "ElapsedTime_s",
        "Order1ErrorNS",
        "Order2ErrorNS",
        "Order1ErrorBranch",
        "Order2ErrorBranch",
        "BranchErrorNS",
        "SignViolationCount",
        "MaximumViolatingSpeed_mps",
        "MomentFactorColumns",
    ]
    rows = {k: [] for k in cols}
    for step in range(1, steps + 1):
        previous1 = y0 + a1
        previous2 = y0 + a2
        rhs, rate, _ = tornado_marching_rhs(m, ref)
        assert c.dt * rate.rate < c.cflLimit, "Reference explicit-rate safeguard exceeded."
        ref, referenceImpulse = tornado_project(m, ref + c.dt * rhs)
        branchIncrement = (
            ctx.d
            + tornado_homogeneous_projection(m, branchIncrement + c.dt * act(branchIncrement, "linear"))
            + c.dt * tornado_homogeneous_projection(m, act(branchIncrement, "quadratic"))
        )
        a1, _, _ = tornado_carleman_factor_step(ctx, a1, None, None, 1)
        a2, S, weights = tornado_carleman_factor_step(ctx, a2, S, weights, 2)
        branchState = y0 + branchIncrement
        count, speed = _sign_violations(m, ctx.branch, ref)
        for key, val in zip(
            cols,
            [
                step * c.dt,
                tornado_error(m, y0 + a1, ref),
                tornado_error(m, y0 + a2, ref),
                tornado_error(m, y0 + a1, branchState),
                tornado_error(m, y0 + a2, branchState),
                tornado_error(m, branchState, ref),
                count,
                speed,
                S.shape[1],
            ],
        ):
            rows[key].append(val)
        if step % max(1, round(steps / 10)) == 0:
            print(
                f"Fine Carleman {c.Nz} x {c.Nr}: {step * c.dt:.3g} / {opts.horizon:.3g} s; {S.shape[1]} factors.",
                flush=True,
            )
    study.history = SimpleNamespace(**{k: np.array(v) for k, v in rows.items()})
    study.config = c
    study.options = opts
    study.sourceFile = inputFile
    study.originalSourceFile = originalSource
    study.fullSpatialCoordinates = m.ny
    study.factorColumns = S.shape[1]
    study.factorStorageBytes = 8 * S.size
    study.equivalentDenseSecondMomentBytes = 8.0 * m.ny**2
    study.additionalSpatialTruncation = False
    study.momentRankTruncation = False
    study.seconds = time.perf_counter() - clock
    study.initialVelocity = y0
    study.finalReference = ref
    study.finalBranch = branchState
    study.finalCarleman = np.column_stack([y0 + a1, y0 + a2])
    study.referencePressure = c.rho * referenceImpulse / c.dt
    study.carlemanPressures = np.zeros((m.np, 2))
    for j, prev in enumerate((previous1, previous2)):
        rhs, _, _ = tornado_marching_rhs(m, prev)
        _, p = tornado_project(m, prev + c.dt * rhs)
        study.carlemanPressures[:, j] = c.rho * p / c.dt
    study.pressureErrors = np.linalg.norm(
        study.carlemanPressures - study.referencePressure[:, None], axis=0
    ) / np.linalg.norm(study.referencePressure)
    write_table(os.path.join(opts.outputDir, "fine_carleman_history.csv"), rows)
    savemat_struct(os.path.join(opts.outputDir, "fine_carleman_study.mat"), study=study)
    print("  " + ", ".join(f"{k}={rows[k][-1]:.6g}" for k in cols))
    print(f"Pressure errors: {study.pressureErrors[0]:.8g} {study.pressureErrors[1]:.8g}")
    return study


def summarize_tornado_fine_carleman(folder):
    """Full-grid errors, memory and fields for the 88x64 and ground-refined 176x128 studies."""
    from .figures import plot_fine_carleman_summary

    names = ["carleman_fine_88x64", "carleman_fine_ground176x128"]
    labels = ["Uniform 88 x 64", "Ground-refined 176 x 128"]
    outputDir = os.path.join(folder, "carleman_fine_comparison")
    os.makedirs(outputDir, exist_ok=True)
    studies = [loadmat_struct(os.path.join(folder, nm, "fine_carleman_study.mat"), "study") for nm in names]
    cols = [
        "Grid",
        "SpatialCoordinates",
        "Horizon_s",
        "Order1VelocityErrorNS_percent",
        "Order2VelocityErrorNS_percent",
        "Order2VelocityErrorBranch_percent",
        "BranchErrorNS_percent",
        "SignViolationCount",
        "MomentFactorColumns",
        "FactorStorage_MiB",
        "EquivalentDenseMoment_GiB",
        "Order2PressureError_percent",
        "PolynomialMapError",
        "RunSeconds",
    ]
    rows = {k: [] for k in cols}
    for label, s in zip(labels, studies):
        h = s.history
        for key, val in zip(
            cols,
            [
                label,
                s.fullSpatialCoordinates,
                s.options.horizon,
                100 * h.Order1ErrorNS[-1],
                100 * h.Order2ErrorNS[-1],
                100 * h.Order2ErrorBranch[-1],
                100 * h.BranchErrorNS[-1],
                h.SignViolationCount[-1],
                s.factorColumns,
                s.factorStorageBytes / 1024**2,
                s.equivalentDenseSecondMomentBytes / 1024**3,
                100 * np.atleast_1d(s.pressureErrors)[1],
                s.polynomialMapError,
                s.seconds,
            ],
        ):
            rows[key].append(val)
    write_table(os.path.join(outputDir, "fine_carleman_summary.csv"), rows)
    plot_fine_carleman_summary(studies, labels, outputDir)
    savemat_struct(os.path.join(outputDir, "summary.mat"), summary=SimpleNamespace(**rows))
    return rows
