"""Carleman linear systems for the full-scale tornado model, with an HHL solver interface.

Python port of matlab/carleman/ (prepared 1 Dec 2026).
Every MATLAB function there has a same-named Python function here:

    carleman_lift, carleman_model, carleman_problem, carleman_weights,
    make_local_polynomial, decode_carleman_hhl, run_carleman_hhl,
    run_restarted_carleman_hhl, full_grid_carleman_spec,
    full_grid_polynomial_action, build_full_grid_data, build_carleman_examples,
    validate_package, validate_full_grid, test_solver_interface,
    test_restart_interface, start_here (START_HERE.m)

The flow model it uses is matlab/tornado/src, ported in build, core, marching and
carleman.

Index convention: Python problem structs use 0-based solutionIndices and
anchorIndex. load_problem/save_problem convert to and from the 1-based MATLAB
files, so MAT files written here load unchanged in the MATLAB package and
vice versa.

No HHL circuit is implemented or executed here. The solver entry points take
an externally supplied callback and have no classical fallback; the only
direct solves are in the explicitly labelled validation/test functions.
"""

import os
from types import SimpleNamespace

import numpy as np
import scipy.io
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .build import tornado_build
from .carleman import tornado_carleman_physical_action, tornado_carleman_physical_context
from .config import OUTPUT_DIR, REPO_DIR
from .core import (
    KINDS,
    tornado_error,
    tornado_homogeneous_projection,
    tornado_marching_rhs,
    tornado_project,
    tornado_transport_samples,
)
from .io import loadmat_struct, savemat_struct
from .marching import tornado_increment_sampling

CARLEMAN_DATA_DIR = os.path.join(REPO_DIR, "data", "carleman")
CARLEMAN_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "carleman")
TINY = np.finfo(float).tiny
EPS = np.finfo(float).eps
_BIG_FIELDS = ("A", "rhs", "Hscaled", "rhsNormalized", "K", "z0")


def _next_pow2(n):
    """2^nextpow2(n) in MATLAB: the smallest power of two >= n (exact for big ints)."""
    n = int(n)
    return 1 << (n - 1).bit_length()


def _folder(folder):
    return CARLEMAN_DATA_DIR if folder is None else folder


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------


def load_case_data(folder=None):
    """inputs/case_data.mat: saved conventional solution at t=400 s, config and seed."""
    return loadmat_struct(os.path.join(_folder(folder), "inputs", "case_data.mat"), "caseData")


def load_increment_bases(folder=None):
    raw = scipy.io.loadmat(os.path.join(_folder(folder), "inputs", "increment_bases.mat"), simplify_cells=True)["bases"]
    return {int(k[1:]): np.asarray(v, dtype=float).reshape(v.shape[0], -1) for k, v in raw.items()}


def load_polynomial(path):
    p = scipy.io.loadmat(path, simplify_cells=True)["poly"]
    n = int(p["n"])
    return SimpleNamespace(
        d=np.atleast_1d(np.asarray(p["d"], float)),
        B=np.asarray(p["B"], float).reshape(n, n),
        Q=np.asarray(p["Q"], float).reshape(n, n * n),
        n=n,
        dt=float(p["dt"]),
        stateTime=float(p["stateTime"]),
        velocityScale=float(p["velocityScale"]),
        spatialApproximation=bool(p["spatialApproximation"]),
    )


def save_polynomial(path, poly):
    savemat_struct(path, poly=poly)


def load_problem(path):
    """Load an examples/*.mat problem and convert its indices to 0-based."""
    p = loadmat_struct(path, "problem")
    for name in ("A", "Hscaled", "K"):
        setattr(p, name, sp.csr_matrix(getattr(p, name)))
    for name in ("rhs", "rhsNormalized", "z0"):
        setattr(p, name, np.asarray(getattr(p, name)).ravel())
    p.solutionIndices = np.asarray(p.solutionIndices, dtype=np.int64).ravel() - 1
    p.anchorIndex = int(p.anchorIndex) - 1
    for name in ("rawDimension", "hermitianDimension", "systemRegisterQubits", "n", "order", "liftDimension", "steps"):
        setattr(p, name, int(getattr(p, name)))
    p.dt = float(p.dt)
    p.stateTime = float(p.stateTime)
    p.spectralScale = float(p.spectralScale)
    p.rhsNorm = float(p.rhsNorm)
    p.anchorValue = float(p.anchorValue)
    p.spatialApproximation = bool(p.spatialApproximation)
    p.signedSpectrum = bool(p.signedSpectrum)
    return p


def save_problem(path, p):
    """Write a problem in the MATLAB layout (1-based indices)."""
    q = SimpleNamespace(**vars(p))
    q.solutionIndices = (np.asarray(p.solutionIndices) + 1).astype(float)
    q.anchorIndex = float(p.anchorIndex + 1)
    savemat_struct(path, problem=q)


def load_full_grid_ops(folder=None):
    """data/full_grid_polynomial.mat as a namespace with 0-based index arrays."""
    raw = scipy.io.loadmat(os.path.join(_folder(folder), "inputs", "full_grid_polynomial.mat"), simplify_cells=True)[
        "ops"
    ]
    ops = SimpleNamespace(**{k: v for k, v in raw.items() if k not in ("quadratic", "config")})
    for name in ("J", "L", "Cy", "Dy", "mass", "wFaceGlobal"):
        setattr(ops, name, sp.csr_matrix(getattr(ops, name)))
    ops.L = sp.csc_matrix(ops.L)
    for name in ("d", "center", "rV", "rW"):
        setattr(ops, name, np.asarray(getattr(ops, name), float).ravel())
    ops.vIndices = np.asarray(ops.vIndices, np.int64).ravel() - 1
    ops.wIndices = np.asarray(ops.wIndices, np.int64).ravel() - 1
    ops.ny = int(ops.ny)
    ops.dt = float(ops.dt)
    ops.velocityScale = float(ops.velocityScale)
    ops.stateTime = float(ops.stateTime)
    ops.quadratic = {}
    for kind in KINDS:
        q = raw["quadratic"][kind]
        ops.quadratic[kind] = SimpleNamespace(
            Su=sp.csr_matrix(q["Su"]),
            Sv=sp.csr_matrix(q["Sv"]),
            Z=sp.csr_matrix(q["Z"]),
            R=sp.csr_matrix(q["R"]),
            indices=np.asarray(q["indices"], np.int64).ravel() - 1,
        )
    return ops


# ----------------------------------------------------------------------------
# Carleman construction
# ----------------------------------------------------------------------------


def carleman_lift(d, B, Q, order):
    """Discrete map a_next=d+B*a+Q*kron(a,a), truncated by input degree.

    Ordered moments use MATLAB column-major vec(a*a.'). Returns K with z_next=K*z,
    z=[1; a; vec(M)].
    """
    d = np.asarray(d, float).ravel()
    n = d.size
    B = np.asarray(B, float)
    Q = np.asarray(Q, float)
    assert B.shape == (n, n) and Q.shape == (n, n * n)
    assert order in (1, 2)
    dc = d[:, None]
    if order == 1:
        return np.block([[np.ones((1, 1)), np.zeros((1, n))], [dc, B]])
    I = np.eye(n)
    W = np.kron(dc, I) + np.kron(I, dc)
    return np.block(
        [
            [np.ones((1, 1)), np.zeros((1, n + n * n))],
            [dc, B, Q],
            [(dc @ dc.T).reshape(-1, 1, order="F"), np.kron(dc, B) + np.kron(B, dc), np.kron(B, B) + W @ Q],
        ]
    )


_MODEL_CACHE = {"config": None, "model": None}


def _config_key(c):
    return tuple(sorted((k, np.asarray(v).tobytes() if isinstance(v, np.ndarray) else v) for k, v in vars(c).items()))


def carleman_model(config):
    """Reuse unchanged full-grid spatial operators within one Python session."""
    key = _config_key(config)
    if _MODEL_CACHE["model"] is None or _MODEL_CACHE["config"] != key:
        m = tornado_build(config)
        m.incrementSamples = tornado_increment_sampling(m)
        _MODEL_CACHE["model"] = m
        _MODEL_CACHE["config"] = key
    return _MODEL_CACHE["model"]


def carleman_weights(m):
    """Same cylindrical face/cell energy weights as the complete spatial reduction."""
    c = m.c
    face = np.zeros(m.nq)
    for j in range(c.Nr):
        ids = m.U[1 : c.Nz, j]
        assert np.all(ids >= 0)
        face[ids] = m.r[j] * m.zDual[1 : c.Nz] * m.dr
        if m.outlet[j]:
            assert m.U[-1, j] >= 0
            face[m.U[-1, j]] = 0.5 * m.r[j] * m.dzCell[-1] * m.dr
    for j in range(1, c.Nr):
        ids = m.V[:, j]
        assert np.all(ids >= 0)
        face[ids] = m.rf[j] * m.dzCell * m.dr
    w = np.concatenate([face, m.vol]) / c.R**3
    assert np.all(w > 0)
    return w


def make_local_polynomial(m, center, V, velocityScale, stateTime):
    """Full-grid stencils; Galerkin approximation applies only to increment modes V.

    Returns (poly, ctx) with a_next = d + B a + Q vec(a a.'), y = centre + velocityScale*V*a.
    """
    ctx = tornado_carleman_physical_context(m, center)
    w = carleman_weights(m)
    G = V.T @ (w[:, None] * V)
    project = lambda X: np.linalg.solve(G, V.T @ (w * X if X.ndim == 1 else w[:, None] * X))
    P = lambda X: tornado_homogeneous_projection(m, X)
    act = lambda X, mode: tornado_carleman_physical_action(ctx, X, mode)
    n = V.shape[1]
    assert n <= 32
    dt = m.c.dt
    poly = SimpleNamespace()
    poly.d = project(ctx.d) / velocityScale
    poly.B = project(P(V + dt * act(V, "linear")))
    diagonal = act(V, "quadratic")
    poly.Q = np.zeros((n, n * n))
    for j in range(n):
        for i in range(j + 1):
            if i == j:
                raw = diagonal[:, i]
            else:
                raw = 0.5 * (act(V[:, i] + V[:, j], "quadratic") - diagonal[:, i] - diagonal[:, j])
            q = dt * velocityScale * project(P(raw))
            poly.Q[:, i + j * n] = q
            poly.Q[:, j + i * n] = q
    poly.n = n
    poly.dt = dt
    poly.stateTime = stateTime
    poly.velocityScale = velocityScale
    poly.spatialApproximation = True
    return poly, ctx


def carleman_problem(poly, order, steps):
    """Untransformed Carleman space-time system, with signed Hermitian dilation.

    A = I - kron(S, K),  S(i,i-1)=1,   b = [K z0; 0; ...; 0]
    H = [0 A; A' 0], identity-padded to a power of two, scaled by norm(H,1).
    """
    assert steps >= 1 and steps == int(steps)
    steps = int(steps)
    assert poly.n <= 32, "Explicit examples require n<=32. Full-grid operators are separate."
    K = sp.csr_matrix(carleman_lift(poly.d, poly.B, poly.Q, order))
    ell = K.shape[0]
    assert ell * steps <= 100000, "Explicit export size guard exceeded."
    S = sp.eye(steps, k=-1, format="csr")
    A = (sp.eye(ell * steps) - sp.kron(S, K)).tocsr()
    z0 = np.zeros(ell)
    z0[0] = 1
    b = np.zeros(ell * steps)
    b[:ell] = K @ z0
    dim = A.shape[0]
    H = sp.bmat([[sp.csr_matrix((dim, dim)), A], [A.T.conj(), sp.csr_matrix((dim, dim))]], format="csr")
    padded = _next_pow2(2 * dim)
    if padded > 2 * dim:
        H = sp.block_diag([H, sp.eye(padded - 2 * dim)], format="csr")
    rhs = np.concatenate([b, np.zeros(padded - dim)])
    scale = float(abs(H).sum(axis=0).max())  # norm(H,1)
    p = SimpleNamespace()
    p.A = A
    p.rhs = b
    p.Hscaled = (H / scale).tocsr()
    p.rhsNormalized = rhs / np.linalg.norm(rhs)
    p.spectralScale = scale
    p.rhsNorm = float(np.linalg.norm(rhs))
    p.rawDimension = dim
    p.hermitianDimension = padded
    p.systemRegisterQubits = int(np.log2(padded))
    p.solutionIndices = np.arange(dim, 2 * dim)
    p.anchorIndex = dim
    p.anchorValue = 1.0
    p.n = poly.n
    p.order = order
    p.liftDimension = ell
    p.steps = steps
    p.dt = poly.dt
    p.stateTime = poly.stateTime
    p.K = K
    p.z0 = z0
    p.spatialApproximation = True
    p.description = "Galerkin increment model of full-grid source; no frozen-velocity operator."
    p.signedSpectrum = True
    return p


def problem_metadata(p):
    return SimpleNamespace(**{k: v for k, v in vars(p).items() if k not in _BIG_FIELDS})


# ----------------------------------------------------------------------------
# HHL interface
# ----------------------------------------------------------------------------


def decode_carleman_hhl(p, state):
    """Recover phase and magnitude from the known first-time constant moment=1."""
    state = np.asarray(state).ravel()
    assert state.size == p.hermitianDimension and np.all(np.isfinite(state))
    assert abs(state[p.anchorIndex]) > 1e-12 * np.linalg.norm(state), "Constant anchor is unresolved."
    scaled = state * (float(p.anchorValue) / state[p.anchorIndex])
    x = scaled[p.solutionIndices]
    r = SimpleNamespace()
    r.moments = x.reshape((p.liftDimension, p.steps), order="F")
    r.coordinates = r.moments[1 : 1 + p.n, :]
    r.relativeResidual = float(np.linalg.norm(p.A @ x - p.rhs) / np.linalg.norm(p.rhs))
    r.maxConstantMomentError = float(np.max(np.abs(r.moments[0, :] - 1)))
    r.relativeImaginaryPart = float(np.linalg.norm(np.imag(x)) / max(np.linalg.norm(x), TINY))
    other = np.ones(p.hermitianDimension, bool)
    other[p.solutionIndices] = False
    r.outsideSolutionBlockRatio = float(np.linalg.norm(scaled[other]) / max(np.linalg.norm(x), TINY))
    r.decodedExternalState = True
    return r


def _call_solver(hhlSolver, p):
    out = hhlSolver(p.Hscaled, p.rhsNormalized, problem_metadata(p))
    if isinstance(out, dict):
        out = out["state"]
    elif hasattr(out, "state"):
        out = out.state
    return out


def run_carleman_hhl(problemFile, hhlSolver):
    """hhlSolver(Hscaled, rhsNormalized, metadata) returns a vector proportional to
    Hscaled^{-1} rhsNormalized, or an object/dict with field 'state'. No classical fallback.
    """
    assert callable(hhlSolver), (
        "Supply an HHL solver callable. This entry point has no built-in solver or classical fallback."
    )
    p = problemFile if isinstance(problemFile, SimpleNamespace) else load_problem(problemFile)
    result = decode_carleman_hhl(p, _call_solver(hhlSolver, p))
    result.dt = p.dt
    result.stateTime = p.stateTime
    result.steps = p.steps
    result.n = p.n
    result.order = p.order
    result.spatialApproximation = p.spatialApproximation
    # The callback is supplied externally; its implementation determines whether
    # actual quantum circuits are executed. This wrapper makes no such claim.
    return result


def run_restarted_carleman_hhl(hhlSolver, options=None, folder=None):
    """Each window is a Carleman space-time linear solve through the HHL callback.

    Classical full-state readout, branch refresh and lift resets occur BETWEEN
    windows, never between the fine steps inside a window.
    """
    o = SimpleNamespace(
        rank=2, order=2, windows=1, stepsPerWindow=10, perturbed=False, maxImaginaryRatio=1e-6, maxResidual=1e-3
    )
    for k, v in (vars(options) if isinstance(options, SimpleNamespace) else (options or {})).items():
        setattr(o, k, v)
    assert callable(hhlSolver), "An external HHL solver is required."
    assert o.rank in (2, 4, 8) and o.order in (1, 2)
    assert o.windows >= 1 and o.windows == int(o.windows)
    C = load_case_data(folder)
    V = load_increment_bases(folder)[o.rank]
    m = carleman_model(C.config)
    y = np.asarray(C.initialVelocity, float) + float(o.perturbed) * np.asarray(C.initialPerturbation, float)
    run = SimpleNamespace(
        initial=y.copy(),
        options=o,
        endpointTimes=[400.0],
        endpoints=[y.copy()],
        spatialApproximation=True,
        windowDiagnostics=[],
    )
    for k in range(int(o.windows)):
        t = 400 + k * o.stepsPerWindow * m.c.dt
        poly, ctx = make_local_polynomial(m, y, V, 10, t)
        p = carleman_problem(poly, o.order, o.stepsPerWindow)
        result = decode_carleman_hhl(p, _call_solver(hhlSolver, p))
        assert result.relativeResidual <= o.maxResidual, "HHL state residual exceeds the configured limit."
        assert result.relativeImaginaryPart <= o.maxImaginaryRatio, (
            "Decoded real-system state has a large imaginary part."
        )
        Y = y[:, None] + 10 * V @ np.real(result.coordinates)
        # Audit all decoded fine states against the window's upwind branch.
        bad = 0
        speed = 0.0
        for j in range(Y.shape[1]):
            samples = tornado_transport_samples(m, Y[:, j])
            for kind in KINDS:
                for comp in ("u", "v"):
                    v = getattr(samples[kind], comp)
                    wrong = (2 * getattr(ctx.branch[kind], comp).astype(float) - 1) * v < -1e-10
                    bad += int(np.count_nonzero(wrong))
                    if wrong.any():
                        speed = max(speed, float(np.max(np.abs(v[wrong]))))
        result.branchViolationSamples = bad
        result.maxBranchViolationSpeed = speed
        y = Y[:, -1].copy()
        run.endpointTimes.append(t + o.stepsPerWindow * m.c.dt)
        run.endpoints.append(y.copy())
        run.windowDiagnostics.append(result)
    run.endpointTimes = np.array(run.endpointTimes)
    run.endpoints = np.column_stack(run.endpoints)
    run.final = y
    run.dt = m.c.dt
    run.description = "Restarted Galerkin Carleman with externally supplied HHL solves"
    return run


# ----------------------------------------------------------------------------
# Full grid (no spatial mode reduction)
# ----------------------------------------------------------------------------


def full_grid_polynomial_action(ops, X, mode):
    """Full 176x128 polynomial access without spatial mode truncation.

    mode 'B': P(X + dt J X).  mode 'Qdiagonal': dt*velocityScale*P(F2(X,X)).
    A classical operator action, not a supplied quantum oracle/block encoding.
    """
    vector = np.ndim(X) == 1
    X = np.asarray(X, float).reshape(ops.ny, -1)
    solver = getattr(ops, "pressureSolve", None) or splu(ops.L)
    P = lambda Z: Z - ops.Cy @ solver.solve(ops.mass @ (ops.Dy @ Z))
    if mode == "B":
        Y = P(X + ops.dt * (ops.J @ X))
    else:
        assert mode == "Qdiagonal", "Mode must be B or Qdiagonal."
        raw = np.zeros_like(X)
        for kind in KINDS:
            o = ops.quadratic[kind]
            raw[o.indices, :] = -((o.Su @ X) * (o.Z @ X) + (o.Sv @ X) * (o.R @ X))
        wf = ops.wFaceGlobal @ X
        raw[ops.vIndices, :] += wf**2 / ops.rV[:, None]
        raw[ops.wIndices, :] -= (ops.quadratic["W"].Sv @ X) * X[ops.wIndices, :] / ops.rW[:, None]
        Y = ops.dt * ops.velocityScale * P(raw)
    return Y[:, 0] if vector else Y


def full_grid_carleman_spec(steps=10, folder=None, ops=None):
    """Full spatial model and numerical access to its local polynomial coefficients.

    No n^2 moment vector, space-time matrix or quantum oracle is allocated here.
    """
    assert steps >= 1 and steps == int(steps)
    ops = load_full_grid_ops(folder) if ops is None else ops
    ops.pressureSolve = splu(ops.L)
    s = SimpleNamespace()
    s.n = int(ops.ny)
    s.liftDimension = 1 + s.n + s.n**2
    s.steps = int(steps)
    s.timeSystemOrder = s.steps * s.liftDimension
    s.paddedHermitianOrder = _next_pow2(2 * s.timeSystemOrder)
    s.systemRegisterQubits = s.paddedHermitianOrder.bit_length() - 1
    s.realLiftVectorBytes = 8 * s.liftDimension
    s.dt = ops.dt
    s.stateTime = ops.stateTime
    s.d = ops.d
    s.B = lambda X: full_grid_polynomial_action(ops, X, "B")
    s.Qdiagonal = lambda X: full_grid_polynomial_action(ops, X, "Qdiagonal")
    s.Qbilinear = lambda X, Y: (
        0.5
        * (
            full_grid_polynomial_action(ops, X + Y, "Qdiagonal")
            - full_grid_polynomial_action(ops, X, "Qdiagonal")
            - full_grid_polynomial_action(ops, Y, "Qdiagonal")
        )
    )
    s.spatialApproximation = False
    s.momentUpdate = "c_next=c; a_next=d*c+B*a+Q[M]; M_next=d*d'*c+d*v'+v*d'+B*M*B', v=B*a+Q[M]"
    s.description = "Full-grid classical polynomial access; not an efficient quantum block encoding."
    s.ops = ops
    return s


def full_grid_jacobian(m, ctx):
    """Sparse full-grid Jacobian J of the fixed-branch RHS (as in build_full_grid_data.m)."""
    J = []
    quadratic = {}
    offsets = (0, m.nuDof, m.nq)
    for k, kind in enumerate(KINDS):
        o = getattr(m, "op" + kind)
        sm = m.incrementSamples[kind]
        n = o.lap.shape[0]
        ids = offsets[k] + np.arange(n)
        E = sp.csr_matrix((np.ones(n), (np.arange(n), ids)), shape=(n, m.ny))
        op = ctx.ops[kind]
        base = ctx.base[kind]
        Z = (op.Z @ E).tocsr()
        R = (op.R @ E).tocsr()
        D = lambda v: sp.diags(np.asarray(v, float))
        Jk = -D(base.u) @ Z - D(op.baseDz) @ sm.u - D(base.v) @ R - D(op.baseDr) @ sm.v + m.c.nu * (o.lap @ E)
        if k == 1:
            W = sp.hstack([sp.csr_matrix((n, m.nq)), m.wToV])
            Jk = Jk + D(2 * ctx.wFace0 / m.rV) @ W
        elif k == 2:
            Jk = Jk - D(ctx.w0 / o.rad) @ sm.v - D(base.v / o.rad) @ E
        J.append(sp.csr_matrix(Jk))
        quadratic[kind] = SimpleNamespace(Su=sm.u, Sv=sm.v, Z=Z, R=R, indices=ids)
    return sp.vstack(J).tocsr(), quadratic


def build_full_grid_data(outputDir=None, folder=None):
    """Regenerate the numerical full-grid polynomial descriptors from the Python model.

    Writes <outputDir>/data/full_grid_polynomial.mat in the MATLAB layout (1-based
    indices). Defaults to output/tornado/carleman so the supplied
    package files are never overwritten.
    """
    outputDir = CARLEMAN_OUTPUT_DIR if outputDir is None else outputDir
    C = load_case_data(folder)
    m = tornado_build(C.config)
    m.incrementSamples = tornado_increment_sampling(m)
    ctx = tornado_carleman_physical_context(m, np.asarray(C.initialVelocity, float))
    J, quadratic = full_grid_jacobian(m, ctx)
    ops = SimpleNamespace(
        J=J,
        d=ctx.d / 10,
        L=m.L,
        Cy=m.Cy,
        Dy=m.Dy,
        mass=m.mass,
        ny=m.ny,
        dt=m.c.dt,
        velocityScale=10.0,
        center=np.asarray(C.initialVelocity, float),
        stateTime=400.0,
        wFaceGlobal=sp.hstack([sp.csr_matrix((m.nq - m.nuDof, m.nq)), m.wToV]).tocsr(),
        rV=m.rV,
        rW=m.opW.rad,
        vIndices=(np.arange(m.nuDof, m.nq) + 1).astype(float),
        wIndices=(np.arange(m.nq, m.ny) + 1).astype(float),
        config=m.c,
        liftDimensionOrder2=float(1 + m.ny + m.ny**2),
        spatialApproximation=False,
        description="Full-grid local discrete polynomial; fixed upwind branch with dynamic quadratic products.",
        quadratic={
            k: SimpleNamespace(Su=q.Su, Sv=q.Sv, Z=q.Z, R=q.R, indices=(q.indices + 1).astype(float))
            for k, q in quadratic.items()
        },
    )
    path = os.path.join(outputDir, "inputs", "full_grid_polynomial.mat")
    savemat_struct(path, ops=ops)
    return path


def build_carleman_examples(outputDir=None, folder=None):
    """Rebuild reduced coefficients and example problems from the Python full-grid stencils.

    Writes to <outputDir>/data and <outputDir>/examples (default
    output/tornado/carleman) in the MATLAB layout.
    """
    outputDir = CARLEMAN_OUTPUT_DIR if outputDir is None else outputDir
    C = load_case_data(folder)
    m = carleman_model(C.config)
    bases = load_increment_bases(folder)
    written = []
    for r in (2, 4, 8):
        poly, _ = make_local_polynomial(m, np.asarray(C.initialVelocity, float), bases[r], 10, 400)
        path = os.path.join(outputDir, "inputs", f"polynomial_r{r:02d}.mat")
        save_polynomial(path, poly)
        written.append(path)
        for order in (1, 2):
            path = os.path.join(outputDir, "examples", f"carleman_r{r:02d}_order{order}.mat")
            save_problem(path, carleman_problem(poly, order, 10))
            written.append(path)
            if r == 2 and order == 2:
                path = os.path.join(outputDir, "examples", "carleman_r02_order2_steps2.mat")
                save_problem(path, carleman_problem(poly, order, 2))
                written.append(path)
    return written


# ----------------------------------------------------------------------------
# Validation (classical only; no HHL is executed)
# ----------------------------------------------------------------------------


def _example_files(folder=None):
    d = os.path.join(_folder(folder), "examples")
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".mat"))


def validate_package(folder=None):
    """Fast algebra/decoder check using prebuilt example files. Classical only."""
    checks = SimpleNamespace(maxLiftResidual=0.0, maxDecodeError=0.0, maxHermitianError=0.0)
    for f in _example_files(folder):
        p = load_problem(f)
        x = np.linalg.solve(p.A.toarray(), p.rhs)
        z = p.z0.copy()
        seq = np.zeros(p.rawDimension)
        for k in range(p.steps):
            z = p.K @ z
            seq[k * p.liftDimension : (k + 1) * p.liftDimension] = z
        checks.maxLiftResidual = max(checks.maxLiftResidual, np.linalg.norm(seq - x) / max(np.linalg.norm(x), EPS))
        H = p.Hscaled.toarray()
        checks.maxHermitianError = max(checks.maxHermitianError, np.linalg.norm(H - H.conj().T))
        state = np.linalg.solve(H, p.rhsNormalized)
        state = np.exp(0.37j) * state / np.linalg.norm(state)
        r = decode_carleman_hhl(p, state)
        checks.maxDecodeError = max(
            checks.maxDecodeError, np.linalg.norm(r.moments.ravel(order="F") - x) / max(np.linalg.norm(x), EPS)
        )
    assert max(vars(checks).values()) < 1e-9, vars(checks)
    return checks


def _classical_solve(H, b):
    """CLASSICAL test stand-in for an HHL callback. Not an HHL algorithm."""
    return np.linalg.solve(H.toarray(), b)


def test_solver_interface(folder=None):
    """CLASSICAL INTERFACE TEST ONLY; the supplied mock is not an HHL algorithm."""

    def callback(H, b, metadata):
        assert metadata.signedSpectrum and hasattr(metadata, "anchorIndex")
        state = _classical_solve(H, b)
        return {"state": np.exp(0.23j) * state / np.linalg.norm(state)}

    files = _example_files(folder)
    worst = 0.0
    for f in files:
        worst = max(worst, run_carleman_hhl(f, callback).relativeResidual)
    assert worst < 1e-9
    return SimpleNamespace(classicalInterfaceResidual=worst, exampleCount=len(files), quantumCircuitExecuted=False)


def test_restart_interface(folder=None):
    """CLASSICAL integration fixture, not HHL or quantum simulation."""
    callback = lambda H, b, _meta: {"state": np.exp(-0.4j) * _classical_solve(H, b)}
    o = dict(rank=2, order=2, windows=2, stepsPerWindow=2)
    run = run_restarted_carleman_hhl(callback, o, folder)
    assert abs(run.endpointTimes[-1] - 400.04) < 1e-10 and run.endpoints.shape[1] == 3
    rep = SimpleNamespace(
        maxResidual=max(r.relativeResidual for r in run.windowDiagnostics),
        maxImaginaryPart=max(r.relativeImaginaryPart for r in run.windowDiagnostics),
    )
    # A second call uses the perturbed source and the cached original grid.
    o.update(perturbed=True, rank=4, stepsPerWindow=10, windows=1)
    other = run_restarted_carleman_hhl(callback, o, folder)
    rep.maxResidual = max(rep.maxResidual, other.windowDiagnostics[0].relativeResidual)
    assert rep.maxResidual < 1e-9 and rep.maxImaginaryPart < 1e-9
    rep.quantumCircuitExecuted = False
    rep.classicalOnly = True
    rep.windowBranchViolations = [r.branchViolationSamples for r in run.windowDiagnostics + other.windowDiagnostics]
    return rep


def validate_full_grid(folder=None, replaySteps=200, seed=704):
    """Cross-check this Python port against the supplied MATLAB-built data.

    Compares the Python full-grid Jacobian/quadratic actions and constant increment
    with data/full_grid_polynomial.mat, replays 400->402 s with the Python marching
    step against validation/saved_matlab_replay.mat, and rebuilds the r=2,4,8
    reduced coefficients against inputs/polynomial_r*.mat.
    """
    folder = _folder(folder)
    C = load_case_data(folder)
    m = carleman_model(C.config)
    y0 = np.asarray(C.initialVelocity, float)
    ctx = tornado_carleman_physical_context(m, y0)
    ops = load_full_grid_ops(folder)
    X = 0.001 * np.random.default_rng(seed).standard_normal((m.ny, 3))
    checks = SimpleNamespace()
    J = tornado_carleman_physical_action(ctx, X, "linear")
    checks.Jerror = np.linalg.norm(ops.J @ X - J) / np.linalg.norm(J)
    Q = m.c.dt * 10 * tornado_homogeneous_projection(m, tornado_carleman_physical_action(ctx, X, "quadratic"))
    ops.pressureSolve = splu(ops.L)
    checks.Qerror = np.linalg.norm(full_grid_polynomial_action(ops, X, "Qdiagonal") - Q) / np.linalg.norm(Q)
    checks.dError = np.linalg.norm(ops.d - ctx.d / 10) / np.linalg.norm(ctx.d / 10)
    Jpy, _ = full_grid_jacobian(m, ctx)
    checks.assembledJacobianError = abs(Jpy - ops.J).max() / abs(ops.J).max()
    y = y0.copy()
    for _ in range(replaySteps):
        y = tornado_project(m, y + m.c.dt * tornado_marching_rhs(m, y)[0])[0]
    saved = loadmat_struct(os.path.join(folder, "validation", "saved_matlab_replay.mat"), "reference")
    checks.originalMatlabReplayError = tornado_error(m, y, np.asarray(saved.finalVelocity, float))
    bases = load_increment_bases(folder)
    checks.maxReducedCoefficientError = 0.0
    for r in (2, 4, 8):
        actual, _ = make_local_polynomial(m, y0, bases[r], 10, 400)
        old = load_polynomial(os.path.join(folder, "inputs", f"polynomial_r{r:02d}.mat"))
        for name in ("d", "B", "Q"):
            a = getattr(actual, name)
            b = getattr(old, name)
            checks.maxReducedCoefficientError = max(
                checks.maxReducedCoefficientError, np.linalg.norm(a - b) / max(np.linalg.norm(a), EPS)
            )
    assert max(vars(checks).values()) < 1e-9, vars(checks)
    return checks


def start_here(folder=None):
    """Load the smallest genuine Carleman system (inputs only; no HHL or classical solve)."""
    p = load_problem(os.path.join(_folder(folder), "examples", "carleman_r02_order2_steps2.mat"))
    print("Full-scale source: H=1100 m, R=800 m, no-slip, half-UDF, 176x128 grid.")
    print(f"Loaded example: {p.n} Galerkin modes, order {p.order}, {p.steps} fine steps.")
    print(
        f"Native system {p.A.shape[0]}x{p.A.shape[1]}; padded Hermitian input "
        f"{p.Hscaled.shape[0]}x{p.Hscaled.shape[1]}."
    )
    print("This example is a spatial approximation, not the full-grid lifted system.")
    print("HHL callback interface: run_carleman_hhl(exampleFile, solver).")
    print("No HHL circuit has been executed by this script.")
    return p
