"""Matrix-free space-time operators and the two-norm condition estimate.

Ports of tornado_time_action.m, tornado_full_action.m and tornado_kappa2.m.
A stacked vector x has N blocks of length n: block j is x[j*n:(j+1)*n].
"""

import warnings
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, svds


def tornado_time_action(x, flag, K, N, stride, inverse):
    """Apply I-S^stride (x) K, its transpose, or inverse.

    K here is the block coupling (K^m for stride=m). No large dense time
    matrix, dense preconditioner, or normal-equation matrix is constructed.
    """
    n = K.shape[0]
    vector = x.ndim == 1
    X = x.reshape(N, n, -1)
    Y = np.zeros_like(X)
    sign = 1 if inverse else -1
    if flag == "notransp":
        for j in range(N):
            Y[j] = X[j]
            if j >= stride:
                previous = Y[j - stride] if inverse else X[j - stride]
                Y[j] = Y[j] + sign * (K @ previous)
    else:
        for j in range(N - 1, -1, -1):
            Y[j] = X[j]
            if j + stride < N:
                nxt = Y[j + stride] if inverse else X[j + stride]
                Y[j] = Y[j] + sign * (K.T @ nxt)
    out = Y.reshape(n * N, -1)
    return out[:, 0] if vector else out


def tornado_full_action(x, flag, F, N, inverse):
    """Full velocity/pressure-impulse space-time operator.

    Block: [I,-C;D,0]; previous-time block: [-A,0;0,0].
    Exact block triangular inverse uses the small pressure factorization.
    """
    ny = F.A.shape[0]
    nP = F.D.shape[0]
    nb = ny + nP
    vector = x.ndim == 1
    X = x.reshape(N, nb, -1)
    Y = np.zeros_like(X)
    if flag == "notransp":
        for j in range(N):
            f = X[j, :ny]
            g = X[j, ny:]
            if inverse:
                if j > 0:
                    f = f + F.A @ Y[j - 1, :ny]
                p = F.solve(g - F.D @ f)
                v = f + F.C @ p
            else:
                p = F.D @ f
                v = f - F.C @ g
                if j > 0:
                    v = v - F.A @ X[j - 1, :ny]
            Y[j] = np.vstack([v, p])
    else:
        for j in range(N - 1, -1, -1):
            f = X[j, :ny]
            g = X[j, ny:]
            if inverse:
                if j < N - 1:
                    f = f + F.A.T @ Y[j + 1, :ny]
                p = F.solveTranspose(g + F.C.T @ f)
                v = f - F.D.T @ p
            else:
                v = f + F.D.T @ g
                if j < N - 1:
                    v = v - F.A.T @ X[j + 1, :ny]
                p = -F.C.T @ f
            Y[j] = np.vstack([v, p])
    out = Y.reshape(nb * N, -1)
    return out[:, 0] if vector else out


def _operator(action, n):
    return LinearOperator(
        (n, n),
        dtype=float,
        matvec=lambda v: action(np.asarray(v, dtype=float).reshape(-1, 1), "notransp")[:, 0],
        rmatvec=lambda v: action(np.asarray(v, dtype=float).reshape(-1, 1), "transp")[:, 0],
        matmat=lambda V: action(np.asarray(V, dtype=float), "notransp"),
        rmatmat=lambda V: action(np.asarray(V, dtype=float), "transp"),
    )


def _largest_singular(op, n, opts, start):
    try:
        u, s, vt = svds(
            op,
            k=1,
            which="LM",
            tol=opts.svdTolerance,
            maxiter=opts.svdIterations,
            ncv=min(opts.svdSubspace, n - 1),
            v0=start,
            solver="arpack",
        )
        return u[:, 0], s[0], vt[0], 0
    except ArpackNoConvergence as exc:
        warnings.warn(f"svds did not converge: {exc}")
        return np.full(n, np.nan), np.nan, np.full(n, np.nan), 1


def tornado_kappa2(action, inverseAction, n, opts):
    """Estimate ||A||2 ||A^-1||2, with singular residuals/flags.

    Unlike condest, this is a TWO-norm singular-value estimate. Both iterations
    must converge. Inverse operations use direct pressure solves, not iterative
    approximate solves. No A'*A is formed.
    """
    rng = np.random.default_rng(143)
    start = rng.standard_normal(n)
    start /= np.linalg.norm(start)
    A = _operator(action, n)
    Ainv = _operator(inverseAction, n)
    u, s, v, f1 = _largest_singular(A, n, opts, start)
    ui, si, vi, f2 = _largest_singular(Ainv, n, opts, start)
    c = SimpleNamespace(sigmaMax=s, sigmaMin=1 / si, value=s * si, flagMax=f1, flagInverse=f2)
    c.residualMax = max(np.linalg.norm(A.matvec(v) - s * u), np.linalg.norm(A.rmatvec(u) - s * v)) / s
    c.residualInverse = max(np.linalg.norm(Ainv.matvec(vi) - si * ui), np.linalg.norm(Ainv.rmatvec(ui) - si * vi)) / si
    c.converged = f1 == 0 and f2 == 0 and bool(np.all(np.isfinite([c.value, c.residualMax, c.residualInverse])))
    if not c.converged:
        warnings.warn("A condition estimate did not converge; inspect flags and residuals.")
    return c
