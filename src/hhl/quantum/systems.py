"""The linear systems whose HHL cost is estimated, and the matrix facts the cost depends on."""

import os
from types import SimpleNamespace

import numpy as np
import scipy.io
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, splu, svds

from ..shear.reduced_multislab import build_original_full, periodic_first, periodic_second
from ..tornado.carleman_hhl import load_problem
from ..tornado.config import DATA_DIR
from .evolution import evolution_error, one_sparse_terms
from .simulate import norm_bound

N1_FILE = os.path.join(DATA_DIR, "frozen_88x64_N1", "full_frozen_system.mat")
COARSE_RUN = os.path.join(DATA_DIR, "hhl_exact_coarse_source", "tornado_results.mat")
N10_FILE = os.path.join(DATA_DIR, "results_noslip_88x64_200s_dt005", "hhl_handoff", "full_frozen_system.mat")


def shear_systems(grid=21, steps=10):
    """Full and A5 shear systems for one frozen window, on an odd grid x grid mesh.

    "shear_original_units" is the full system of hhl.shear. "shear" replaces its
    pressure unknown by the impulse dt*p/rho and scales the row to match, which lowers
    the condition number from 2.6 million to 4,292 on the 21x21 grid.
    """
    alpha, nu, eps, dt, rho, M = 0.7, 0.01, 0.01, 0.005, 1.0, grid * grid
    dx, dy = 2 * np.pi / alpha / grid, 2 * np.pi / grid
    eye = sp.eye(grid)
    Dx = sp.kron(eye, periodic_first(grid, dx), format="csr")
    Dy = sp.kron(periodic_first(grid, dy), eye, format="csr")
    L = sp.kron(eye, periodic_second(grid, dx)) + sp.kron(periodic_second(grid, dy), eye)
    D = sp.hstack([Dx, Dy], format="csr")
    G = sp.vstack([Dx, Dy], format="csr")
    Ap, Dg = (D @ G).tolil(), D.tolil()
    Ap[0, :] = 0
    Ap[0, 0] = 1
    Dg[0, :] = 0
    X, Y = np.meshgrid(np.arange(grid) * dx, np.arange(grid) * dy, indexing="ij")
    base = -np.sin(Y.ravel(order="F"))
    U0 = np.concatenate([base, eps / alpha * np.sin(alpha * X.ravel(order="F"))])
    f = -dt * nu * np.concatenate([L @ base, np.zeros(M)])
    S = sp.eye(M) - dt * (sp.diags(U0[:M]) @ Dx + sp.diags(U0[M:]) @ Dy) + nu * dt * L
    B = sp.block_diag([S, S], format="csr")
    A, b = build_original_full(B, f, Ap.tocsr(), Dg.tocsr(), G, rho, dt, M, steps, U0)
    A = _drop_zeros(A)

    ones = np.ones(2 * M)
    row = np.tile(np.concatenate([ones, np.full(M, dt / rho), ones]), steps)
    col = np.tile(np.concatenate([ones, np.full(M, rho / dt), ones]), steps)
    rescaled = _drop_zeros(sp.diags(row) @ A @ sp.diags(col))

    Z = la.null_space(D.toarray())
    K = Z.T @ (B @ Z)
    n = K.shape[0]
    K5 = np.linalg.matrix_power(K, 5)
    A5 = np.eye(n * steps) - np.kron(np.eye(steps, k=-5), K5)
    g = np.tile(Z.T @ f, steps)
    g[:n] += K @ (Z.T @ U0)
    shift = np.kron(np.eye(steps, k=-1), K)
    b5 = term = g
    for _ in range(4):
        term = shift @ term
        b5 = b5 + term
    velocity = np.tile(np.arange(5 * M) >= 3 * M, steps)
    start = np.tile(np.concatenate([U0, np.zeros(M), U0]), steps)  # zero pressure, so the same in both units
    original = _change_problem(A, b, start, velocity)
    full = _change_problem(rescaled, row * b, start, velocity)
    reduced = _change_problem(_drop_zeros(A5), b5, np.tile(Z.T @ U0, steps), np.ones(n * steps, dtype=bool))
    return {"shear": full, "shear_original_units": original, "shear_a5": reduced}


def _change_problem(A, b, start, velocity):
    """A x = b rewritten for the change x - start, which the window actually computes."""
    return SimpleNamespace(A=A, b=b - A @ start, start=start, velocity=velocity)


def _drop_zeros(A):
    A = sp.csr_matrix(A)
    A.data[np.abs(A.data) < 1e-14] = 0
    A.eliminate_zeros()
    return A


def load_tornado(path):
    """The fullSystem struct of an exported tornado system."""
    s = SimpleNamespace(**scipy.io.loadmat(path, simplify_cells=True)["fullSystem"])
    s.A = sp.csr_matrix(s.A)
    return s


def tornado_change(s):
    """An exported tornado system, solved for the change from its starting velocity."""
    start = np.concatenate([s.initialVelocity / s.columnScale[: s.ny], np.zeros(s.np)])
    velocity = np.arange(s.ny + s.np) < s.ny
    return _change_problem(s.A, s.rhs, np.tile(start, s.N), np.tile(velocity, s.N))


def velocity_error(problem, x, exact):
    """Error in the velocity part, relative to the change in velocity."""
    v = problem.velocity
    return float(np.linalg.norm((x - exact)[v]) / np.linalg.norm(exact[v]))


def carleman_change(path):
    """A Carleman example as supplied, judged by its velocity coordinates."""
    p = load_problem(path)
    moment = np.arange(p.rawDimension) % p.liftDimension
    velocity = (moment >= 1) & (moment <= p.n)
    return SimpleNamespace(A=p.A, b=p.rhs, start=np.zeros(p.rawDimension), velocity=velocity)


def round_coefficients(A, bits):
    """A with entries rounded to this many bits of its largest entry."""
    A = sp.csr_matrix(A, copy=True)
    unit = abs(A).max() / 2**bits
    A.data = np.round(A.data / unit) * unit
    return A


def measure(problem):
    """Matrix facts, and the measured coefficients that set the cost of an accurate solve.

    clock_coefficient      velocity error = this / 4^t with t clock qubits
    evolution_coefficient  velocity error = this / steps^2 with steps per unit evolution
    coefficient_errors     velocity error by number of coefficient bits
    """
    A = sp.csr_matrix(problem.A)
    n = A.shape[0]
    lu = splu(A.tocsc())
    x = lu.solve(problem.b)
    bound = norm_bound(A)
    inverse = LinearOperator((n, n), matvec=lambda v: lu.solve(lu.solve(v.ravel(), "T"), "N"))
    smin = float(1 / np.sqrt(eigsh(inverse, k=1, which="LM", return_eigenvectors=False, tol=1e-8)[0]))
    smax = float(svds(A, k=1, return_singular_vectors=False, tol=1e-8)[0])

    def relative(error):
        return velocity_error(problem, x + error, x)

    # A clock reading has variance 1/4 bin^2, which shifts 1/sigma by a fraction (2 bound / sigma / 2^t)^2 / 4.
    clock = relative(lu.solve(lu.solve(x, "T"))) * bound**2
    terms = one_sparse_terms(A)
    probe = 64
    evolution = relative(evolution_error(A, terms, x, lu.solve, np.pi / bound / probe)) * probe**2
    bits = {}
    for r in range(4, 41):
        bits[r] = relative(lu.solve((round_coefficients(A, r) - A) @ x))

    facts = {
        "order": n,
        "nonzeros": int(A.nnz),
        "terms": len(terms),
        "bound": bound,
        "sigma_min": smin,
        "kappa": smax / smin,
        "clock_coefficient": clock,
        "evolution_coefficient": evolution,
        "coefficient_errors": bits,
    }
    # The rotation is cutoff/sigma with cutoff = sigma_min / 2, as in simulate.py.
    facts["success"] = float((0.5 * smin * np.linalg.norm(x) / np.linalg.norm(problem.b)) ** 2)
    return facts
