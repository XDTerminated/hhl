"""Classical simulation of HHL for A x = b, with A real and possibly non-Hermitian.

The circuit acts on the dilation H = [0 A; A' 0], whose eigenvalues are +/- the
singular values of A. Its registers are a clock (t qubits, sine window), the
system, and one rotation ancilla. The solution is read after postselecting the
ancilla on 1 and the uncomputed clock on 0.

hhl_circuit   applies every gate to a full statevector. Small systems only.
hhl_spectral  gives the same output without storing the clock. In exact
              arithmetic the circuit multiplies the component of b on each
              singular vector by clock_response(sigma), so Golub-Kahan
              bidiagonalization is enough, even for the 22,400-unknown system.
              It assumes H-evolution without gate or Trotter error.

Both return x with its physical scale, recovered from the success probability.
"""

from types import SimpleNamespace

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from .evolution import one_sparse_terms, strang_step


def norm_bound(A):
    """sqrt(||A||_1 ||A||_inf), an upper bound on the largest singular value."""
    B = abs(sp.csr_matrix(A))
    return float(np.sqrt(B.sum(axis=0).max() * B.sum(axis=1).max()))


def _signed_bins(t):
    k = np.arange(2**t)
    return np.where(k < 2 ** (t - 1), k, k - 2**t)


def _inverse_table(t, bound, cutoff):
    """Rotation amplitude cutoff/lambda for each clock value; zero below the cutoff.

    The lone bin at -2^(t-1) is also zeroed, so the response is odd in lambda.
    """
    k = _signed_bins(t)
    value = k * 2 * bound / 2**t
    keep = (np.abs(value) >= cutoff) & (k != -(2 ** (t - 1)))
    return np.where(keep, cutoff / np.where(keep, value, 1.0), 0.0)


def _clock_amplitude(delta, M):
    """Clock amplitude at a distance delta (in bins) from the eigenphase, sine window."""

    def kernel(d):  # (1/M) sum_j exp(2 pi i j d / M)
        out = np.ones_like(d, dtype=complex)
        ok = np.abs(np.sin(np.pi * d / M)) > 1e-14
        out[ok] = np.exp(1j * np.pi * d[ok] * (M - 1) / M) * np.sin(np.pi * d[ok]) / (M * np.sin(np.pi * d[ok] / M))
        return out

    edge = np.exp(0.5j * np.pi / M)
    return (edge * kernel(delta + 0.5) - np.conj(edge) * kernel(delta - 0.5)) / (1j * np.sqrt(2))


def clock_response(sigma, t, bound, cutoff, window=4096):
    """Factor g(sigma) that HHL applies in place of cutoff/sigma."""
    M = 2**t
    out = np.empty(len(sigma))
    for i, s in enumerate(sigma):
        center = s * M / (2 * bound)
        if M <= 2 * window:
            k = _signed_bins(t)
        else:  # the sine window's probability tails fall as distance^-4
            k = np.arange(int(center) - window, int(center) + window + 1)
        value = k * 2 * bound / M
        keep = (np.abs(value) >= cutoff) & (k != -(M // 2))
        weight = np.abs(_clock_amplitude(center - k[keep], M)) ** 2
        out[i] = np.sum(weight * cutoff / value[keep])
    return out


def bidiagonalize(A, b, steps):
    """Golub-Kahan bidiagonalization from b with full reorthogonalization."""
    A = sp.csr_matrix(A)
    At = A.T.tocsr()
    n = len(b)
    steps = min(steps, n)
    U = np.zeros((n, steps + 1), order="F")
    V = np.zeros((n, steps), order="F")
    B = np.zeros((steps + 1, steps))
    beta0 = np.linalg.norm(b)
    U[:, 0] = b / beta0
    for k in range(steps):
        v = At @ U[:, k]
        for _ in range(2):
            v -= V[:, :k] @ (V[:, :k].T @ v)
        B[k, k] = np.linalg.norm(v)
        V[:, k] = v / B[k, k]
        u = A @ V[:, k]
        for _ in range(2):
            u -= U[:, : k + 1] @ (U[:, : k + 1].T @ u)
        beta = np.linalg.norm(u)
        if beta < 1e-13 * B[0, 0]:  # the Krylov space is exhausted
            return V[:, : k + 1], B[: k + 1, : k + 1], beta0
        B[k + 1, k] = beta
        U[:, k + 1] = u / beta
    return V, B, beta0


def spectral_basis(A, b, steps=1000):
    """Singular values seen by b, and the data needed to apply a function of them."""
    V, B, beta0 = bidiagonalize(A, b, steps)
    P, sigma, Qt = la.svd(B, full_matrices=False)
    return SimpleNamespace(V=V, Q=Qt.T, sigma=sigma, weight=P[0], norm_b=beta0, bound=norm_bound(A))


def hhl_spectral(basis, t, sigma_min):
    """HHL output for t clock qubits. The inversion cutoff is sigma_min / 2."""
    cutoff = 0.5 * sigma_min
    amplitude = clock_response(basis.sigma, t, basis.bound, cutoff) * basis.weight
    x = basis.V @ (basis.Q @ amplitude) * basis.norm_b / cutoff
    return SimpleNamespace(x=x, success=float(np.sum(amplitude**2)), t=t)


def hhl_circuit(A, b, t, sigma_min, steps=None):
    """Gate-by-gate statevector run. Returns the same fields as hhl_spectral, plus qubits.

    steps is the number of product-formula steps in U; None evolves exactly.
    """
    A = np.asarray(A.toarray() if sp.issparse(A) else A, dtype=float)
    n = len(b)
    N = 2 ** int(np.ceil(np.log2(n)))
    M = 2**t
    bound = norm_bound(A)
    cutoff = 0.5 * sigma_min
    padded = bound * np.eye(N)
    padded[:n, :n] = A
    H = np.block([[np.zeros((N, N)), padded], [padded.T, np.zeros((N, N))]])

    # State preparation: sine window on the clock, [b; 0] on the system.
    state = np.zeros((M, 2 * N), dtype=complex)
    window = np.sqrt(2 / M) * np.sin(np.pi * (np.arange(M) + 0.5) / M)
    state[:, :n] = np.outer(window, b / np.linalg.norm(b))

    # Phase estimation: clock qubit j controls U^(2^j), U = exp(2 pi i H / (2 bound)).
    if steps is None:
        U = la.expm(1j * np.pi * H / bound)
    else:
        step = strang_step(one_sparse_terms(padded), np.eye(2 * N), np.pi / bound / steps)
        U = np.linalg.matrix_power(step, steps)
    powers = [U]
    for _ in range(t - 1):
        powers.append(powers[-1] @ powers[-1])
    index = np.arange(M)
    for j, U in enumerate(powers):
        on = (index >> j) & 1 == 1
        state[on] = state[on] @ U.T
    state = _qft(state, t, inverse=True)

    # Controlled rotation, then uncompute the clock on the ancilla-1 branch.
    state *= _inverse_table(t, bound, cutoff)[:, None]
    state = _qft(state, t, inverse=False)
    for j, U in enumerate(powers):
        on = (index >> j) & 1 == 1
        state[on] = state[on] @ U.conj()
    out = window @ state  # clock back to its prepared state
    x = out[N : N + n] * np.linalg.norm(b) / cutoff
    assert np.linalg.norm(x.imag) < 1e-9 * np.linalg.norm(x.real)
    return SimpleNamespace(x=x.real, success=float(np.linalg.norm(out) ** 2), t=t, qubits=t + 2 + int(np.log2(N)))


def _qft(state, t, inverse):
    """Quantum Fourier transform on the clock, from Hadamard and controlled-phase gates."""
    sign = -1 if inverse else 1
    index = np.arange(2**t)
    for q in reversed(range(t)):
        zero = index[(index >> q) & 1 == 0]
        one = zero | (1 << q)
        a, b = state[zero], state[one]
        state[zero], state[one] = (a + b) / np.sqrt(2), (a - b) / np.sqrt(2)
        # Controlled phases from all lower qubits onto qubit q, applied together.
        low = one & ((1 << q) - 1)
        state[one] *= np.exp(sign * 1j * np.pi * low / 2**q)[:, None]
    reverse = np.zeros(2**t, dtype=int)
    for q in range(t):
        reverse |= ((index >> q) & 1) << (t - 1 - q)
    return state[reverse]
