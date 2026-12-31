"""Time evolution exp(iHt) for H = [0 A; A' 0], as a circuit would build it.

A is split into one-sparse terms (partial permutations), each of which is
exponentiated exactly. The terms are combined with the second-order (Strang)
product formula. Its error is measured on the actual solution, not bounded.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse.linalg import expm_multiply


def one_sparse_terms(A):
    """Split A into (rows, columns, values) terms with no repeated row or column.

    The number of terms is the largest number of nonzeros in any row or column,
    the minimum possible (Konig). A is padded to a regular bipartite graph, which
    always has a perfect matching to peel off.
    """
    A = sp.csr_matrix(A)
    n = A.shape[0]
    pattern = A.copy()
    pattern.data = np.ones_like(pattern.data)
    row_degree = np.diff(A.indptr).astype(float)
    col_degree = np.diff(A.tocsc().indptr).astype(float)
    count = int(max(row_degree.max(), col_degree.max()))
    graph = sp.bmat([[pattern, sp.diags(count - row_degree)], [sp.diags(count - col_degree), pattern.T]]).tocsr()
    graph.eliminate_zeros()
    rows = np.arange(2 * n)
    terms = []
    for _ in range(count):
        match = maximum_bipartite_matching(graph, perm_type="column")
        assert np.all(match >= 0)
        graph = graph - sp.csr_matrix((np.ones(2 * n), (rows, match)), shape=graph.shape)
        graph.eliminate_zeros()
        r = np.flatnonzero(match[:n] < n)
        terms.append((r, match[r], np.asarray(A[r, match[r]]).ravel()))
    assert sum(len(t[0]) for t in terms) == A.nnz
    return terms


def strang_step(terms, state, time):
    """One second-order step of exp(i H time). state has shape (2n,) or (2n, k)."""
    n = len(state) // 2
    state = state.astype(complex)
    sequence = [(t, 0.5) for t in terms[:-1]] + [(terms[-1], 1.0)] + [(t, 0.5) for t in reversed(terms[:-1])]
    for (r, c, v), weight in sequence:
        angle = (v * time * weight).reshape((-1,) + (1,) * (state.ndim - 1))
        upper, lower = state[r], state[n + c]
        state[r] = np.cos(angle) * upper + 1j * np.sin(angle) * lower
        state[n + c] = np.cos(angle) * lower + 1j * np.sin(angle) * upper
    return state


def evolution_error(A, terms, x, solve, time):
    """Leading error in x = A^-1 b when H is replaced by the generator of strang_step."""
    n = len(x)
    H = sp.bmat([[None, A], [A.T, None]]).tocsr()
    y = np.concatenate([np.zeros(n), x]).astype(complex)
    defect = (strang_step(terms, y, time) - expm_multiply(1j * time * H, y)) / (1j * time)
    return solve(defect[:n].real.copy())
