"""Unstable-shear exports: each saved system must reproduce its saved reference solution."""

import numpy as np
import scipy.io
from scipy.sparse.linalg import spsolve

from hhl.shear import minimal, reduced_multislab


def _solve_error(A, b, reference):
    x = spsolve(A.tocsc(), np.asarray(b).ravel())
    reference = np.asarray(reference).ravel(order="F")
    return np.linalg.norm(x - reference) / np.linalg.norm(reference)


def test_minimal_export(tmp_path, monkeypatch):
    monkeypatch.setattr(minimal, "OUTPUT_DIR", str(tmp_path))
    minimal.main()
    case = scipy.io.loadmat(tmp_path / "prof_li_hhl_case.mat")
    assert abs(case["H"] - case["H"].T).max() < 1e-12
    assert _solve_error(case["A"], case["b"], case["z_ref"]) < 1e-10


def test_multislab_export(tmp_path, monkeypatch):
    monkeypatch.setattr(reduced_multislab, "OUTPUT_DIR", str(tmp_path))
    reduced_multislab.main()
    slabs = sorted(tmp_path.glob("**/slab_*.mat"))
    assert len(slabs) == 2
    for path in slabs:
        slab = scipy.io.loadmat(path)
        assert abs(slab["H"] - slab["H"].T).max() < 1e-12
        assert _solve_error(scipy.sparse.csc_matrix(slab["A5"]), slab["b5"], slab["a_classical"]) < 1e-10
