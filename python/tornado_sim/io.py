"""Read and write tornado MAT files from either MATLAB or this Python port."""

import csv
import os
from types import SimpleNamespace

import numpy as np
import scipy.io

from .config import config_from_dict


def _to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_namespace(v) for v in value]
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [_to_namespace(v) for v in value.ravel()]
    return value


def _to_dict(value):
    if isinstance(value, SimpleNamespace):
        return {k: _to_dict(v) for k, v in vars(value).items() if not callable(v)}
    if isinstance(value, dict):
        return {k: _to_dict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (SimpleNamespace, dict)):
        cell = np.empty(len(value), dtype=object)
        for k, v in enumerate(value):
            cell[k] = _to_dict(v)
        return cell
    if isinstance(value, bool):
        return int(value)
    return value


def loadmat_struct(path, name):
    """Load one top-level MATLAB struct as nested SimpleNamespaces (cells become lists)."""
    raw = scipy.io.loadmat(path, simplify_cells=True, variable_names=[name])[name]
    out = _to_namespace(raw)
    if hasattr(out, "config") and isinstance(out.config, SimpleNamespace):
        out.config = config_from_dict(vars(out.config))
    return out


def load_results(path):
    """Load tornado_results.mat (the `results` struct) with consistent shapes."""
    results = loadmat_struct(path, "results")
    if not isinstance(results.frozen, list):
        results.frozen = [results.frozen]  # a 1x1 cell is squeezed to its element
    for run in [results.reference] + results.frozen:
        run.snapshots = np.asarray(run.snapshots, dtype=float).reshape(run.snapshots.shape[0], -1)
        run.snapshotSteps = np.atleast_1d(run.snapshotSteps).astype(np.int64)
        run.snapshotError = np.atleast_1d(np.asarray(run.snapshotError, dtype=float))
        run.N = int(run.N)
    return results


def savemat_struct(path, **structs):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    scipy.io.savemat(path, {k: _to_dict(v) for k, v in structs.items()},
                     oned_as="column", do_compression=True, long_field_names=True)


def write_table(path, columns):
    """Write a dict of equal-length columns as a CSV with a header row (MATLAB writetable)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    names = list(columns)
    rows = zip(*[np.atleast_1d(columns[n]).tolist() for n in names])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(names)
        for row in rows:
            w.writerow([repr(v) if isinstance(v, float) else v for v in row])


def read_table(path):
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        names = next(reader)
        data = np.array([[float(v) for v in row] for row in reader])
    return {n: data[:, k] for k, n in enumerate(names)}


def write_matrix(path, A):
    """Headerless CSV, like MATLAB writematrix."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savetxt(path, np.atleast_2d(A), delimiter=",", fmt="%.17g")


def as_namespace(**kwargs):
    return SimpleNamespace(**kwargs)
