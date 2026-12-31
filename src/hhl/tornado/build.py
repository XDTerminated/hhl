"""Staggered axisymmetric grid and affine spatial operators (port of tornado_build.m).

State y=[q;w]: q contains free axial/radial face velocities; w contains
cell-centred swirl. Prescribed boundary velocities are eliminated.
Pressure is kinematic pressure, p/rho, relative to the axial outlet.

Index conventions: all indices are 0-based. The DOF maps m.U, m.V, m.W hold
-1 on eliminated (prescribed) faces. DOFs are numbered in MATLAB column-major
order, so a state vector y here is entry-for-entry the MATLAB y.
"""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import norm as spnorm
from scipy.sparse.linalg import splu

from .config import copy_config


def _assign_ids(free, start):
    """Number the True entries of `free` in column-major order, starting at `start`."""
    ids = -np.ones(free.shape, dtype=np.int64)
    flat = np.flatnonzero(free.ravel(order="F"))
    ids_f = ids.ravel(order="F")
    ids_f[flat] = start + np.arange(flat.size)
    return ids_f.reshape(free.shape, order="F")


def tornado_axial_grid(c):
    """Uniform mesh or explicit strictly increasing axial faces: (zf, z, dz, isUniform)."""
    base = c.H / c.Nz
    zFaces = getattr(c, "zFaces", None)
    if zFaces is not None and np.size(zFaces) > 0:
        zf = np.asarray(zFaces, dtype=float).ravel()
        assert zf.size == c.Nz + 1 and np.all(np.isfinite(zf)) and np.all(np.diff(zf) > 0)
        assert abs(zf[0]) < 1e-12 and abs(zf[-1] - c.H) < 1e-10
        isUniform = bool(np.max(np.abs(np.diff(zf) - base)) < 1e-12)
    else:
        zf = np.arange(c.Nz + 1) * base
        isUniform = True
    if isUniform:
        zf = np.arange(c.Nz + 1) * base
        z = (np.arange(1, c.Nz + 1) - 0.5) * base
        dz = np.full(c.Nz, base)
    else:
        dz = np.diff(zf)
        z = 0.5 * (zf[:-1] + zf[1:])
    assert np.min(np.abs(zf - c.h)) < 1e-10, "The inlet height must lie on an axial face."
    return zf, z, dz, isUniform


def tornado_inlet_profile(c, z):
    """Outer radial inlet (ur, utheta, uz), evaluated at physical height z.

    UDF mode reproduces velocity_2D.c radial/swirl laws after length and speed
    scaling. Axial inlet speed is zero. Interior axial flow remains unknown.
    """
    z = np.asarray(z, dtype=float)
    assert np.all(np.isfinite(z)) and np.all(z >= 0), "Inlet heights must be nonnegative."
    profile = getattr(c, "inletProfile", "constant")
    if profile == "constant":
        ur = c.urIn * np.ones_like(z)
        utheta = c.uthetaIn * np.ones_like(z)
    elif profile == "udf":
        ht = c.udfReferenceHeight * c.udfLengthScale
        s = c.udfVelocityScale
        assert np.isfinite(ht) and ht > 0 and np.isfinite(s) and s > 0, "Invalid UDF scale."
        a = z / ht
        low = z < ht
        ur = s * (49.26 * a**0.1736 - 81.37)
        ur = np.where(low, -s * 32.11 * a**0.1429, ur)
        utheta = s * 20.3 * a**0.1816
    else:
        raise ValueError(f"Unknown inletProfile: {profile}")
    return ur, utheta, np.zeros_like(z)


class _PressureSolver:
    """Sparse direct factorization of the SPD pressure operator (MATLAB chol decomposition)."""

    def __init__(self, L):
        self._lu = splu(sp.csc_matrix(L), permc_spec="MMD_AT_PLUS_A")

    def solve(self, rhs):
        return self._lu.solve(np.asarray(rhs, dtype=float))


def tornado_build(c):
    c = copy_config(c)
    # Older saved free-slip runs do not contain this configuration field.
    for name, default in (
        ("groundBC", "free-slip"),
        ("inletProfile", "constant"),
        ("udfLengthScale", 0.01),
        ("udfVelocityScale", 0.01),
        ("udfReferenceHeight", 20.0),
    ):
        if not hasattr(c, name):
            setattr(c, name, default)
    assert c.groundBC in ("free-slip", "no-slip"), "groundBC must be free-slip or no-slip."
    assert c.urIn < 0 and c.uzIn == 0, "This draft expects inward radial inflow and zero axial inlet speed."
    assert 0 < c.h < c.H and 0 < c.r0 < c.R
    assert c.Nz >= 4 and c.Nr >= 4 and c.nu >= 0 and c.rho > 0
    nz, nr = int(c.Nz), int(c.Nr)
    dr = c.R / nr
    zf, z, dzCell, isUniform = tornado_axial_grid(c)
    dz = np.min(dzCell)
    assert abs(c.r0 / dr - round(c.r0 / dr)) < 1e-10, "Choose Nr so r0 lies on a radial cell face."

    m = SimpleNamespace()
    m.c = c
    m.dz = dz
    m.dzCell = dzCell
    m.isUniformZ = isUniform
    m.dr = dr
    m.z = z
    m.r = (np.arange(1, nr + 1) - 0.5) * dr
    m.zf = zf
    m.rf = np.arange(nr + 1) * dr
    if isUniform:
        m.zDual = np.concatenate([[0.5 * dz], np.full(nz - 1, dz), [0.5 * dz]])
        m.zLowerWeight = 0.5 * np.ones(nz + 1)
    else:
        m.zDual = np.concatenate([[0.5 * dzCell[0]], np.diff(z), [0.5 * dzCell[-1]]])
        m.zLowerWeight = np.concatenate([[0.5], dzCell[1:] / (dzCell[:-1] + dzCell[1:]), [0.5]])
    m.inlet = m.z < c.h
    m.outlet = m.r < c.r0

    free = np.zeros((nz + 1, nr), dtype=bool)
    free[1:nz, :] = True
    free[nz, m.outlet] = True
    m.U = _assign_ids(free, 0)
    m.nuDof = int(free.sum())
    free = np.zeros((nz, nr + 1), dtype=bool)
    free[:, 1:nr] = True
    m.V = _assign_ids(free, m.nuDof)
    m.nq = m.nuDof + int(free.sum())
    m.np = nz * nr
    m.W = (m.nq + np.arange(m.np)).reshape((nz, nr), order="F")
    m.ny = m.nq + m.np
    m.cell = np.arange(m.np).reshape((nz, nr), order="F")
    m.ub = np.zeros((nz + 1, nr))
    m.vb = np.zeros((nz, nr + 1))
    inletUr, inletSwirl, inletUz = tornado_inlet_profile(c, m.z[m.inlet])
    assert np.all(inletUr < 0) and np.all(inletUz == 0), "This inlet requires inward radial flow and zero axial speed."
    m.vb[m.inlet, nr] = inletUr
    m.inletSwirl = np.zeros(nz)
    m.inletSwirl[m.inlet] = inletSwirl
    m.inletFlow = -2 * np.pi * c.R * np.sum(inletUr * dzCell[m.inlet])

    # D is the cylindrical finite-volume divergence, including prescribed flux d.
    ii, jj, vv = [], [], []
    m.d = np.zeros(m.np)

    def add(row, col, value, boundary):
        if col < 0:
            m.d[row] += value * boundary
        else:
            ii.append(row)
            jj.append(col)
            vv.append(value)

    for rc in range(nr):
        for zc in range(nz):
            row = m.cell[zc, rc]
            radius = m.r[rc]
            add(row, m.U[zc + 1, rc], 1 / dzCell[zc], m.ub[zc + 1, rc])
            add(row, m.U[zc, rc], -1 / dzCell[zc], m.ub[zc, rc])
            add(row, m.V[zc, rc + 1], m.rf[rc + 1] / (radius * dr), m.vb[zc, rc + 1])
            add(row, m.V[zc, rc], -m.rf[rc] / (radius * dr), m.vb[zc, rc])
    m.D = sp.csr_matrix((vv, (ii, jj)), shape=(m.np, m.nq))

    # C=-grad(p). Internal pressure differences are centred; outlet pressure=0
    # is imposed at a half-cell distance. All fixed-normal-velocity faces have
    # zero pressure-correction flux. No extra pressure gauge is needed.
    ii, jj, vv = [], [], []

    def put(a, b, v):
        ii.append(a)
        jj.append(b)
        vv.append(v)

    for rc in range(nr):
        for zc in range(1, nz):
            face = m.U[zc, rc]
            put(face, m.cell[zc - 1, rc], 1 / m.zDual[zc])
            put(face, m.cell[zc, rc], -1 / m.zDual[zc])
        if m.outlet[rc]:
            put(m.U[nz, rc], m.cell[nz - 1, rc], 2 / dzCell[-1])
    for rc in range(1, nr):
        for zc in range(nz):
            face = m.V[zc, rc]
            put(face, m.cell[zc, rc - 1], 1 / dr)
            put(face, m.cell[zc, rc], -1 / dr)
    m.C = sp.csr_matrix((vv, (ii, jj)), shape=(m.nq, m.np))
    m.volume = np.outer(dzCell, m.r) * dr  # omit common 2*pi in pressure weighting
    m.vol = m.volume.ravel(order="F")
    m.mass = sp.diags(m.vol, format="csr")
    m.L = (m.mass @ (m.D @ m.C)).tocsr()
    asym = spnorm(m.L - m.L.T) / spnorm(m.L)
    assert asym < 1e-12, "Pressure operator must be symmetric in cylindrical weights."
    m.L = (0.5 * (m.L + m.L.T)).tocsc()  # remove only floating-point asymmetry before factorizing
    m.pressureSolve = _PressureSolver(m.L)
    m.Dy = sp.hstack([m.D, sp.csr_matrix((m.np, m.np))], format="csr")
    m.Cy = sp.vstack([m.C, sp.csr_matrix((m.np, m.np))], format="csr")

    # Derivative/laplacian matrices include affine boundary contributions.
    m.opU = _spatial(m, "U")
    m.opV = _spatial(m, "V")
    m.opW = _spatial(m, "W")

    # Interpolate transported cell swirl to radial velocity faces. At reference
    # N=1, (frozen w at face)*interpolated w / r is the centrifugal acceleration.
    ii, jj, vv = [], [], []
    m.rV = np.zeros(m.nq - m.nuDof)
    for rc in range(1, nr):
        for zc in range(nz):
            row = m.V[zc, rc] - m.nuDof
            m.rV[row] = m.rf[rc]
            put(row, m.cell[zc, rc - 1], 0.5)
            put(row, m.cell[zc, rc], 0.5)
    m.wToV = sp.csr_matrix((vv, (ii, jj)), shape=(m.nq - m.nuDof, m.np))
    m.wToV.sort_indices()

    _build_operator_pattern(m)
    return m


def _neighbor(m, kind, i, j, di, dj, offset):
    """Return ((column, coefficient) or None, boundary value) for one stencil neighbour."""
    c = m.c
    ids = getattr(m, kind)
    ip, jp = i + di, j + dj
    if 0 <= ip < ids.shape[0] and 0 <= jp < ids.shape[1]:
        dof = ids[ip, jp]
        if dof >= 0:
            return (dof - offset, 1.0), 0.0
        return None, (m.vb[ip, jp] if kind == "V" else 0.0)
    # Tangential free slip at closed axial cap, and zero axial
    # derivative at outlet. Axial normal velocity uses an extrapolated
    # predictor outside its open cap. Axis: u_z even, u_theta odd.
    me = ids[i, j] - offset
    a, b = (me, 1.0), 0.0
    # V and W lie half a cell above the ground. Odd ghost reflection
    # enforces zero tangential wall values there. U already has an
    # explicitly eliminated zero normal velocity on the ground face.
    if di == -1 and ip < 0 and kind != "U" and c.groundBC == "no-slip":
        a = (me, -1.0)
    if dj != 0 and kind != "V":
        if jp < 0:
            if kind == "W":
                a = (me, -1.0)
        elif m.inlet[min(i, c.Nz - 1)]:
            a = (me, -1.0)
            if kind == "W":
                b = 2 * m.inletSwirl[i]
    return a, b


def _spatial(m, kind):
    ids = getattr(m, kind)
    offset = {"U": 0, "V": m.nuDof, "W": m.nq}[kind]
    # Column-major order of free entries, matching MATLAB find().
    iz, jr = np.nonzero(ids.T >= 0)[::-1]
    rows = ids[iz, jr] - offset
    n = rows.size
    assert np.array_equal(rows, np.arange(n))
    dz, dr, nz = m.dz, m.dr, m.c.Nz
    dzCell, z = m.dzCell, m.z
    # Each row: column -> [zm, zp, rm, rp, lap] coefficients on a shared pattern.
    entries = [dict() for _ in range(n)]
    bzP = np.zeros(n)
    bzM = np.zeros(n)
    brP = np.zeros(n)
    brM = np.zeros(n)
    bl = np.zeros(n)
    rad = np.zeros(n)
    invDz = np.zeros(n)
    ZM, ZP, RM, RP, LAP = range(5)

    def acc(row, term, comp, scale):
        if term is None:
            return
        col, coef = term
        slot = entries[row].setdefault(col, [0.0] * 5)
        slot[comp] += coef * scale

    for k in range(n):
        i, j, row = iz[k], jr[k], rows[k]
        rad[row] = m.rf[j] if kind == "V" else m.r[j]
        self = (row, 1.0)
        a, b = _neighbor(m, kind, i, j, 1, 0, offset)
        aa, bb = _neighbor(m, kind, i, j, -1, 0, offset)
        if m.isUniformZ:
            dp = dm = axialVolume = dz
        elif kind == "U":
            # Face i sits between cells i-1 (below) and i (above).
            dp = dzCell[min(i, nz - 1)]
            dm = dzCell[max(0, i - 1)]
            axialVolume = 0.5 * (dp + dm)
        else:
            dp = z[i + 1] - z[i] if i < nz - 1 else dzCell[i]
            dm = z[i] - z[i - 1] if i > 0 else dzCell[i]
            axialVolume = dzCell[i]
        invDz[row] = max(1 / dp, 1 / dm)
        acc(row, a, ZP, 1 / dp)
        acc(row, self, ZP, -1 / dp)
        bzP[row] = b / dp
        acc(row, self, ZM, 1 / dm)
        acc(row, aa, ZM, -1 / dm)
        bzM[row] = -bb / dm
        if m.isUniformZ:
            acc(row, a, LAP, 1 / dz**2)
            acc(row, self, LAP, -2 / dz**2)
            acc(row, aa, LAP, 1 / dz**2)
            bl[row] = (b + bb) / dz**2
        else:
            acc(row, a, LAP, 1 / (dp * axialVolume))
            acc(row, aa, LAP, 1 / (dm * axialVolume))
            acc(row, self, LAP, -(1 / dp + 1 / dm) / axialVolume)
            bl[row] = (b / dp + bb / dm) / axialVolume
        a, b = _neighbor(m, kind, i, j, 0, 1, offset)
        aa, bb = _neighbor(m, kind, i, j, 0, -1, offset)
        acc(row, a, RP, 1 / dr)
        acc(row, self, RP, -1 / dr)
        brP[row] = b / dr
        acc(row, self, RM, 1 / dr)
        acc(row, aa, RM, -1 / dr)
        brM[row] = -bb / dr
        cp = (rad[row] + dr / 2) / (rad[row] * dr**2)
        cm = (rad[row] - dr / 2) / (rad[row] * dr**2)
        acc(row, a, LAP, cp)
        acc(row, aa, LAP, cm)
        acc(row, self, LAP, -(cp + cm))
        bl[row] += cp * b + cm * bb
        if kind != "U":
            acc(row, self, LAP, -1 / rad[row] ** 2)

    o = SimpleNamespace(
        kind=kind,
        rows=rows,
        iz=iz,
        jr=jr,
        rad=rad,
        invDz=invDz,
        zLowerWeight=m.zLowerWeight[iz],
        bzp=bzP,
        bzm=bzM,
        brp=brP,
        brm=brM,
        blap=bl,
    )
    counts = np.array([len(e) for e in entries])
    o.indptr = np.concatenate([[0], np.cumsum(counts)])
    o.indices = np.concatenate([np.array(sorted(e), dtype=np.int64) for e in entries])
    data = np.array([e[col] for e in entries for col in sorted(e)])
    o.patternRows = np.repeat(np.arange(n), counts)
    o.data = {name: data[:, comp].copy() for comp, name in enumerate(("zm", "zp", "rm", "rp", "lap"))}
    o.diagPos = np.array([o.indptr[r] + np.searchsorted(o.indices[o.indptr[r] : o.indptr[r + 1]], r) for r in range(n)])
    for name, values in o.data.items():
        # Copy: eliminate_zeros compacts its arrays in place, and the pattern is shared.
        M = sp.csr_matrix((values.copy(), o.indices.copy(), o.indptr.copy()), shape=(n, n))
        M.eliminate_zeros()
        setattr(o, name, M)
    return o


def _build_operator_pattern(m):
    """Fixed CSR pattern of the full predictor H, so each refresh only recomputes data."""
    oU, oV, oW, w = m.opU, m.opV, m.opW, m.wToV
    nV = m.nq - m.nuDof
    rows = np.concatenate(
        [
            oU.patternRows,
            m.nuDof + oV.patternRows,
            m.nuDof + np.repeat(np.arange(nV), np.diff(w.indptr)),
            m.nq + oW.patternRows,
        ]
    )
    cols = np.concatenate([oU.indices, m.nuDof + oV.indices, m.nq + w.indices, m.nq + oW.indices])
    perm = np.lexsort((cols, rows))
    m.Hperm = perm
    m.Hindices = cols[perm]
    m.Hindptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=m.ny))])
