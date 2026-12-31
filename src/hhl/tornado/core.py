"""Fields, projection, error norm, transport sampling and the frozen momentum operator.

Ports of tornado_fields.m, tornado_project.m, tornado_homogeneous_projection.m,
tornado_error.m, tornado_transport_samples.m, tornado_operator.m and
tornado_marching_rhs.m.
"""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

KINDS = ("U", "V", "W")


def tornado_fields(m, y):
    """Recover staggered arrays and collocated plotting fields."""
    f = SimpleNamespace()
    f.uz = m.ub.copy()
    mask = m.U >= 0
    f.uz[mask] = y[m.U[mask]]
    f.ur = m.vb.copy()
    mask = m.V >= 0
    f.ur[mask] = y[m.V[mask]]
    f.utheta = y[m.nq :].reshape((m.c.Nz, m.c.Nr), order="F")
    f.uzCell = 0.5 * (f.uz[:-1, :] + f.uz[1:, :])
    f.urCell = 0.5 * (f.ur[:, :-1] + f.ur[:, 1:])
    return f


def tornado_project(m, predictor):
    """Enforce D*q+d=0 with a compatible cylindrical projection.

    pi is kinematic pressure impulse; p(Pa)=rho*pi/dt for a momentum step.
    At initialization pi only constructs a compatible velocity, not pressure.
    """
    rhs = -m.mass @ (m.Dy @ predictor + m.d)
    pi = m.pressureSolve.solve(rhs)
    y = predictor + m.Cy @ pi
    return y, pi


def tornado_homogeneous_projection(m, X):
    """Linear pressure projection of increments (no boundary flux)."""
    impulse = m.pressureSolve.solve(-m.mass @ (m.Dy @ X))
    return X + m.Cy @ impulse


def tornado_error(m, y, ref):
    """Cylindrical volume-weighted relative velocity L2 error."""
    a = tornado_fields(m, y)
    b = tornado_fields(m, ref)
    err = (a.uzCell - b.uzCell) ** 2 + (a.urCell - b.urCell) ** 2 + (a.utheta - b.utheta) ** 2
    base = b.uzCell**2 + b.urCell**2 + b.utheta**2
    return np.sqrt(
        np.sum(m.vol * err.ravel(order="F")) / max(np.sum(m.vol * base.ravel(order="F")), np.finfo(float).eps)
    )


def weighted_velocity(m, y):
    """sqrt(volume)-weighted collocated [uz; ur; utheta], the norm used by every error metric."""
    f = tornado_fields(m, y)
    w = np.sqrt(m.vol)
    F = lambda a: a.ravel(order="F")
    return np.concatenate([w * F(f.uzCell), w * F(f.urCell), w * F(f.utheta)])


def _sample(m, f, o):
    """Transport velocities (axial u, radial v) at the DOF locations of operator o."""
    nz, nr = m.c.Nz, m.c.Nr
    i, j = o.iz, o.jr
    if o.kind == "U":
        u = f.uz[i, j]
        im = np.maximum(0, i - 1)
        ip = np.minimum(nz - 1, i)
        lo = f.ur[im, j] + f.ur[im, j + 1]
        hi = f.ur[ip, j] + f.ur[ip, j + 1]
        if m.isUniformZ:
            v = 0.25 * (lo + hi)
        else:
            t = o.zLowerWeight
            v = 0.5 * (t * lo + (1 - t) * hi)
    elif o.kind == "V":
        jm = np.maximum(0, j - 1)
        jp = np.minimum(nr - 1, j)
        u = 0.25 * (f.uz[i, jm] + f.uz[i + 1, jm] + f.uz[i, jp] + f.uz[i + 1, jp])
        v = f.ur[i, j]
    else:
        u = f.uzCell[i, j]
        v = f.urCell[i, j]
    return u, v


def tornado_transport_samples(m, y):
    """Advecting velocities on each component grid: {'U','V','W'} -> (.u axial, .v radial)."""
    f = tornado_fields(m, y)
    samples = {}
    for kind in KINDS:
        u, v = _sample(m, f, getattr(m, "op" + kind))
        samples[kind] = SimpleNamespace(u=u, v=v)
    return samples


def _split(m, y):
    return y[: m.nuDof], y[m.nuDof : m.nq], y[m.nq :]


def _upwind_parts(u, v, mask=None):
    """Positive/negative parts; a fixed branch mask overrides the sign test."""
    if mask is None:
        return np.maximum(u, 0), np.minimum(u, 0), np.maximum(v, 0), np.minimum(v, 0)
    return u * mask.u, u * ~mask.u, v * mask.v, v * ~mask.v


def _transport(m, o, u, v, mask=None):
    """Upwind advection plus viscosity: data on o's fixed pattern, and affine forcing."""
    up, un, vp, vn = _upwind_parts(u, v, mask)
    r = o.patternRows
    d = o.data
    data = -up[r] * d["zm"] - un[r] * d["zp"] - vp[r] * d["rm"] - vn[r] * d["rp"] + m.c.nu * d["lap"]
    g = -up * o.bzm - un * o.bzp - vp * o.brm - vn * o.brp + m.c.nu * o.blap
    return data, g


def _rate(m, samples, w):
    a, b, c = samples["U"], samples["V"], samples["W"]
    adv = max(
        np.max(np.abs(a.u) * m.opU.invDz + np.abs(a.v) / m.dr),
        np.max(np.abs(b.u) * m.opV.invDz + np.abs(b.v) / m.dr),
        np.max(np.abs(c.u) * m.opW.invDz + np.abs(c.v) / m.dr),
    )
    geom = max(np.max(np.abs(c.v / m.opW.rad)), np.max(np.abs(w / m.opW.rad)))
    # Conservative diagnostic, including explicit geometry/diffusion rates.
    rate = adv + 2 * geom + 2 * m.c.nu * (1 / m.dz**2 + 4 / m.dr**2)
    if m.c.groundBC == "no-slip":
        # Extra conservative margin for the odd tangential ground ghosts.
        rate += 2 * m.c.nu / m.dz**2
    return SimpleNamespace(rate=rate, advectiveRate=adv)


def tornado_operator(m, yFrozen, branch=None):
    """Affine frozen momentum predictor y'=H*y+b.

    Freezes both meridional transport and the coefficients of the cylindrical
    swirl products. At N=1 every coefficient is refreshed each Euler step.
    Radial centrifugal term: +V_theta*u_theta/r.
    Swirl geometric term: -V_r*u_theta/r.
    branch (optional) fixes the upwind direction per DOF: {'U','V','W'} -> masks .u, .v.
    """
    s = tornado_transport_samples(m, yFrozen)
    mask = (lambda k: branch[k]) if branch is not None else (lambda k: None)
    Hu, fu = _transport(m, m.opU, s["U"].u, s["U"].v, mask("U"))
    Hv, fv = _transport(m, m.opV, s["V"].u, s["V"].v, mask("V"))
    Hw, fw = _transport(m, m.opW, s["W"].u, s["W"].v, mask("W"))
    Hw[m.opW.diagPos] -= s["W"].v / m.opW.rad
    utheta = yFrozen[m.nq :]
    scale = (m.wToV @ utheta) / m.rV
    centr = scale[np.repeat(np.arange(m.wToV.shape[0]), np.diff(m.wToV.indptr))] * m.wToV.data
    data = np.concatenate([Hu, Hv, centr, Hw])[m.Hperm]
    H = sp.csr_matrix((data, m.Hindices, m.Hindptr), shape=(m.ny, m.ny))
    b = np.concatenate([fu, fv, fw])
    return H, b, _rate(m, s, utheta)


def _stencil_action(m, o, uz, ur, x, mask=None):
    up, un, vp, vn = _upwind_parts(uz, ur, mask)
    return (
        -up * (o.zm @ x + o.bzm)
        - un * (o.zp @ x + o.bzp)
        - vp * (o.rm @ x + o.brm)
        - vn * (o.rp @ x + o.brp)
        + m.c.nu * (o.lap @ x + o.blap)
    )


def tornado_marching_rhs(m, y):
    """N=1 momentum action H(y)*y+b(y) without assembling H. Returns (rhs, stability, fields)."""
    f = tornado_fields(m, y)
    s = {}
    for kind in KINDS:
        u, v = _sample(m, f, getattr(m, "op" + kind))
        s[kind] = SimpleNamespace(u=u, v=v)
    u, v, w = _split(m, y)
    du = _stencil_action(m, m.opU, s["U"].u, s["U"].v, u)
    dv = _stencil_action(m, m.opV, s["V"].u, s["V"].v, v)
    dw = _stencil_action(m, m.opW, s["W"].u, s["W"].v, w)
    wf = m.wToV @ w
    dv = dv + wf * wf / m.rV
    dw = dw - s["W"].v * w / m.opW.rad
    return np.concatenate([du, dv, dw]), _rate(m, s, w), f
