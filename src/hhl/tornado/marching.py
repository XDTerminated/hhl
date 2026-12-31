"""Restartable marching: frozen and implicit predictors, absolute-time continuation runs.

Ports of tornado_frozen_marching_context.m, tornado_frozen_marching_rhs.m,
tornado_predictor_blocks.m, tornado_implicit_context.m, tornado_implicit_predictor.m,
tornado_increment_sampling.m, run_tornado_continuation.m and run_tornado_implicit.m.
"""

import os
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .core import (
    KINDS,
    _rate,
    _split,
    _stencil_action,
    tornado_error,
    tornado_fields,
    tornado_marching_rhs,
    tornado_project,
    tornado_transport_samples,
)
from .io import savemat_struct


class ContinuationRateError(RuntimeError):
    """Raised when the explicit rate safeguard trips; .run holds the partial trajectory."""

    def __init__(self, message, run):
        super().__init__(message)
        self.run = run


def tornado_frozen_marching_context(m, y):
    """Coefficients for the original frozen predictor."""
    ctx = SimpleNamespace(samples=tornado_transport_samples(m, y))
    w = y[m.nq :]
    ctx.wFace = m.wToV @ w
    ctx.rate = _rate(m, ctx.samples, w).rate
    return ctx


def tornado_frozen_marching_rhs(m, y, ctx):
    """Exact H(yFrozen)*y+b(yFrozen), without assembly."""
    values = _split(m, y)
    out = [
        _stencil_action(m, getattr(m, "op" + k), ctx.samples[k].u, ctx.samples[k].v, x) for k, x in zip(KINDS, values)
    ]
    out[1] = out[1] + ctx.wFace * (m.wToV @ values[2]) / m.rV
    out[2] = out[2] - ctx.samples["W"].v * values[2] / m.opW.rad
    return np.concatenate(out)


def tornado_predictor_blocks(m, yFrozen):
    """Same frozen H,b in scalar transport blocks: H=[HU,0,0;0,HV,C;0,0,HW]."""
    sample = tornado_frozen_marching_context(m, yFrozen)
    blocks = SimpleNamespace(rate=sample.rate, samples=sample.samples)
    for name in KINDS:
        o = getattr(m, "op" + name)
        s = sample.samples[name]
        up = np.maximum(s.u, 0)
        un = np.minimum(s.u, 0)
        vp = np.maximum(s.v, 0)
        vn = np.minimum(s.v, 0)
        H = -sp.diags(up) @ o.zm - sp.diags(un) @ o.zp - sp.diags(vp) @ o.rm - sp.diags(vn) @ o.rp + m.c.nu * o.lap
        b = -up * o.bzm - un * o.bzp - vp * o.brm - vn * o.brp + m.c.nu * o.blap
        if name == "W":
            H = H - sp.diags(s.v / o.rad)
        setattr(blocks, "H" + name, H.tocsr())
        setattr(blocks, "b" + name, b)
    blocks.centrifugalCoefficient = sample.wFace / m.rV
    return blocks


def tornado_implicit_context(m, yFrozen):
    """Factor I-dt*H once per frozen interval (three scalar blocks)."""
    timer = time.perf_counter()
    ctx = tornado_predictor_blocks(m, yFrozen)
    dt = m.c.dt
    for kind in KINDS:
        H = getattr(ctx, "H" + kind)
        setattr(ctx, "M" + kind, (sp.eye(H.shape[0]) - dt * H).tocsc())
    ctx.assemblySeconds = time.perf_counter() - timer
    timer = time.perf_counter()
    for kind in KINDS:
        setattr(ctx, "solve" + kind, splu(getattr(ctx, "M" + kind)))
    ctx.factorSeconds = time.perf_counter() - timer
    return ctx


def tornado_implicit_predictor(m, y, ctx, checkResidual=False):
    """Exact block triangular solution of (I-dt*H) y* = y + dt*b."""
    dt = m.c.dt
    u, v, w = _split(m, y)
    ru = u + dt * ctx.bU
    rw = w + dt * ctx.bW
    rv = v + dt * ctx.bV
    us = ctx.solveU.solve(ru)
    ws = ctx.solveW.solve(rw)
    coupling = dt * ctx.centrifugalCoefficient * (m.wToV @ ws)
    vs = ctx.solveV.solve(rv + coupling)
    residual = np.nan
    if checkResidual:
        defect = np.concatenate([ctx.MU @ us - ru, ctx.MV @ vs - rv - coupling, ctx.MW @ ws - rw])
        residual = np.linalg.norm(defect) / max(np.linalg.norm(np.concatenate([ru, rv, rw])), np.finfo(float).eps)
    return np.concatenate([us, vs, ws]), residual


def tornado_increment_sampling(m):
    """Sparse homogeneous velocity interpolation maps (fixed boundary increments are zero).

    Ordering matches tornado_transport_samples: maps[kind].u @ x is the axial
    transport-velocity increment at kind's DOFs, .v the radial one.
    """
    nz, nr = m.c.Nz, m.c.Nr
    maps = {}
    for kind in KINDS:
        o = getattr(m, "op" + kind)
        i, j = o.iz, o.jr
        n = o.rows.size

        def build(ids, weights):
            ids = np.atleast_2d(ids.T).T if ids.ndim == 1 else ids
            weights = np.broadcast_to(weights, ids.shape)
            rows = np.repeat(o.rows[:, None], ids.shape[1], axis=1)
            active = ids >= 0
            return sp.csr_matrix((weights[active], (rows[active], ids[active])), shape=(n, m.ny))

        if kind == "U":
            u = build(m.U[i, j][:, None], 1.0)
            im = np.maximum(0, i - 1)
            ip = np.minimum(nz - 1, i)
            ids = np.column_stack([m.V[im, j], m.V[im, j + 1], m.V[ip, j], m.V[ip, j + 1]])
            if m.isUniformZ:
                weights = 0.25 * np.ones(ids.shape)
            else:
                t = o.zLowerWeight[:, None]
                weights = 0.5 * np.hstack([t, t, 1 - t, 1 - t])
            v = build(ids, weights)
        elif kind == "V":
            jm = np.maximum(0, j - 1)
            jp = np.minimum(nr - 1, j)
            ids = np.column_stack([m.U[i, jm], m.U[i + 1, jm], m.U[i, jp], m.U[i + 1, jp]])
            u = build(ids, 0.25)
            v = build(m.V[i, j][:, None], 1.0)
        else:
            u = build(np.column_stack([m.U[i, j], m.U[i + 1, j]]), 0.5)
            v = build(np.column_stack([m.V[i, j], m.V[i, j + 1]]), 0.5)
        maps[kind] = SimpleNamespace(u=u, v=v)
    return maps


def _opts(opts, **defaults):
    opts = SimpleNamespace(**vars(opts)) if opts is not None else SimpleNamespace()
    for k, v in defaults.items():
        if not hasattr(opts, k):
            setattr(opts, k, v)
    return opts


def _save(run, outputFile):
    if outputFile:
        savemat_struct(outputFile, run=run)


def _checkpoint(outputFile, **fields):
    if outputFile:
        savemat_struct(outputFile + ".checkpoint.mat", checkpoint=SimpleNamespace(**fields))


# Resume support: a run with an outputFile saves itself to <outputFile>.partial.mat about every
# PARTIAL_SAVE_SECONDS of wall time, at a snapshot. Calling the same run again returns a finished
# output as is, or continues from the partial one. Restarting from a saved state is exact.
PARTIAL_SAVE_SECONDS = 600.0


def _existing_run(outputFile, y0, **expect):
    """(finished run or None, partial run to resume or None) for this outputFile and these settings."""
    if not outputFile:
        return None, None
    from .perturbation import load_run

    for path, status in ((outputFile, "complete"), (outputFile + ".partial.mat", "partial")):
        if not os.path.isfile(path):
            continue
        try:
            run = load_run(os.path.dirname(path), os.path.basename(path))
        except Exception:  # an unreadable file (e.g. a save cut off mid-write) is ignored
            continue
        value = lambda k: getattr(run, k) if hasattr(run, k) else getattr(run.config, k)
        same = (
            str(run.status) == status
            and all(abs(float(value(k)) - float(v)) < 1e-9 for k, v in expect.items())
            and np.linalg.norm(np.ravel(run.initialVelocity) - y0) <= 1e-14 * max(np.linalg.norm(y0), 1e-300)
        )
        if same:
            return (run, None) if status == "complete" else (None, run)
    return None, None


def _restore(run, partial, arrays, scalars):
    for name in arrays:
        setattr(run, name, np.asarray(getattr(partial, name), dtype=float).reshape(getattr(run, name).shape))
    for name in scalars:
        setattr(run, name, type(getattr(run, name))(getattr(partial, name)))
    return int(partial.count)


def _save_partial(run, outputFile, count, total, lastSave):
    if outputFile and count < total - 1 and time.perf_counter() - lastSave >= PARTIAL_SAVE_SECONDS:
        run.count = count
        status = run.status
        run.status = "partial"
        savemat_struct(outputFile + ".partial.mat", run=run)
        run.status = status
        return time.perf_counter()
    return lastSave


def _finish(run, outputFile):
    _save(run, outputFile)
    if outputFile and os.path.isfile(outputFile + ".partial.mat"):
        os.remove(outputFile + ".partial.mat")


def run_tornado_continuation(m, y0, startTime, endTime, N, opts=None, reference=None, quiet=False):
    """Absolute-time restart of reference (N=1) or frozen (N>1) marching."""
    opts = _opts(opts, snapshotSeconds=1.0, progressSeconds=20.0, outputFile="")
    dt = m.c.dt
    nt = int(round((endTime - startTime) / dt))
    assert nt >= 1 and abs(startTime + nt * dt - endTime) < 1e-8
    assert round(startTime / dt) % N == 0, "Restart must align with the frozen-window boundary."
    stride = int(round(opts.snapshotSeconds / dt))
    assert abs(stride * dt - opts.snapshotSeconds) < 1e-10
    saveSteps = np.unique(np.concatenate([np.arange(0, nt + 1, stride), [nt]]))
    done, partial = _existing_run(opts.outputFile, y0, startTime=startTime, endTime=endTime, N=N, dt=dt)
    if done is not None:
        if not quiet:
            print(f"Already complete: {os.path.normpath(opts.outputFile)}", flush=True)
        return done
    cfg = SimpleNamespace(**vars(m.c))
    cfg.T = endTime
    run = SimpleNamespace(config=cfg, startTime=startTime, endTime=endTime, N=N)
    run.snapshotSteps = int(round(startTime / dt)) + saveSteps
    run.t = startTime + saveSteps * dt
    run.snapshots = np.zeros((m.ny, saveSteps.size))
    run.pressureSnapshots = np.zeros((m.np, saveSteps.size))
    names = [
        "maxSwirl",
        "kineticEnergy",
        "pressureMin",
        "pressureMax",
        "divergenceInf",
        "fluxRelativeError",
        "backflowFraction",
        "snapshotError",
    ]
    for name in names:
        setattr(run, name, np.zeros(saveSteps.size))
    run.initialVelocity = y0
    run.inletFlow = m.inletFlow
    run.maximumRateDt = 0.0
    run.status = "running"
    state = SimpleNamespace(y=y0.copy(), count=0)
    rhs, _, _ = tornado_marching_rhs(m, state.y)
    _, impulse = tornado_project(m, state.y + dt * rhs)

    def record(impulse):
        y = state.y
        k = state.count
        f = tornado_fields(m, y)
        p = m.c.rho * impulse / dt
        run.snapshots[:, k] = y
        run.pressureSnapshots[:, k] = p
        run.maxSwirl[k] = np.max(np.abs(f.utheta))
        run.kineticEnergy[k] = (
            np.pi * m.c.rho * np.sum(m.vol * (f.uzCell**2 + f.urCell**2 + f.utheta**2).ravel(order="F"))
        )
        run.pressureMin[k] = np.min(p)
        run.pressureMax[k] = np.max(p)
        run.divergenceInf[k] = np.linalg.norm(m.Dy @ y + m.d, np.inf)
        qout = 2 * np.pi * np.sum(m.r[m.outlet] * f.uz[-1, m.outlet]) * m.dr
        run.fluxRelativeError[k] = abs(qout - m.inletFlow) / m.inletFlow
        run.backflowFraction[k] = np.mean(f.uz[-1, m.outlet] < -1e-10)
        if reference is not None:
            index = int(np.argmin(np.abs(reference.t - run.t[k])))
            assert abs(reference.t[index] - run.t[k]) < 1e-8
            run.snapshotError[k] = tornado_error(m, y, reference.snapshots[:, index])

    record(impulse)
    start = 0
    if partial is not None:
        state.count = _restore(run, partial, ["snapshots", "pressureSnapshots"] + names, ["maximumRateDt"])
        state.y = run.snapshots[:, state.count].copy()
        start = int(saveSteps[state.count])
        print(f"Resuming {os.path.basename(opts.outputFile)} from t={run.t[state.count]:g} s", flush=True)
    clock = lastSave = time.perf_counter()
    progress = max(1, int(round(opts.progressSeconds / dt)))
    for step in range(start + 1, nt + 1):
        y = state.y
        if N == 1:
            rhs, st, f = tornado_marching_rhs(m, y)
            rate = st.rate
        else:
            if (step - 1) % N == 0:
                ctx = tornado_frozen_marching_context(m, y)
            rhs = tornado_frozen_marching_rhs(m, y, ctx)
            rate = ctx.rate
            f = tornado_fields(m, y)
        current = np.max(np.abs(f.uzCell) / m.dzCell[:, None] + np.abs(f.urCell) / m.dr) + 2 * np.max(
            np.abs(f.utheta.ravel(order="F") / m.opW.rad)
        )
        cfl = dt * max(rate, current)
        run.maximumRateDt = max(run.maximumRateDt, cfl)
        if not np.isfinite(cfl) or cfl > m.c.cflLimit:
            run.status = "rate_limit"
            run.stoppedAt = startTime + (step - 1) * dt
            run.final = y
            keep = state.count + 1
            run.snapshots = run.snapshots[:, :keep]
            run.pressureSnapshots = run.pressureSnapshots[:, :keep]
            run.t = run.t[:keep]
            run.snapshotSteps = run.snapshotSteps[:keep]
            for name in names:
                setattr(run, name, getattr(run, name)[:keep])
            _save(run, opts.outputFile)
            raise ContinuationRateError(f"N={N} at t={run.stoppedAt:g}: rate*dt={cfl:g} exceeds {m.c.cflLimit:g}.", run)
        state.y, impulse = tornado_project(m, y + dt * rhs)
        assert np.all(np.isfinite(state.y)), "Nonfinite velocity in continuation."
        if state.count < saveSteps.size - 1 and step == saveSteps[state.count + 1]:
            state.count += 1
            record(impulse)
            lastSave = _save_partial(run, opts.outputFile, state.count, saveSteps.size, lastSave)
        if step % progress == 0:
            if not quiet:
                print(
                    f"Continuation N={N}: t={startTime + step * dt:g} / {endTime:g} s, "
                    f"max swirl {np.max(np.abs(state.y[m.nq :])):.6g}, rate*dt {cfl:.4g}",
                    flush=True,
                )
            _checkpoint(opts.outputFile, config=m.c, time=startTime + step * dt, N=N, y=state.y)
    run.seconds = time.perf_counter() - clock
    run.status = "complete"
    run.final = state.y
    run.pressure = m.c.rho * impulse / dt
    f = tornado_fields(m, state.y)
    run.finalFields = SimpleNamespace(uz=f.uz, ur=f.ur, utheta=f.utheta, uzCell=f.uzCell, urCell=f.urCell)
    _finish(run, opts.outputFile)
    return run


def run_tornado_implicit(m, y0, startTime, endTime, N, opts=None, quiet=False):
    """Frozen backward-Euler predictor, then the original projection.

    Explicit rate*dt is reported as a diagnostic, not imposed as an implicit limit.
    """
    opts = _opts(opts, snapshotSeconds=0.5, progressSeconds=5.0, outputFile="")
    dt = m.c.dt
    steps = int(round((endTime - startTime) / dt))
    assert abs(startTime + steps * dt - endTime) < 1e-8 and round(startTime / dt) % N == 0
    stride = int(round(opts.snapshotSeconds / dt))
    saveSteps = np.unique(np.concatenate([np.arange(0, steps + 1, stride), [steps]]))
    assert stride % N == 0, "Snapshots must fall on frozen-window boundaries."
    done, partial = _existing_run(opts.outputFile, y0, startTime=startTime, endTime=endTime, N=N, dt=dt)
    if done is not None:
        if not quiet:
            print(f"Already complete: {os.path.normpath(opts.outputFile)}", flush=True)
        return done
    cfg = SimpleNamespace(**vars(m.c))
    cfg.T = endTime
    run = SimpleNamespace(config=cfg, startTime=startTime, endTime=endTime, N=N, method="implicit")
    run.t = startTime + saveSteps * dt
    run.snapshotSteps = int(round(startTime / dt)) + saveSteps
    run.snapshots = np.zeros((m.ny, saveSteps.size))
    run.pressureSnapshots = np.zeros((m.np, saveSteps.size))
    names = ["maxSwirl", "kineticEnergy", "divergenceInf", "fluxRelativeError", "predictorResidual"]
    for name in names:
        setattr(run, name, np.zeros(saveSteps.size))
    run.maximumRateDt = 0.0
    run.assemblySeconds = 0.0
    run.factorSeconds = 0.0
    run.refreshes = 0
    run.initialVelocity = y0
    run.status = "running"
    state = SimpleNamespace(y=y0.copy(), count=0, residual=np.nan)
    rhs, _, _ = tornado_marching_rhs(m, state.y)
    _, impulse = tornado_project(m, state.y + dt * rhs)

    def record(impulse):
        y = state.y
        k = state.count
        f = tornado_fields(m, y)
        run.snapshots[:, k] = y
        run.pressureSnapshots[:, k] = m.c.rho * impulse / dt
        run.maxSwirl[k] = np.max(np.abs(f.utheta))
        run.predictorResidual[k] = state.residual
        run.kineticEnergy[k] = (
            np.pi * m.c.rho * np.sum(m.vol * (f.uzCell**2 + f.urCell**2 + f.utheta**2).ravel(order="F"))
        )
        run.divergenceInf[k] = np.linalg.norm(m.Dy @ y + m.d, np.inf)
        q = 2 * np.pi * np.sum(m.r[m.outlet] * f.uz[-1, m.outlet]) * m.dr
        run.fluxRelativeError[k] = abs(q - m.inletFlow) / m.inletFlow

    record(impulse)
    timer = lastSave = time.perf_counter()
    start = 0
    if partial is not None:
        state.count = _restore(
            run,
            partial,
            ["snapshots", "pressureSnapshots"] + names,
            ["maximumRateDt", "assemblySeconds", "factorSeconds", "refreshes"],
        )
        state.y = run.snapshots[:, state.count].copy()
        start = int(saveSteps[state.count])
        print(f"Resuming {os.path.basename(opts.outputFile)} from t={run.t[state.count]:g} s", flush=True)
    for k in range(start + 1, steps + 1):
        if (k - 1) % N == 0:
            ctx = tornado_implicit_context(m, state.y)
            run.assemblySeconds += ctx.assemblySeconds
            run.factorSeconds += ctx.factorSeconds
            run.refreshes += 1
        sampled = state.count < saveSteps.size - 1 and k == saveSteps[state.count + 1]
        predictor, state.residual = tornado_implicit_predictor(m, state.y, ctx, sampled)
        state.y, impulse = tornado_project(m, predictor)
        assert np.all(np.isfinite(state.y)), "Nonfinite implicit velocity."
        run.maximumRateDt = max(run.maximumRateDt, dt * ctx.rate)
        if sampled:
            assert state.residual < 1e-10, "Implicit predictor residual exceeds tolerance."
            state.count += 1
            record(impulse)
            lastSave = _save_partial(run, opts.outputFile, state.count, saveSteps.size, lastSave)
        if k % int(round(opts.progressSeconds / dt)) == 0:
            _checkpoint(opts.outputFile, config=m.c, time=startTime + k * dt, N=N, y=state.y)
            if not quiet:
                print(
                    f"Implicit dt={dt:g} N={N}: t={startTime + k * dt:g} / {endTime:g} s, "
                    f"wall {time.perf_counter() - timer:.1f} s, rate*dt {dt * ctx.rate:.4g}",
                    flush=True,
                )
    run.final = state.y
    f = tornado_fields(m, state.y)
    run.finalFields = SimpleNamespace(uz=f.uz, ur=f.ur, utheta=f.utheta, uzCell=f.uzCell, urCell=f.urCell)
    run.pressure = m.c.rho * impulse / dt
    run.status = "complete"
    run.seconds = time.perf_counter() - timer
    _finish(run, opts.outputFile)
    return run
