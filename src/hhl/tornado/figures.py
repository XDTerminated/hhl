"""Figures for the tornado studies (inlet/mesh, Carleman, perturbation, full scale).

Each function mirrors a MATLAB plotting routine and writes the same PNG name,
using the shared palette and style of plots.py.
"""

import os

import numpy as np

from .build import tornado_axial_grid, tornado_build, tornado_inlet_profile
from .core import tornado_fields
from .io import read_table, write_table
from .plots import AXIS, DIV, INK, INK2, MUTED, SEQ, SERIES, SURFACE, _field, _grid, _save, plt

Fv = lambda a: a.ravel(order="F")


def _lines(ax, x, ys, labels=None, title="", ylabel="", xlabel="", log=False, colors=None):
    ys = [np.asarray(y, dtype=float) for y in ys]
    for k, y in enumerate(ys):
        if log:
            y = np.where(y > 0, y, np.nan)
        ax.plot(x, y, color=(colors or SERIES)[k % len(SERIES)], lw=1.6, label=labels[k] if labels else None)
    if log:
        ax.set_yscale("log")
    if labels and len(ys) > 1:
        ax.legend(loc="best")
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    _grid(ax)


def _suptitle(fig, text):
    fig.suptitle(text, color=INK, fontweight="semibold")


def plot_inlet_profile(c, outputDir):
    """Continuous UDF inlet laws and the face-centre samples the solver applies."""
    os.makedirs(outputDir, exist_ok=True)
    z = np.unique(np.concatenate([np.linspace(0, c.h, 601), [c.udfReferenceHeight * c.udfLengthScale]]))
    z = z[z <= c.h]
    u, w, _ = tornado_inlet_profile(c, z)
    _, zc, _, _ = tornado_axial_grid(c)
    zs = zc[zc < c.h]
    us, ws, _ = tornado_inlet_profile(c, zs)
    fig, axs = plt.subplots(1, 2, figsize=(10, 6), constrained_layout=True)
    for ax, field, sample, const, name in (
        (axs[0], u, us, c.urIn, "Radial inlet velocity (m/s)"),
        (axs[1], w, ws, c.uthetaIn, "Tangential inlet velocity (m/s)"),
    ):
        ax.plot(field, z, color=SERIES[0], lw=1.8, label="UDF profile")
        ax.plot(sample, zs, "o", color=SERIES[0], mfc=SURFACE, ms=4.5, label="Applied face-centre samples")
        ax.plot([const, const], [0, c.h], color=SERIES[1], lw=1.4, label="Previous constant value")
        ax.set_xlabel(name)
        ax.set_ylabel("Height, z (m)")
        ax.set_ylim(0, c.h)
        _grid(ax)
        ax.legend(loc="best")
    _suptitle(fig, "Scaled UDF inlet: radial and tangential components; axial inlet velocity = 0")
    _save(fig, os.path.join(outputDir, "inlet_profiles.png"))


def plot_ground_mesh(c, outputDir):
    """Axial spacing of the ground-refined mesh and the lower inner mesh lines."""
    zf, z, dz, _ = tornado_axial_grid(c)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 6.5), constrained_layout=True)
    ax = axs[0]
    ax.plot(dz, z, color=SERIES[0], lw=1.8, label="Ground refined")
    ax.plot([c.H / c.Nz] * 2, [0, c.H], color=MUTED, lw=1.4, label="Uniform baseline")
    ax.axhline(c.h, color=AXIS, lw=1)
    ax.annotate(
        "inlet top",
        (ax.get_xlim()[1], c.h),
        xytext=(-4, 3),
        textcoords="offset points",
        ha="right",
        color=INK2,
        fontsize=8,
    )
    ax.set_ylim(0, c.H)
    ax.set_xlabel("Axial cell width, Δz (m)")
    ax.set_ylabel("Height, z (m)")
    ax.set_title("Axial spacing", loc="left")
    _grid(ax)
    ax.legend(loc="best")
    ax = axs[1]
    top = 3 * c.H / 11
    right = 2 * c.R / 8
    for h in zf[zf <= top]:
        ax.plot([0, right], [h, h], color=SERIES[0], lw=0.6, alpha=0.7)
    for r in np.arange(0, right + 1e-9, c.R / c.Nr):
        ax.plot([r, r], [0, top], color=SERIES[0], lw=0.6, alpha=0.7)
    ax.set_aspect("equal")
    ax.set_xlim(0, right)
    ax.set_ylim(0, top)
    ax.set_xlabel("r (m)")
    ax.set_ylabel("z (m)")
    ax.set_title("Lower inner mesh", loc="left")
    _save(fig, os.path.join(outputDir, "ground_refined_mesh.png"))


def plot_carleman_comparison(study, outputDir):
    """Error of each Carleman order against the upwind NS reference and the fixed-branch model."""
    h = study.history
    orders = study.options.orders
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, key, title in (
        (axs[0], "ErrorAgainstUpwindNS", "Against original upwind NS reference"),
        (axs[1], "ErrorAgainstBranchModel", "Against nonlinear fixed-stencil branch"),
    ):
        sel = [np.asarray(h.CarlemanOrder) == p for p in orders]
        _lines(
            ax,
            np.asarray(h.ElapsedTime_s)[sel[0]],
            [np.maximum(np.asarray(getattr(h, key))[s], 1e-16) for s in sel],
            [f"Order {p}" for p in orders],
            title,
            "Relative velocity L2 difference",
            f"Elapsed time from t={study.centerTime:g} s (s)",
            log=True,
        )
    _save(fig, os.path.join(outputDir, "carleman_comparison.png"))


def plot_carleman_fields(study, outputDir):
    """Original NS vs the highest tested Carleman order: swirl and recovered pressure."""
    m = tornado_build(study.config)
    orders = list(study.options.orders)
    index = int(np.argmax(orders))
    ref = tornado_fields(m, study.finalReference)
    car = tornado_fields(m, np.asarray(study.finalCarleman)[:, index])
    P = np.reshape(study.referencePressure, (m.c.Nz, m.c.Nr), order="F")
    Pc = np.reshape(np.asarray(study.carlemanPressures)[:, index], (m.c.Nz, m.c.Nr), order="F")
    fig, axs = plt.subplots(2, 2, figsize=(10, 10), constrained_layout=True)
    sw = (min(ref.utheta.min(), car.utheta.min()), max(ref.utheta.max(), car.utheta.max()))
    pr = (min(P.min(), Pc.min()), max(P.max(), Pc.max()))
    for ax, values, title, lim, unit in (
        (axs[0, 0], ref.utheta, "Original NS: tangential velocity", sw, "m/s"),
        (axs[0, 1], car.utheta, f"Carleman order {orders[index]}: tangential velocity", sw, "m/s"),
        (axs[1, 0], P, "Original NS: gauge pressure", pr, "Pa"),
        (axs[1, 1], Pc, f"Carleman order {orders[index]}: recovered pressure", pr, "Pa"),
    ):
        im = _field(ax, m, values, title, unit=unit)
        im.set_clim(*lim)
    _suptitle(
        fig,
        f"Complete coarse spatial model: {m.c.Nz} x {m.c.Nr} cells, t={study.centerTime + study.options.horizon:g} s",
    )
    _save(fig, os.path.join(outputDir, "carleman_fields.png"))


def plot_fine_carleman_summary(studies, labels, outputDir):
    """Full-grid Carleman error histories, and fields on the ground-refined grid."""
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5), constrained_layout=True)
    for ax, s, label in zip(axs, studies, labels):
        h = s.history
        _lines(
            ax,
            h.ElapsedTime_s,
            [
                np.maximum(h.Order1ErrorNS, 1e-16),
                np.maximum(h.Order2ErrorNS, 1e-16),
                np.maximum(h.Order2ErrorBranch, 1e-16),
                np.maximum(h.BranchErrorNS, 1e-16),
            ],
            ["Order 1 vs NS", "Order 2 vs NS", "Order 2 vs branch", "Branch vs NS"],
            label,
            "Relative velocity L2 difference",
            "Elapsed time from t=200 s (s)",
            log=True,
        )
    _save(fig, os.path.join(outputDir, "fine_carleman_errors.png"))
    s = studies[-1]
    m = tornado_build(s.config)
    np_ = m.np
    u = np.reshape(s.finalReference[-np_:], (m.c.Nz, m.c.Nr), order="F")
    v = np.reshape(np.asarray(s.finalCarleman)[-np_:, 1], (m.c.Nz, m.c.Nr), order="F")
    p = np.reshape(s.referencePressure, (m.c.Nz, m.c.Nr), order="F")
    q = np.reshape(np.asarray(s.carlemanPressures)[:, 1], (m.c.Nz, m.c.Nr), order="F")
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 10), constrained_layout=True)
    panels = (
        (u, "NS tangential velocity", "m/s", False),
        (v, "Carleman order 2", "m/s", False),
        (v - u, "Carleman minus NS", "m/s", True),
        (p, "NS gauge pressure", "Pa", False),
        (q, "Recovered Carleman pressure", "Pa", False),
        (q - p, "Carleman minus NS", "Pa", True),
    )
    for ax, (values, title, unit, signed) in zip(axs.ravel(), panels):
        im = _field(ax, m, values, title, cmap=DIV if signed else SEQ, signed=signed, unit=unit)
        if not signed:
            pair = (u, v) if unit == "m/s" else (p, q)
            im.set_clim(min(a.min() for a in pair), max(a.max() for a in pair))
    _suptitle(fig, f"Full ground-refined {m.c.Nz} x {m.c.Nr} grid at t={s.options.centerTime + s.options.horizon:g} s")
    _save(fig, os.path.join(outputDir, "fine_carleman_fields.png"))


SCHEME_LABELS = ["Frozen N=5", "Frozen N=10", "Carleman 0.10 s"]
# Colour follows the scheme in every figure: N=5 blue, N=10 orange, Carleman aqua; the N=1 reference is ink.
REF_COLORS = [INK2] + SERIES
CARLEMAN_WINDOWS = [SERIES[2], SERIES[6]]


def plot_full_scale_tables(outDir, figDir=None):
    """Full-scale history figures straight from the saved CSV tables (no solver build)."""
    figDir = figDir or outDir
    h = [read_table(os.path.join(outDir, f"{name}_error_history.csv")) for name in ("N5", "N10", "Carleman100ms")]
    t = h[0]["Elapsed_s"]
    xl = "Elapsed time since 400 s (s)"
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    _lines(
        axs[0, 0],
        t,
        [100 * x["BaseVelocityError"] for x in h],
        SCHEME_LABELS,
        "Instantaneous error against N=1",
        "Velocity difference (%)",
        xl,
        log=True,
    )
    _lines(
        axs[0, 1],
        t,
        [100 * x["VelocityTimeRMS"] for x in h],
        SCHEME_LABELS,
        "Time RMS since 400 s",
        "Time RMS velocity difference (%)",
        xl,
        log=True,
    )
    _lines(
        axs[1, 0],
        t,
        [100 * x["ResponseErrorCurrent"] for x in h],
        SCHEME_LABELS,
        "Error / current reference disturbance",
        "Disturbance-field difference (%)",
        xl,
    )
    _lines(
        axs[1, 1],
        t,
        [100 * x["ResponseErrorInitial"] for x in h],
        SCHEME_LABELS,
        "Error with fixed initial denominator",
        "Difference / initial disturbance (%)",
        xl,
    )
    _suptitle(fig, "Full-scale scheme errors against the N=1 reference, 400 -> 600 s")
    _save(fig, os.path.join(figDir, "scheme_errors.png"))
    r = read_table(os.path.join(outDir, "reference_history.csv"))
    xl = "Physical time (s)"
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    _lines(
        axs[0, 0],
        r["Time_s"],
        [r["MaximumSwirl_mps"]],
        None,
        "Full-scale non-frozen reference",
        "Maximum |u_θ| (m/s)",
        xl,
    )
    _lines(axs[0, 1], r["Time_s"], [r["KineticEnergy_J"] / 1e12], None, "Reference energy", "Kinetic energy (TJ)", xl)
    _lines(
        axs[1, 0],
        r["Time_s"],
        [r["VelocityChange20s"]],
        None,
        "Evolution of the reference state",
        "Relative velocity change over 20 s",
        xl,
        log=True,
    )
    _lines(
        axs[1, 1],
        r["Time_s"],
        [r["InnerMinimumPsi"]],
        None,
        "Inner meridional circulation",
        "Minimum inner ψ (m³/s)",
        xl,
    )
    for ax in axs.ravel():
        ax.axvline(400, color=AXIS, lw=1)
    _suptitle(fig, "Full-scale reference, 0 -> 600 s (comparisons start at 400 s)")
    _save(fig, os.path.join(figDir, "reference_evolution.png"))
    ref = read_table(os.path.join(outDir, "N1_error_history.csv"))
    a = read_table(os.path.join(outDir, "amplitude_check.csv"))
    xl = "Elapsed time since 400 s (s)"
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    _lines(
        axs[0, 0],
        t,
        [ref["EnergyGain"]] + [x["EnergyGain"] for x in h],
        ["N=1 reference"] + SCHEME_LABELS,
        "Paired disturbance evolution",
        "Disturbance energy / initial energy",
        xl,
        log=True,
        colors=REF_COLORS,
    )
    _lines(
        axs[0, 1],
        t,
        [ref["ReferenceRelativeAmplitude"]],
        None,
        "Reference disturbance magnitude",
        "Disturbance / base velocity norm",
        xl,
        log=True,
    )
    _lines(
        axs[1, 0],
        a["Time_s"] - 400,
        [100 * a["ScaledResponseErrorCurrent"]],
        None,
        "Two-amplitude check / current response",
        "Scaled-response difference (%)",
        xl,
    )
    _lines(
        axs[1, 1],
        a["Time_s"] - 400,
        [100 * a["ScaledResponseErrorInitial"]],
        None,
        "Two-amplitude check, fixed denominator",
        "Difference / initial disturbance (%)",
        xl,
    )
    _suptitle(fig, "Full-scale disturbance response (seed amplitude 1e-6, check at 1e-4)")
    _save(fig, os.path.join(figDir, "disturbance_evolution.png"))


def plot_full_scale_fields(m, y, p, study, outDir, label="600 s"):
    """Swirl, gauge pressure, inner streamfunction and the scaled seed."""
    f = tornado_fields(m, y)
    psi = np.hstack([np.zeros((m.c.Nz + 1, 1)), np.cumsum(f.uz * m.r * m.dr, axis=1)])
    L = m.c.R / 8
    roi = (m.zf[:, None] <= 4 * L) & (m.rf[None, :] <= 3 * L)
    lo = psi[roi].min()
    hi = psi[roi].max()
    levels = np.unique(np.concatenate([np.linspace(lo, hi, 24), np.linspace(min(lo, 0), 0, 9), [0]]))
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 10.5), constrained_layout=True)
    _field(axs[0, 0], m, f.utheta, f"Tangential velocity at {label} (m/s)")
    _field(axs[0, 1], m, np.reshape(p, (m.c.Nz, m.c.Nr), order="F"), f"Gauge pressure at {label} (Pa)", unit="Pa")
    ax = axs[1, 0]
    cs = ax.contour(m.rf, m.zf, psi, levels=levels, cmap=SEQ, linewidths=0.9)
    ax.contour(m.rf, m.zf, psi, levels=[0], colors=INK, linewidths=1.4)
    ax.set_xlim(0, 3 * L)
    ax.set_ylim(0, 4 * L)
    ax.set_aspect("equal")
    ax.set_title("Inner streamfunction (m³/s); dark: ψ=0", loc="left")
    ax.set_xlabel("r (m)")
    ax.set_ylabel("z (m)")
    cb = fig.colorbar(cs, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    seed = tornado_fields(m, np.asarray(study.initialPerturbation, float))
    zero = tornado_fields(m, np.zeros(m.ny))
    mag = np.sqrt((seed.uzCell - zero.uzCell) ** 2 + (seed.urCell - zero.urCell) ** 2 + seed.utheta**2)
    ax = axs[1, 1]
    _field(ax, m, mag, f"Initial disturbance speed at {study.startTime:g} s (m/s)")
    ax.set_xlim(0, 2.2 * L)
    ax.set_ylim(0, 3.2 * L)
    _suptitle(fig, f"Full-scale half-UDF case ({m.c.Nz} x {m.c.Nr} ground-refined cells)")
    _save(fig, os.path.join(outDir, "final_fields_and_seed.png"))


def plot_long_perturbation_fields(
    m, reference, setup, circulation, change, smallEnergy, largeEnergy, scaledError, times, outputDir
):
    """Amplitude check, final fields with the initial disturbance, and long reference diagnostics."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    _lines(
        axs[0],
        times - 200,
        [smallEnergy / smallEnergy[0], largeEnergy / largeEnergy[0]],
        ["ε = 1e-6", "ε = 1e-4"],
        "Amplitude check, N=1",
        "Energy gain",
        "Time since seed (s)",
        log=True,
    )
    _lines(
        axs[1],
        times - 200,
        [100 * scaledError],
        None,
        "Large response / 100 compared with small response",
        "Scaled response difference (%)",
        "Time since seed (s)",
    )
    _save(fig, os.path.join(outputDir, "perturbation_amplitude_check.png"))
    f = tornado_fields(m, reference.final)
    fig, axs = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    _field(axs[0, 0], m, f.utheta, "Swirl at 600 s (m/s)")
    _field(
        axs[0, 1],
        m,
        np.reshape(reference.pressure, (m.c.Nz, m.c.Nr), order="F"),
        "Gauge pressure at 600 s (Pa)",
        unit="Pa",
    )
    psi = np.cumsum(np.hstack([np.zeros((m.c.Nz + 1, 1)), f.uz * m.r * m.dr]), axis=1)
    ax = axs[1, 0]
    cs = ax.contour(m.rf, m.zf, psi, 30, cmap=SEQ, linewidths=0.9)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax.set_title("Inner meridional streamfunction at 600 s", loc="left")
    fig.colorbar(cs, ax=ax, fraction=0.05).outline.set_visible(False)
    seed = tornado_fields(m, np.asarray(setup.initialPerturbation, float))
    zero = tornado_fields(m, np.zeros(m.ny))
    mag = np.sqrt((seed.uzCell - zero.uzCell) ** 2 + (seed.urCell - zero.urCell) ** 2 + seed.utheta**2)
    ax = axs[1, 1]
    _field(ax, m, mag, "Initial disturbance speed at 200 s (m/s)")
    ax.set_xlim(0, 2.2)
    ax.set_ylim(0, 3.2)
    for ax in axs.ravel():
        ax.set_xlabel("r (m)")
        ax.set_ylabel("z (m)")
    _save(fig, os.path.join(outputDir, "final_fields_and_initial_disturbance.png"))
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    _lines(axs[0, 0], reference.t, [reference.kineticEnergy], None, "Kinetic energy", "J", "Time (s)")
    _lines(axs[0, 1], reference.t, [reference.maxSwirl], None, "Peak swirl", "Maximum |u_θ| (m/s)", "Time (s)")
    _lines(
        axs[1, 0],
        reference.t,
        [change],
        None,
        "Field change over 10 s",
        "Relative velocity change",
        "Time (s)",
        log=True,
    )
    _lines(
        axs[1, 1],
        reference.t,
        [circulation["InnerMinimumPsi"]],
        None,
        "Inner circulation",
        "Minimum inner ψ (m³/s)",
        "Time (s)",
    )
    _save(fig, os.path.join(outputDir, "long_reference_diagnostics.png"))


def plot_perturbation_tables(outputDir):
    """Paired disturbance growth (N=1,5,10) and restarted Carleman, from saved CSVs."""
    h = [read_table(os.path.join(outputDir, f"paired_response_N{N}.csv")) for N in (1, 5, 10)]
    t = h[0]["Time_s"] - 200
    labels = ["N=1 reference", "N=5", "N=10"]
    xl = "Time since seed (s)"
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    _lines(
        axs[0, 0],
        t,
        [x["EnergyGain"] for x in h],
        labels,
        "Paired disturbance energy / initial energy",
        "Energy gain",
        xl,
        log=True,
        colors=REF_COLORS,
    )
    _lines(
        axs[0, 1],
        t,
        [x["BaseVelocityError"] for x in h[1:]],
        labels[1:],
        "Undisturbed frozen trajectory vs N=1",
        "Relative velocity difference",
        xl,
        log=True,
    )
    _lines(
        axs[1, 0],
        t,
        [100 * x["DisturbanceResponseErrorNS"] for x in h],
        labels,
        "Disturbance response vs N=1",
        "Relative response difference (%)",
        xl,
        colors=REF_COLORS,
    )
    _lines(
        axs[1, 1],
        t,
        [x["RelativeDisturbanceAmplitude"] for x in h],
        labels,
        "Disturbance / instantaneous base velocity norm",
        "Relative amplitude",
        xl,
        log=True,
        colors=REF_COLORS,
    )
    _save(fig, os.path.join(outputDir, "paired_disturbance_growth.png"))
    responseFile = os.path.join(outputDir, "restarted_carleman_response.csv")
    if not os.path.isfile(responseFile):
        return
    p = read_table(responseFile)
    historyFile = os.path.join(outputDir, "restarted_carleman_velocity_history.csv")
    runs = [os.path.join(outputDir, f"restarted_carleman_window{ms:03d}ms_perturbed0.mat") for ms in (50, 100)]
    if all(os.path.isfile(f) for f in runs):
        from .perturbation import load_run

        errors = [load_run(outputDir, os.path.basename(f)).snapshotError for f in runs]
        write_table(
            historyFile, {"Time_s": p["Time_s"], "Window050msErrorNS": errors[0], "Window100msErrorNS": errors[1]}
        )
    else:
        hist = read_table(historyFile)
        errors = [hist["Window050msErrorNS"], hist["Window100msErrorNS"]]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    _lines(
        axs[0],
        p["Time_s"] - 200,
        errors,
        ["0.05 s windows", "0.10 s windows"],
        "Restarted order-2 Carleman vs N=1",
        "Relative velocity difference",
        "Elapsed time (s)",
        log=True,
        colors=CARLEMAN_WINDOWS,
    )
    _lines(
        axs[1],
        p["Time_s"] - 200,
        [100 * p["ResponseErrorNS"]],
        None,
        "0.05 s windows: paired disturbance vs N=1",
        "Disturbance response difference (%)",
        "Time since seed (s)",
        colors=CARLEMAN_WINDOWS,
    )
    _save(fig, os.path.join(outputDir, "restarted_carleman_comparison.png"))


def plot_explicit_implicit(outDir):
    """Same-step and time-step comparisons of explicit and implicit predictors."""
    xl = "Elapsed time since 200 s (s)"
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9), constrained_layout=True)
    for k, N in enumerate((1, 5, 10)):
        for method, style in (("explicit", "-"), ("implicit", "--")):
            h = read_table(os.path.join(outDir, f"{method}_dt005000us_N{N:02d}_history.csv"))
            kw = dict(color=REF_COLORS[k], ls=style, lw=1.5, label=f"{method} N={N}")
            axs[0, 0].plot(h["Elapsed_s"], 100 * h["VelocityErrorFine"], **kw)
            axs[0, 1].plot(h["Elapsed_s"], 100 * h["ResponseErrorFineCurrent"], **kw)
            axs[1, 0].plot(h["Elapsed_s"], h["EnergyGain"], **kw)
            if N > 1:
                axs[1, 1].plot(h["Elapsed_s"], 100 * h["FreezingResponseErrorOwnN1"], **kw)
    axs[1, 0].plot(h["Elapsed_s"], h["ReferenceEnergyGain"], color=INK, lw=1.4, ls=":", label="Finer reference")
    for ax, title, yl in (
        (axs[0, 0], "Bulk velocity vs finer-time reference", "Relative difference (%)"),
        (axs[0, 1], "Paired disturbance vs finer-time reference", "Relative disturbance difference (%)"),
        (axs[1, 0], "Disturbance energy amplification", "Energy / initial disturbance energy"),
        (axs[1, 1], "Additional freezing effect within each method", "Disturbance difference from own N=1 (%)"),
    ):
        ax.set_title(title, loc="left")
        ax.set_ylabel(yl)
        ax.set_xlabel(xl)
        _grid(ax)
        ax.legend(loc="best", fontsize=7.5)
    _save(fig, os.path.join(outDir, "same_step_explicit_implicit.png"))
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9), constrained_layout=True)
    for k, dt in enumerate((0.005, 0.01, 0.02)):
        for method, style in (("explicit", "-"), ("implicit", "--")):
            h = read_table(os.path.join(outDir, f"{method}_dt{round(dt * 1e6):06d}us_N01_history.csv"))
            kw = dict(color=SERIES[k], ls=style, lw=1.5, label=f"{method} dt={dt:.3g}")
            axs[0, 0].plot(h["Elapsed_s"], 100 * h["VelocityErrorFine"], **kw)
            axs[0, 1].plot(h["Elapsed_s"], 100 * h["ResponseErrorFineCurrent"], **kw)
            axs[1, 0].plot(h["Elapsed_s"], h["EnergyGain"], **kw)
    axs[1, 0].plot(h["Elapsed_s"], h["ReferenceEnergyGain"], color=INK, lw=1.4, ls=":", label="Finer reference")
    r = read_table(os.path.join(outDir, "reference_refinement.csv"))
    _lines(
        axs[1, 1],
        r["Elapsed_s"],
        [100 * r["VelocityErrorFine"], 100 * r["ResponseErrorFineCurrent"]],
        ["Bulk velocity", "Disturbance response"],
        "Reference sensitivity: dt=0.00125 vs 0.000625",
        "Relative difference (%)",
        xl,
        log=True,
    )
    for ax, title, yl in (
        (axs[0, 0], "N=1: time-step sensitivity of bulk velocity", "Relative difference (%)"),
        (axs[0, 1], "N=1: time-step sensitivity of disturbance", "Relative disturbance difference (%)"),
        (axs[1, 0], "N=1: disturbance energy histories", "Energy / initial disturbance energy"),
    ):
        ax.set_title(title, loc="left")
        ax.set_ylabel(yl)
        ax.set_xlabel(xl)
        _grid(ax)
        ax.legend(loc="best", fontsize=7.5)
    _save(fig, os.path.join(outDir, "time_step_explicit_implicit.png"))


def plot_extended_errors(outDir):
    """Frozen and Carleman error accumulation, and the extended amplitude check."""
    xl = "Elapsed time since 200 s (s)"
    h = [read_table(os.path.join(outDir, f"frozen_N{N}_error_history.csv")) for N in (5, 10)]
    lab = ["N=5", "N=10"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    _lines(
        axs[0, 0],
        h[0]["Elapsed_s"],
        [100 * x["BaseVelocityError"] for x in h],
        lab,
        "Instantaneous bulk velocity error",
        "Velocity difference (%)",
        xl,
    )
    _lines(
        axs[0, 1],
        h[0]["Elapsed_s"],
        [100 * x["RunningMaxVelocityError"] for x in h],
        lab,
        "Running maximum since 200 s",
        "Maximum velocity difference (%)",
        xl,
    )
    _lines(
        axs[1, 0],
        h[0]["Elapsed_s"],
        [100 * x["ResponseErrorCurrent"] for x in h],
        lab,
        "Error / current reference disturbance",
        "Disturbance-field difference (%)",
        xl,
    )
    _lines(
        axs[1, 1],
        h[0]["Elapsed_s"],
        [100 * x["ResponseErrorInitial"] for x in h],
        lab,
        "Error with a fixed initial denominator",
        "Difference / initial disturbance (%)",
        xl,
    )
    _save(fig, os.path.join(outDir, "frozen_error_accumulation.png"))
    a = read_table(os.path.join(outDir, "carleman_window050ms_error_history.csv"))
    b = read_table(os.path.join(outDir, "carleman_window100ms_error_history.csv"))
    lab = ["0.05 s", "0.10 s"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    _lines(
        axs[0, 0],
        a["Elapsed_s"],
        [100 * a["BaseVelocityError"], 100 * b["BaseVelocityError"]],
        lab,
        "Restarted Carleman: instantaneous error",
        "Velocity difference (%)",
        xl,
        log=True,
        colors=CARLEMAN_WINDOWS,
    )
    _lines(
        axs[0, 1],
        a["Elapsed_s"],
        [100 * a["VelocityTimeRMS"], 100 * b["VelocityTimeRMS"]],
        lab,
        "Accumulated time RMS since 200 s",
        "Time RMS velocity difference (%)",
        xl,
        log=True,
        colors=CARLEMAN_WINDOWS,
    )
    _lines(
        axs[1, 0],
        a["Elapsed_s"],
        [100 * a["ResponseErrorCurrent"]],
        None,
        "0.05 s windows: error / current disturbance",
        "Disturbance difference (%)",
        xl,
        colors=CARLEMAN_WINDOWS,
    )
    _lines(
        axs[1, 1],
        a["Elapsed_s"],
        [100 * a["ResponseErrorInitial"]],
        None,
        "0.05 s windows: fixed initial denominator",
        "Difference / initial disturbance (%)",
        xl,
        colors=CARLEMAN_WINDOWS,
    )
    _save(fig, os.path.join(outDir, "carleman_error_accumulation.png"))
    r = read_table(os.path.join(outDir, "extended_amplitude_check.csv"))
    t = r["Time_s"] - 200
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    _lines(
        axs[0, 0],
        t,
        [r["ReferenceEnergyGain"]],
        None,
        "N=1 disturbance energy",
        "Energy / initial disturbance energy",
        xl,
        log=True,
    )
    _lines(
        axs[0, 1],
        t,
        [r["ReferenceRelativeAmplitude"]],
        None,
        "Magnitude of the reference disturbance",
        "Disturbance / base velocity norm",
        xl,
        log=True,
    )
    _lines(
        axs[1, 0],
        t,
        [100 * r["ScaledResponseErrorCurrent"]],
        None,
        "Amplitude check / current disturbance",
        "Scaled-response difference (%)",
        xl,
    )
    _lines(
        axs[1, 1],
        t,
        [100 * r["ScaledResponseErrorInitial"]],
        None,
        "Amplitude check with fixed denominator",
        "Difference / initial disturbance (%)",
        xl,
    )
    _save(fig, os.path.join(outDir, "extended_disturbance_and_amplitude.png"))


def plot_unsteadiness(cases, labels, outputDir):
    fig, axs = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)
    panels = [
        ("Maximum tangential velocity", "m/s", lambda s: (s.t, s.maxSwirl)),
        ("Total kinetic energy", "J", lambda s: (s.t, s.energy)),
        ("Minimum gauge pressure", "Pa", lambda s: (s.t, s.pressureMin)),
        (
            "Velocity-field change over 1 s",
            "Relative difference (%)",
            lambda s: (s.history["Time_s"], 100 * s.history["RelativeVelocityChange1s"]),
        ),
        (
            "Velocity-field change over 10 s",
            "Relative difference (%)",
            lambda s: (s.history["Time_s"], 100 * s.history["RelativeVelocityChange10s"]),
        ),
        ("Axial velocity at r=0.5 m, z=1.5 m", "m/s", lambda s: (s.history["Time_s"], s.history["Uz_r05_z15_mps"])),
    ]
    for ax, (title, unit, get) in zip(axs.ravel(), panels):
        for k, s in enumerate(cases):
            x, y = get(s)
            ax.plot(x, y, color=SERIES[k], lw=1.4, label=labels[k])
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit)
        ax.set_xlabel("Time (s)")
        _grid(ax)
    axs[0, 0].legend(loc="best")
    _save(fig, os.path.join(outputDir, "unsteadiness_diagnostics.png"))


def plot_inner_circulation(panels, times, histories, labels, finals, outputDir):
    """Inner streamfunction contours on common negative levels, and the minimum-psi histories."""
    extent = max(abs(v) for v in finals)
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.5), constrained_layout=True)
    for ax, (psi, rf, zf, title) in zip(axs, panels):
        if extent > 1e-10:
            ax.contour(rf, zf, psi, levels=np.linspace(-extent, 0, 9), colors=SERIES[0], linewidths=1)
        ax.contour(rf, zf, psi, levels=[0], colors=INK, linewidths=1.4)
        ax.set_aspect("equal")
        ax.set_xlim(0, 1.5)
        ax.set_ylim(0, 3)
        _grid(ax)
        ax.set_title(title, loc="left")
        ax.set_xlabel("r (m)")
        ax.set_ylabel("z (m)")
    _suptitle(fig, "Inner streamfunction: common negative levels; dark contour = 0")
    _save(fig, os.path.join(outputDir, "inner_circulation_comparison.png"))
    fig, ax = plt.subplots(figsize=(10.5, 4.3), constrained_layout=True)
    _lines(ax, times, histories, labels, "Inner region: r <= 1 m, z <= 3 m", "Minimum inner ψ (m³/s)", "Time (s)")
    _save(fig, os.path.join(outputDir, "inner_circulation_history.png"))


def plot_lower_region_profiles(r, zcu, zcg, U, G, fields, outputDir):
    names = ["Axial velocity (m/s)", "Radial velocity (m/s)", "Tangential velocity (m/s)", "Pressure (Pa)"]
    heights = [0.1, 0.5, 1.5, 3]
    rows = {k: [] for k in ("Height_m", "Radius_m", "Field", "Uniform", "GroundRefined")}
    fig, axs = plt.subplots(4, 4, figsize=(16, 11.5), constrained_layout=True)
    for h, z in enumerate(heights):
        for k in range(4):
            x = np.array([np.interp(z, zcu, U[k][:, j]) for j in range(r.size)])
            y = np.array([np.interp(z, zcg, G[k][:, j]) for j in range(r.size)])
            ax = axs[h, k]
            ax.plot(r, x, color=SERIES[0], lw=1.4, label="Uniform")
            ax.plot(r, y, color=SERIES[1], lw=1.4, label="Ground refined")
            ax.set_title(f"z={z:g} m: {names[k]}", loc="left", fontsize=9)
            ax.set_xlabel("r (m)")
            _grid(ax)
            if h == 0 and k == 0:
                ax.legend(loc="best")
            for j in range(r.size):
                for key, val in zip(rows, [z, r[j], fields[k], x[j], y[j]]):
                    rows[key].append(val)
    _save(fig, os.path.join(outputDir, "lower_region_profiles.png"))
    return rows


def plot_meridional_streamfunction(m, f, psi, levels, outputDir):
    fig, axs = plt.subplots(1, 2, figsize=(11, 8), constrained_layout=True)
    ax = axs[0]
    cs = ax.contour(m.rf, m.zf, psi, levels=levels, cmap=SEQ, linewidths=0.9)
    ax.contour(m.rf, m.zf, psi, levels=[0], colors=INK, linewidths=1.5)
    sz, sr = 4, 3
    ax.quiver(m.r[::sr], m.z[::sz], f.urCell[::sz, ::sr], f.uzCell[::sz, ::sr], color=MUTED)
    ax.set_title("Meridional streamfunction and velocity", loc="left")
    ax.set_xlim(0, m.c.R)
    ax.set_ylim(0, m.c.H)
    cb = fig.colorbar(cs, ax=ax, fraction=0.05)
    cb.set_label("ψ (m³/s), Q = 2πψ")
    cb.outline.set_visible(False)
    ax = axs[1]
    ax.contour(m.rf, m.zf, psi, levels=levels, cmap=SEQ, linewidths=1)
    ax.contour(m.rf, m.zf, psi, levels=[0], colors=INK, linewidths=1.5)
    ax.set_title("Lower inner region (same contours)", loc="left")
    ax.set_xlim(0, 3 * m.c.R / 8)
    ax.set_ylim(0, 4 * m.c.H / 11)
    for ax in axs:
        ax.set_aspect("equal")
        ax.set_xlabel("r (m)")
        ax.set_ylabel("z (m)")
        _grid(ax)
    _suptitle(fig, f"Non-frozen reference, t={m.c.T:g} s; dark curve: ψ=0")
    _save(fig, os.path.join(outputDir, "meridional_streamfunction.png"))
