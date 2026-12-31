"""Figures for the tornado simulator and its HHL matrices.

tornado_plot ports tornado_plot.m (vortex_and_freezing.png, diagnostics.png).
The other figures are new: the MATLAB package ships no images, so these
visualize the bundled results, the exported matrices and the conditioning study.

Colour: one-hue blue ramp for magnitudes, blue<->red with a grey midpoint for
signed fields, fixed categorical order for series (validated light palette).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from .core import tornado_fields  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f3b1b0", "#e34948", "#8f1d1d"]
)

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "lines.linewidth": 2.0,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.normpath(path)}")


def _grid(ax):
    ax.grid(True, which="major")
    ax.set_axisbelow(True)


def _log_points(ax, t, values, color, label=None):
    """Round-off-level series: points on a log axis, skipping exact zeros."""
    nz = values > 0
    ax.plot(t[nz], values[nz], ".", color=color, markersize=1.5, label=label, rasterized=True)
    ax.set_yscale("log")


def _field(ax, m, values, title, cmap=SEQ, signed=False, unit="m/s"):
    """Cell field on the (r horizontal, z vertical) physical domain."""
    norm = None
    if signed:
        lim = max(np.max(np.abs(values)), 1e-30)
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    im = ax.pcolormesh(m.rf, m.zf, values, cmap=cmap, norm=norm, shading="flat", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xlim(0, m.c.R)
    ax.set_ylim(0, m.c.H)
    ax.set_xlabel("r (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(True)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(unit, color=INK2)
    cb.outline.set_visible(False)
    return im


def _boundaries(ax, m):
    """Mark the radial inlet (r=R, z<h) and the axial outlet (z=H, r<r0)."""
    c = m.c
    ax.plot([c.R, c.R], [0, c.h], color=SERIES[1], lw=3, solid_capstyle="butt", clip_on=False)
    ax.plot([0, c.r0], [c.H, c.H], color=SERIES[2], lw=3, solid_capstyle="butt", clip_on=False)
    box = dict(boxstyle="round,pad=0.2", facecolor=SURFACE, edgecolor="none", alpha=0.85)
    ax.annotate(
        "inlet",
        (c.R, c.h / 2),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=INK,
        fontsize=8,
        bbox=box,
    )
    ax.annotate(
        "outlet",
        (c.r0 / 2, c.H),
        xytext=(0, -6),
        textcoords="offset points",
        ha="center",
        va="top",
        color=INK,
        fontsize=8,
        bbox=box,
    )


def stream_function(m, f):
    """Stokes stream function at cell corners: u_z = (1/r) dpsi/dr, psi=0 on the axis."""
    psi = np.zeros((m.c.Nz + 1, m.c.Nr + 1))
    psi[:, 1:] = np.cumsum(f.uz * m.r[None, :] * m.dr, axis=1)
    return psi


def tornado_plot(m, results):
    """Physical orientation: radial horizontal, axial vertical (port of tornado_plot.m)."""
    c = m.c
    f = results.reference.finalFields
    out = c.outputDir
    # MATLAB uses a 2x2 tiling; one row avoids the empty space equal-aspect maps leave.
    fig, axs = plt.subplots(
        1, 4, figsize=(17, 5.0), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 0.85, 1.35]}
    )
    axs = np.array([[axs[0], axs[1]], [axs[2], axs[3]]])
    _field(axs[0, 0], m, f.utheta, "Non-frozen tangential velocity (m/s)")
    _field(
        axs[0, 1],
        m,
        np.reshape(results.reference.pressure, (c.Nz, c.Nr), order="F"),
        "Gauge pressure relative to outlet (Pa)",
        unit="Pa",
    )
    ax = axs[1, 0]
    sz = max(1, round(c.Nz / 20))
    sr = max(1, round(c.Nr / 16))
    ax.quiver(m.r[::sr], m.z[::sz], f.urCell[::sz, ::sr], f.uzCell[::sz, ::sr], color=SERIES[0])
    ax.set_aspect("equal")
    ax.set_xlim(0, c.R)
    ax.set_ylim(0, c.H)
    ax.set_xlabel("r (m)")
    ax.set_ylabel("z (m)")
    ax.set_title("Radial and axial velocity", loc="left")
    ax = axs[1, 1]
    plotted = 0
    for k, a in enumerate(results.frozen):
        if a.N == 1:
            continue
        valid = a.snapshotError > 0
        ax.semilogy(
            a.snapshotSteps[valid] * c.dt, a.snapshotError[valid], color=SERIES[k % len(SERIES)], label=f"N={a.N}"
        )
        plotted += 1
    _grid(ax)
    if plotted:
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Relative velocity L2 difference")
        ax.set_title("Against matched-grid non-frozen reference", loc="left")
        ax.legend(loc="best")
    else:
        ax.plot(results.reference.t, results.reference.maxSwirl, color=SERIES[0], lw=1.4)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Maximum |u_θ| (m/s)")
        ax.set_title("Non-frozen reference: swirl development", loc="left")
    fig.suptitle(
        f"Axisymmetric simulator, T={c.T:g} s; {c.groundBC} ground; "
        f"{getattr(c, 'inletProfile', 'constant')} inlet; {c.Nz} x {c.Nr} grid",
        color=INK,
        fontweight="semibold",
    )
    _save(fig, os.path.join(out, "vortex_and_freezing.png"))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for k, a in enumerate(results.frozen):
        axs[0].plot(a.t, a.maxSwirl, color=SERIES[k % len(SERIES)], label=f"N={a.N}")
    _grid(axs[0])
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Maximum |u_θ| (m/s)")
    title = "Peak swirl"
    if len(results.frozen) > 1:
        axs[0].legend(loc="best")
        spread = max(np.max(np.abs(a.maxSwirl - results.reference.maxSwirl)) for a in results.frozen)
        title += f"\n(all N overlap: max spread {spread:.2g} m/s)"
    axs[0].set_title(title, loc="left")
    _log_points(axs[1], results.reference.t, results.reference.fluxRelativeError, SERIES[0])
    _grid(axs[1])
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("Relative mass-flux mismatch")
    axs[1].set_title("Outlet vs inlet volume flux\n(exact zeros not shown)", loc="left")
    _save(fig, os.path.join(out, "diagnostics.png"))


def plot_flow_overview(m, results, outputDir):
    """Final non-frozen state: swirl with meridional streamlines, velocity components, pressure."""
    c = m.c
    f = tornado_fields(m, results.reference.final)
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.9), constrained_layout=True)
    _field(axs[0], m, f.utheta, "Swirl u_θ + meridional streamlines")
    psi = stream_function(m, f)
    axs[0].contour(m.rf, m.zf, psi, levels=14, colors=INK, linewidths=0.7, alpha=0.55)
    _boundaries(axs[0], m)
    _field(axs[1], m, f.uzCell, "Axial velocity u_z", cmap=DIV, signed=True)
    _field(axs[2], m, f.urCell, "Radial velocity u_r", cmap=DIV, signed=True)
    _field(axs[3], m, np.reshape(results.reference.pressure, (c.Nz, c.Nr), order="F"), "Gauge pressure", unit="Pa")
    t = results.reference.snapshotSteps[-1] * c.dt
    fig.suptitle(
        f"Tornado simulator at t = {t:g} s ({c.Nz} x {c.Nr} cells, {c.groundBC} ground)",
        color=INK,
        fontweight="semibold",
    )
    _save(fig, os.path.join(outputDir, "flow_overview.png"))


def plot_swirl_evolution(m, results, outputDir, times=(0, 10, 25, 50, 100, 200)):
    """Swirl snapshots on one shared colour scale, showing the vortex spin-up."""
    c = m.c
    ref = results.reference
    stored = ref.snapshotSteps * c.dt
    picks = [int(np.argmin(np.abs(stored - t))) for t in times if t <= stored[-1] + 1e-9]
    picks = sorted(set(picks))
    fields = [tornado_fields(m, ref.snapshots[:, k]).utheta for k in picks]
    vmax = max(np.max(np.abs(F)) for F in fields)
    fig, axs = plt.subplots(1, len(picks), figsize=(2.6 * len(picks) + 1, 4.0), constrained_layout=True)
    axs = np.atleast_1d(axs)
    for ax, k, F in zip(axs, picks, fields):
        im = ax.pcolormesh(m.rf, m.zf, F, cmap=SEQ, vmin=0, vmax=vmax, shading="flat", rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(f"t = {stored[k]:g} s", loc="left")
        ax.set_xlabel("r (m)")
        for s in ax.spines.values():
            s.set_visible(True)
    axs[0].set_ylabel("z (m)")
    cb = fig.colorbar(im, ax=list(axs), fraction=0.02, pad=0.02)
    cb.set_label("u_θ (m/s)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Swirl spin-up: tangential velocity snapshots", color=INK, fontweight="semibold")
    _save(fig, os.path.join(outputDir, "swirl_evolution.png"))


def plot_time_history(results, outputDir):
    """Small multiples of the per-step diagnostics (one measure per panel, no dual axes)."""
    ref = results.reference
    runs = results.frozen if len(results.frozen) > 1 else [ref]
    fig, axs = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)

    def per_run(ax, attr, title, ylabel):
        for k, a in enumerate(runs):
            ax.plot(a.t, getattr(a, attr), color=SERIES[k % len(SERIES)], lw=1.5, label=f"N={a.N}")
        if len(runs) > 1:
            ax.legend(loc="best")
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Time (s)")
        _grid(ax)

    per_run(axs[0, 0], "maxSwirl", "Peak swirl", "max |u_θ| (m/s)")
    per_run(axs[0, 1], "kineticEnergy", "Kinetic energy", "J")
    # Outflow equals inflow to round-off (bottom-left panel), so show where the outlet reverses instead.
    ax = axs[0, 2]
    ax.plot(ref.t, 100 * ref.backflowFraction, color=SERIES[0], lw=1.5)
    ax.set_title(
        f"Outlet faces with backflow (reference)\noutflow {np.median(ref.outletFlow):.4g} m³/s = inflow", loc="left"
    )
    ax.set_ylabel("% of outlet faces")
    ax.set_xlabel("Time (s)")
    ax.set_ylim(bottom=0)
    _grid(ax)
    ax = axs[1, 0]
    _log_points(ax, ref.t, ref.fluxRelativeError, SERIES[0], "flux mismatch")
    _log_points(ax, ref.t, ref.divergenceInf, SERIES[1], "max |div u| (1/s)")
    ax.legend(loc="best", markerscale=6)
    ax.set_title("Mass conservation (reference, exact zeros not shown)", loc="left")
    ax.set_xlabel("Time (s)")
    _grid(ax)
    ax = axs[1, 1]
    ax.plot(ref.t[1:], ref.pressureMax[1:], color=SERIES[1], lw=1.5, label="max")
    ax.plot(ref.t[1:], ref.pressureMin[1:], color=SERIES[0], lw=1.5, label="min")
    ax.legend(loc="best")
    ax.set_title("Gauge pressure range (reference)", loc="left")
    ax.set_ylabel("Pa")
    ax.set_xlabel("Time (s)")
    _grid(ax)
    ax = axs[1, 2]
    ax.plot(ref.t[1:], ref.maxCFL[1:], color=SERIES[0], lw=1.5)
    ax.axhline(results.config.cflLimit, color=MUTED, lw=1)
    ax.annotate(
        f"limit {results.config.cflLimit:g}",
        (ref.t[-1], results.config.cflLimit),
        xytext=(0, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=INK2,
        fontsize=8,
    )
    ax.set_ylim(0, results.config.cflLimit * 1.15)
    ax.set_title("Explicit stability number rate·dt", loc="left")
    ax.set_xlabel("Time (s)")
    _grid(ax)
    c = results.config
    fig.suptitle(f"Time history, {c.Nz} x {c.Nr} cells, dt = {c.dt:g} s", color=INK, fontweight="semibold")
    _save(fig, os.path.join(outputDir, "time_history.png"))


def plot_matrix_structure(fullSystem, exact, outputDir, blocks=2):
    """Sparsity: the full saddle system (first time blocks) vs the reduced/transformed systems."""
    nb = fullSystem.ny + fullSystem.np
    A = fullSystem.A.tocsr()[: blocks * nb, : blocks * nb]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    axs[0].spy(A, markersize=0.05, color=SERIES[0], rasterized=True)
    axs[0].set_title(
        f"Full frozen saddle system: first {blocks} of {fullSystem.N} time blocks\n"
        f"order {fullSystem.A.shape[0]:,}, nnz {fullSystem.A.nnz:,}",
        loc="left",
    )
    for ax, M, name in (
        (axs[1], exact.Ared, "Reduced  A_red = I − kron(S, K)"),
        (axs[2], exact.Atrans, f"Transformed  A_trans = I − kron(S^{exact.p}, K^{exact.p})"),
    ):
        ax.spy(M, markersize=0.3, color=SERIES[0], rasterized=True)
        ax.set_title(
            f"{name}\norder {M.shape[0]:,}, nnz {M.nnz:,}, κ₂ = {np.linalg.cond(M.toarray(), 2):.4g}", loc="left"
        )
    for ax in axs:
        ax.tick_params(labelsize=7)
        for s in ax.spines.values():
            s.set_visible(True)
    c = exact.config
    fig.suptitle(
        f"HHL matrices: 88x64 full system vs exact {c.Nz}x{c.Nr} reduction (N={exact.N})",
        color=INK,
        fontweight="semibold",
    )
    _save(fig, os.path.join(outputDir, "matrix_structure.png"))


def plot_matrix_conditioning(exact, tiny, outputDir):
    """Singular-value spectra, the propagator eigenvalues, and the condition numbers."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ax = axs[0]
    for k, (M, label) in enumerate(((exact.Ared, "A_red"), (exact.Atrans, "A_trans"))):
        s = np.linalg.svd(M.toarray(), compute_uv=False)
        ax.plot(np.arange(1, s.size + 1), s, color=SERIES[k], label=f"{label}  κ₂={s[0] / s[-1]:.4g}")
    ax.set_yscale("log")
    ax.legend(loc="best")
    _grid(ax)
    ax.set_xlabel("index (descending)")
    ax.set_ylabel("singular value")
    ax.set_title("Singular values, exact coarse reduction", loc="left")
    ax = axs[1]
    nK = exact.n
    K = -exact.Ared.toarray()[nK : 2 * nK, :nK]  # subdiagonal block of I - kron(S, K)
    ev = np.linalg.eigvals(K)
    # With small dt every eigenvalue of K sits near 1; (lambda-1)/dt is the frozen reduced generator.
    rate = (ev - 1) / exact.config.dt
    ax.axvline(0, color=AXIS, lw=1)
    ax.scatter(rate.real, rate.imag, s=16, color=SERIES[0], edgecolors=SURFACE, linewidths=1, zorder=3)
    _grid(ax)
    ax.set_xlabel("Re (λ − 1)/dt  (1/s)")
    ax.set_ylabel("Im (λ − 1)/dt  (1/s)")
    ax.set_title(
        f"Eigenvalues of the reduced frozen generator (K − I)/dt\nmax |λ(K)| = "
        f"{np.max(np.abs(ev)):.6f}, ‖K‖₂ = {np.linalg.norm(K, 2):.5f}",
        loc="left",
    )
    ax = axs[2]
    groups = [
        (f"exact {exact.config.Nz}x{exact.config.Nr}\norder {exact.Ared.shape[0]}", exact.kappa2Red, exact.kappa2Trans),
        (f"two-mode 88x64\norder {tiny.Ared.shape[0]}", tiny.kappa2Red, tiny.kappa2Trans),
    ]
    x = np.arange(len(groups))
    w = 0.36
    for k, label in enumerate(("A_red", "A_trans")):
        vals = [g[1 + k] for g in groups]
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, width=w, color=SERIES[k], label=label)
        for b_, v in zip(bars, vals):
            ax.annotate(
                f"{v:.3f}",
                (b_.get_x() + b_.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=INK2,
                fontsize=8,
            )
    ax.set_xticks(x, [g[0] for g in groups])
    ax.legend(loc="upper right")
    ax.set_ylabel("κ₂")
    ax.set_title(f"Condition number before/after P_p (N={exact.N}, p={exact.p})", loc="left")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    _save(fig, os.path.join(outputDir, "matrix_conditioning.png"))


def plot_conditioning(study, outputDir):
    """Grouped bars of the four condition numbers for every conditioning probe (log scale)."""
    s = study.summary
    labels = [f"t={t:g} s\nN={int(n)}" for t, n in zip(np.atleast_1d(s.StateTime), np.atleast_1d(s.N))]
    series = [
        ("Native full", s.NativeFullKappa2Estimate),
        ("Weighted full", s.EnergyFullKappa2Estimate),
        ("Divergence-free reduced", s.ReducedKappa2Estimate),
        ("Time transformed", s.TransformedKappa2),
    ]
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(labels) + 3), 4.8), constrained_layout=True)
    for k, (name, vals) in enumerate(series):
        vals = np.atleast_1d(vals)
        # kappa2 >= 1 for every matrix, so bars grow from 1 on the log axis.
        bars = ax.bar(x + (k - 1.5) * w, vals - 1, bottom=1, width=w * 0.92, color=SERIES[k], label=name)
        if k >= 2 or len(labels) <= 3:
            for b_, v in zip(bars, vals):
                ax.annotate(
                    f"{v:.3g}",
                    (b_.get_x() + b_.get_width() / 2, v),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color=INK2,
                    fontsize=7,
                )
    ax.set_yscale("log")
    ax.set_ylim(1, 3 * max(np.max(v) for _, v in series))
    ax.set_xticks(x, labels)
    ax.set_ylabel("κ₂ (2-norm condition number)")
    ax.grid(True, axis="y", which="major")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
    c = study.config
    ax.set_title(f"Conditioning of frozen windows on {c.Nz} x {c.Nr} cells, dt = {c.dt:g} s", loc="left", pad=26)
    _save(fig, os.path.join(outputDir, "conditioning.png"))
