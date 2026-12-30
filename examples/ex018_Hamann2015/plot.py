"""Reproduce manuscript figures 6, 7 from saved model results."""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from flopy.utils import CellBudgetFile
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import RegularGridInterpolator

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
from examples.plot_utils import (
    colorbar_style,
    line_grid,
    panel,
    require_output,
    save_paper_png,
    saved_frame,
)

OUTPUT_DIR = CASE_DIR / "output"
SIMULATION_DIR = CASE_DIR / "simulation"

W = 160 / 25.4  # inches
COLORS = ("#267DB5", "#D17B19", "#863568")
PHASES = ("Calcite", "Gypsum", "Halite")
PHASE_COLORS = ("#80B7B2", "#D49A57", "#627F8A")
INK = "#152F40"
LABEL = "#405968"
DEPTH = 0.50
CUTOFF = 1.0e-6  # mol per litre of bulk medium
PROFILE_COLORS = (COLORS[0], "#18988B", *COLORS[1:])
TRANSECT = (50.0, 100.0)
HALITE_OFFSET = 1.0e-4  # mol/L bulk, below the smallest positive halite value


def load_auxmixed():
    folder = OUTPUT_DIR / "auxmixed"
    budget_path = SIMULATION_DIR / "auxmixed" / "gwf_model.bud"
    with np.load(folder / "results.npz", allow_pickle=False) as archive:
        dx, dz = archive["delr"], archive["delv"]
        years, results = archive["years"], archive["results"]
        headings = archive["headings"].tolist()
        evaporation = archive["evaporation_mm_yr"]
    if not np.isclose(years[0], 0.0) or not np.isclose(years[-1], 6000.0):
        raise ValueError("The AUXMIXED run must cover years 0 through 6000")
    if not np.isfinite(results).all() or np.any(dx <= 0) or np.any(dz <= 0):
        raise ValueError("Invalid AUXMIXED results or cell dimensions")
    xe = np.r_[0.0, dx.cumsum()]
    ze = np.r_[0.0, dz.cumsum()]
    np.testing.assert_allclose([xe[-1], ze[-1]], [100.0, 10.0])
    shape = (len(dz), len(dx))
    flow = dict(
        x_edges_m=xe,
        depth_edges_m=ze,
        evaporation_mm_yr=evaporation,
        time_yr=np.array([1, 20, 40, 70, 1000, 2000, 3000, 5000, 6000]),
    )
    with CellBudgetFile(budget_path, precision="double") as budget:
        stamps = np.array(budget.get_times())
        for yr in flow["time_yr"]:
            idx = saved_frame(years, yr)
            time = stamps[saved_frame(stamps / 365.25, yr)]
            flux = budget.get_data(text="DATA-SPDIS", totim=time)[0]
            np.testing.assert_array_equal(flux["node"], np.arange(1, results.shape[-1] + 1))
            flow[f"density_{yr}_kg_m3"] = results[idx, headings.index("RHO")].reshape(shape) * 1000
            flow[f"qx_{yr}_m_d"] = flux["qx"].reshape(shape)
            flow[f"qdown_{yr}_m_d"] = -flux["qz"].reshape(shape)
    # Subtract the initial inventories before weighting the upper 0.5 m by thickness.
    phases = [headings.index(phase) for phase in PHASES]
    states = results[:, phases].reshape(len(years), len(phases), *shape)
    net = states - states[:1]
    overlap = np.diff(np.minimum(ze, DEPTH))
    np.testing.assert_allclose(overlap.sum(), DEPTH)
    zonation = dict(
        x_edges_m=xe,
        depth_edges_m=ze,
        time_yr=years,
        phase_names=np.array(PHASES),
        averaging_thickness_m=DEPTH,
        net_change=net,
        mean_change=np.einsum("tmzx,z->tmx", net, overlap / DEPTH),
    )
    return flow, zonation


def density_bar(fig, ax, im):
    pos = ax.get_position()
    height = 72 * fig.get_figheight()
    ca = fig.add_axes([pos.x0, pos.y0 - 17.6 / height, pos.width, 4.5 / height])
    cb = colorbar_style(fig.colorbar(im, cax=ca, orientation="horizontal"))
    cb.set_label("Density (kg m$^{-3}$)", fontsize=7.7, labelpad=0.95)
    cb.ax.tick_params(labelsize=7.15, pad=1.1)
    cb.formatter = mpl.ticker.ScalarFormatter(useOffset=False)
    cb.locator = MaxNLocator(3)
    cb.update_ticks()


def draw_section(fig, d, left, right, bottom_pt):
    """剖面的水平和竖直方向使用同一比例，通量箭头从实际边界条件取样。"""
    xe, ze = d["x_edges_m"], d["depth_edges_m"]
    evap = d["evaporation_mm_yr"]
    start = len(xe) - 1 - len(evap)
    split = xe[start]
    length, depth = xe[-1], ze[-1]
    width_pt, height_pt = fig.get_size_inches() * 72
    pt_per_m = (right - left) * width_pt / length
    ax = fig.add_axes(
        [left, bottom_pt / height_pt, right - left, depth * pt_per_m / height_pt], label="section"
    )
    ink, blue, ochre = "#193343", "#17669D", "#AD5017"
    ax.set(
        xlim=(0, length),
        ylim=(depth, 0),
        yticks=[0, 5, 10],
        xticks=[0, split, length],
        facecolor="#F6F9FA",
    )
    ax.set_ylabel("Depth (m)", labelpad=2)
    ax.tick_params(labelbottom=False)
    ax.vlines(xe[1:-1], 0, depth, color="#9FB5C1", lw=0.26, snap=False)
    ax.hlines(ze[1:-1], 0, length, color="#9FB5C1", lw=0.26, snap=False)

    def label(x, dy, text, **kw):
        ax.annotate(
            text, (x, 0), xytext=(0, dy), textcoords="offset points", annotation_clip=False, **kw
        )

    panel(
        ax,
        "a",
        f"Model grid and boundary conditions ({len(xe) - 1} columns × {len(ze) - 1} layers)",
        pad=39,
    )
    recharge = 80  # mm/yr, ex018
    unit = r"mm yr$^{-1}$"
    label(
        0.63 * split,
        25,
        f"Recharge ({recharge} {unit})",
        ha="center",
        color=blue,
        fontsize=8.1,
        weight="bold",
    )
    label(
        (split + length) / 2,
        25,
        "Evaporation",
        ha="center",
        color=ochre,
        fontsize=8.1,
        weight="bold",
    )
    # 计算结果存储的是单元中心通量，线性外推到蒸发区两端。
    cx = (xe[start:-1] + xe[start + 1 :]) / 2
    rate = np.poly1d(np.polyfit(cx, evap, 1))
    np.testing.assert_allclose(rate(cx), evap)
    for x, ha in [(split, "left"), (length, "right")]:
        label(x, 25, f"{rate(x):.0f} {unit}", ha=ha, fontsize=7.75, color=ochre)

    for x0, x1, color in [(0, split, blue), (split, length, ochre)]:
        ax.plot(
            [x0, x1], [0, 0], lw=1.05, color=color, solid_capstyle="butt", clip_on=False, zorder=4
        )
        for x in np.linspace(x0, x1, 10, endpoint=False) + (x1 - x0) / 20:
            flux = -recharge if x < split else rate(x)
            span = abs(flux) * 0.20
            tail, tip = (2, 2 + span) if flux > 0 else (2 + span, 2)
            ax.arrow(
                x,
                -tail / pt_per_m,
                0,
                (tail - tip) / pt_per_m,
                width=0.95 / pt_per_m,
                head_width=4.4 / pt_per_m,
                head_length=4.5 / pt_per_m,
                length_includes_head=True,
                lw=0,
                fc=color,
                clip_on=False,
            )

    # CHD 只设在左上角的第一个单元，并不覆盖整个左边界。
    ref = (xe[1] / 2, ze[1] / 2)
    ax.plot(*ref, "o", ms=4, mec="white", mew=0.6, color=ink, clip_on=False, zorder=5)
    label(0, 25, "Fixed head (10 m)", ha="left", color=ink, fontsize=8.1)
    ax.plot([ref[0], ref[0]], [ref[1], -22 / pt_per_m], color=ink, lw=0.65, clip_on=False)
    for x, name, ha in [
        (0, "Basin margin", "left"),
        (split, "Playa margin", "center"),
        (length, "Basin center", "right"),
    ]:
        ax.annotate(
            f"{name} ({x:.0f} m)",
            (x, depth),
            xytext=(0, -4),
            textcoords="offset points",
            va="top",
            ha=ha,
            fontsize=7.75,
            color=ink,
        )


def figure_06(d, *, with_section=True):
    """Use equal horizontal and vertical scales for a and a wider view for b–j."""
    first_letter = "b" if with_section else "a"
    xe, ze = d["x_edges_m"], d["depth_edges_m"]
    xc = (xe[1:] + xe[:-1]) / 2
    zc = (ze[1:] + ze[:-1]) / 2
    width = W * 72
    left, right = 28 / width, 1 - 13 / width
    top, panel_h, gap, pitch = 115 if with_section else 18, 51, 19, 101
    bottom_space = 50
    height = top + 2 * pitch + panel_h + bottom_space
    fig = plt.figure(figsize=(W, height / 72))
    if with_section:
        bottom = height - 49 - (right - left) * width * ze[-1] / xe[-1]
        draw_section(fig, d, left, right, bottom)
    panel_w = ((right - left) * width - 2 * gap) / 3
    axs = fig.subplots(
        3,
        3,
        gridspec_kw=dict(
            left=left,
            right=right,
            top=1 - top / height,
            bottom=bottom_space / height,
            wspace=gap / panel_w,
            hspace=pitch / panel_h - 1,
        ),
    )
    xg = np.linspace(xc[0], xc[-1], 280)
    zg = np.linspace(zc[0], zc[-1], 100)
    X, Z = np.meshgrid(xg, zg)
    points = np.column_stack([Z.ravel(), X.ravel()])
    for i, (ax, t) in enumerate(zip(axs.flat, d["time_yr"], strict=True)):
        rho = d[f"density_{t}_kg_m3"]
        xp = np.r_[xe[0], xc, xe[-1]]
        zp = np.r_[ze[0], zc, ze[-1]]
        im = ax.contourf(
            xp,
            zp,
            np.pad(rho, 1, mode="edge"),
            levels=np.linspace(float(rho.min()), float(rho.max()), 25),
            cmap="turbo",
        )
        u = RegularGridInterpolator((zc, xc), d[f"qx_{t}_m_d"])(points).reshape(Z.shape)
        v = RegularGridInterpolator((zc, xc), d[f"qdown_{t}_m_d"])(points).reshape(Z.shape)
        ax.streamplot(xg, zg, u, v, color="white", density=0.7, linewidth=0.6, arrowsize=0.55)
        ax.set(xlim=(0, 100), ylim=(10, 0), xticks=[0, 50, 100], yticks=[0, 5, 10])
        ax.tick_params(pad=1.7)
        if i % 3 == 0:
            ax.set_ylabel("Depth (m)", labelpad=2)
        panel(ax, chr(ord(first_letter) + i), f"{t:,} yr")
        density_bar(fig, ax, im)
    fig.text((left + right) / 2, 3 / height, "Distance (m)", ha="center")
    return fig


def _plan(ax):
    """An idealized plan, deliberately independent of numerical band widths."""
    from matplotlib.patches import Circle

    panel(ax, "d", "Bull’s-eye zonation in plan view")
    ax.set_axis_off()
    box = ax.get_position()
    w, h = 72 * ax.figure.get_size_inches() * (box.width, box.height)
    ax.set(xlim=(0, w), ylim=(0, h))
    r = min((h - 5) / 2, 52.0)
    cx, cy = r + 23, h / 2
    for frac, color in zip([1.0, 0.65, 0.28], PHASE_COLORS, strict=True):
        ax.add_patch(Circle((cx, cy), r * frac, fc=color, ec="white", lw=0.8))
    # A–B is the one-sided part of the section under the evaporation zone.
    ax.plot([cx - r, cx], [cy, cy], color="white", lw=1.25)
    ax.scatter([cx - r, cx], [cy] * 2, s=17, facecolor=INK, edgecolor="white", linewidth=0.8)
    ax.text(cx - r - 4, cy, "A", weight="bold", ha="right", va="center", fontsize=8)
    ax.text(cx + 1, cy - 4, "B", color="white", weight="bold", ha="center", va="top", fontsize=8)
    for i, (frac, ang) in enumerate(((0.87, 43), (0.5, 17), (0.15, 0))):
        x0 = cx + r * frac * np.cos(np.deg2rad(ang))
        y0 = cy + r * frac * np.sin(np.deg2rad(ang))
        x1, y1 = cx + r + 5, cy + (1 - i) * 25
        ax.plot([x0, x1 - 5, x1], [y0, y1, y1], color=INK, lw=0.64)
        ax.scatter(x0, y0, s=9, fc="white", ec=INK, linewidth=0.55, zorder=3)
        ax.text(x1 + 3, y1, PHASES[i], fontsize=8, va="center")


def _bands(ax, xe, means):
    """Mark *all* qualifying cells, including any disjoint intervals."""
    panel(ax, "e", "Simulated net precipitation at 6,000 yr")
    ax.set_xlim(50, 100)
    ax.set_ylim(-0.50, 2.83)
    ax.set_xticks(np.arange(50, 101, 10))
    ax.set_yticks([2, 1, 0], labels=PHASES)
    ax.tick_params(axis="y", pad=4, length=2.3)
    ax.set_xlabel("Distance along the model section, $x$ (m)", labelpad=3)
    ax.text(0.026, 0.88, "A   Playa margin", va="bottom", fontsize=7.6, transform=ax.transAxes)
    ax.text(
        0.974,
        0.88,
        "B   Basin center",
        va="bottom",
        ha="right",
        fontsize=7.6,
        transform=ax.transAxes,
    )
    for i, (row, color) in enumerate(zip(means, PHASE_COLORS, strict=True)):
        y = 2 - i
        keep = (row > CUTOFF) & (xe[:-1] >= 50.0)
        boundaries = np.flatnonzero(np.diff(np.r_[0, keep.astype(int), 0]))
        for left, right in boundaries.reshape(-1, 2):
            ax.barh(
                y, xe[right] - xe[left], height=0.44, left=xe[left], fc=color, ec="black", lw=0.5
            )
        width = np.diff(xe)[keep].sum()
        ax.text(101.5, y, f"{width:.1f} m", fontsize=8, va="center", ha="left", color=INK)
    ax.text(101.5, 2.52, "Width", fontsize=7.4, color=LABEL, va="center")
    ax.tick_params(labelsize=7.6)


def _halite_scale(v):
    """A single shifted log transform, defined at zero and labelled in physical units."""
    return np.log1p(v / HALITE_OFFSET)


def _halite_inverse(y):
    return HALITE_OFFSET * np.expm1(y)


def _halite_break(ax, drop):
    """Place zero on a separate baseline below the positive log axis."""
    ax.set_yscale("log", nonpositive="mask")
    ax.set_ylim(1.0e-4, 1.0e3)
    ax.set_yticks(10.0 ** np.arange(-4, 4))
    ax.spines["bottom"].set_position(("outward", drop))
    ax.spines["bottom"].set_zorder(1)
    # Draw the separate zero tick and a pair of diagonal break marks in points.
    tr = ax.transAxes + mpl.transforms.ScaledTranslation(0, -drop / 72, ax.figure.dpi_scale_trans)
    ax.annotate(
        "0",
        (0, 0),
        xycoords=tr,
        xytext=(-5.7, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.1,
        color=LABEL,
        annotation_clip=False,
    )
    ax.plot(0, 0, marker=0, ms=2.7, mew=0.6, color=LABEL, transform=tr, clip_on=False)
    point = mpl.transforms.Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans
    point += mpl.transforms.ScaledTranslation(0, 0, tr)
    middle = drop / 2
    for xs, ys in [
        ([0, 0], [0, middle - 1.4]),
        ([0, 0], [middle + 1.4, drop]),
        ([-2.6, 2.6], [middle - 2.5, middle - 0.3]),
        ([-2.6, 2.6], [middle + 0.3, middle + 2.5]),
    ]:
        ax.plot(xs, ys, lw=0.65, color=LABEL, transform=point, clip_on=False)
    return ax.get_xaxis_transform() + mpl.transforms.ScaledTranslation(
        0, -drop / 72, ax.figure.dpi_scale_trans
    )


def _profiles(axis, fig, xe, times, mean, *, broken=False):
    from matplotlib.lines import Line2D

    centers = (xe[:-1] + xe[1:]) / 2
    years = (2000, 4000, 5000, 6000)
    rows = [saved_frame(times, yr) for yr in years]
    visible = (centers >= TRANSECT[0]) & (centers <= TRANSECT[1])
    x, values = centers[visible], mean[rows][:, :, visible]
    left, gap, right = 30, 27, 10
    pw = (W * 72 - left - right - gap * 2) / 3
    drop = 16 if broken else 0
    main = [axis(left + i * (pw + gap), 35, pw, 83 - (drop if i == 2 else 0)) for i in range(3)]
    common = dict(
        ls="-", lw=1.12, solid_capstyle="round", marker="o", ms=2.95, mfc="white", mew=0.8
    )
    y_ticks = ([0, 0.1, 0.2, 0.3, 0.4], [0, 5, 10, 15, 20], np.r_[0.0, 10.0 ** np.arange(-3, 4)])
    for i, (ax, phase) in enumerate(zip(main, PHASES, strict=True)):
        panel(ax, "abc"[i], phase, pad=7.4)
        ax.set_xticks(np.arange(50, 101, 10))
        ax.set_xlim(TRANSECT[0] - 0.9, TRANSECT[1] + 0.9)
        if i == 2:
            if broken:
                zero_transform = _halite_break(ax, drop)
            else:
                ax.set_yscale("function", functions=(_halite_scale, _halite_inverse))
                ax.set_ylim(-0.48 * HALITE_OFFSET, 1.65e3)
                ax.set_yticks(y_ticks[i], labels=["0", *[rf"$10^{{{k}}}$" for k in range(-3, 4)]])
            ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        else:
            top = y_ticks[i][-1]
            ax.set_ylim(-0.05 * top, 1.045 * top)
            ax.set_yticks(y_ticks[i])
        ax.set_xlabel("Distance, $x$ (m)", labelpad=3)
        low, high = ax.get_ylim()
        plotted = values[:, i]
        if i == 2 and broken:
            plotted = plotted[plotted != 0]
        if np.any((plotted < low) | (plotted > high)):
            raise ValueError(f"Check the y limits for {phase}.")
        line_grid(ax)
        ax.tick_params(labelsize=7.4, width=0.6, length=2.5, pad=2.1)
        if i == 2:
            ax.tick_params(axis="y", pad=3.5)

        # Keep the original grid for all curves; only thin the markers.
        for j, color in enumerate(PROFILE_COLORS):
            v = values[j, i]
            if i == 2:
                # Skip only all-zero profiles. Keep the baseline of later ones.
                if not np.any(v > 0):
                    continue
                pos = np.flatnonzero(v > 0)
                heights = _halite_scale(v[pos])
                levels = np.linspace(heights.min(), heights.max(), 4)
                marks = pos[np.unique(np.abs(heights[:, None] - levels).argmin(axis=0))]
                flat = np.flatnonzero(v == 0)
                if flat.size:
                    k = flat[np.argmin(abs(x[flat] - (55.0 + 10 * j)))]
                    if broken:
                        ax.plot(
                            x,
                            np.ma.masked_where(v != 0, v),
                            color=color,
                            transform=zero_transform,
                            clip_on=False,
                            lw=common["lw"],
                        )
                        ax.plot(
                            x[k],
                            0,
                            color=color,
                            transform=zero_transform,
                            clip_on=False,
                            zorder=3,
                            **common,
                        )
                        v = np.ma.masked_less_equal(v, 0)
                    else:
                        marks = np.unique(np.r_[marks, k])
            else:
                if i == 0:
                    targets = [
                        60.0,
                        66.0,
                        72.0,
                        78.0,
                        84.0,
                        90.0,
                        93.0,
                        (98.0, 97.4, 99.3, 98.0)[j],
                    ]
                else:
                    targets = [55.0 + 10 * j, 92.7, 95.0, 97.5, 100.0]
                marks = np.unique(np.abs(x[:, None] - targets).argmin(axis=0))
            ax.plot(x, v, color=color, lw=common["lw"], solid_capstyle="round")
            ax.plot(
                x[marks],
                v[marks],
                color=color,
                marker=common["marker"],
                ms=common["ms"],
                mew=common["mew"],
                mfc="white",
                ls="none",
                zorder=3,
                clip_on=False,
            )
    main[0].set_ylabel("Δ$M$ (mol L$^{-1}$ bulk)", labelpad=3)
    fig.legend(
        handles=[
            Line2D([], [], label=f"{yr:,} yr", color=c, **common)
            for yr, c in zip(years, PROFILE_COLORS, strict=True)
        ],
        loc="center",
        bbox_to_anchor=(0.51, 1 - 8 / (fig.get_figheight() * 72)),
        ncol=4,
        handlelength=2.7,
        columnspacing=2.25,
        borderpad=0,
        fontsize=8.1,
    )


def zonation_figure(xe, times, mean, *, overview=False, broken=False):
    """Profiles a–c above the conceptual plan and corresponding A–B transect (d–e)."""
    height = 151 if overview else 291
    fig = plt.figure(figsize=(W, height / 72))
    width = W * 72

    def axis(left, top, w, h):
        return fig.add_axes([left / width, 1 - (top + h) / height, w / width, h / height])

    if not overview:
        _profiles(axis, fig, xe, times, mean, broken=broken)
    top = height - 133
    _plan(axis(4, top, 163, 105))
    _bands(axis(207, top, width - 207 - 32, 105), xe, mean[-1])
    return fig


def main():
    require_output(
        OUTPUT_DIR / "auxmixed" / "results.npz", SIMULATION_DIR / "auxmixed" / "gwf_model.bud"
    )
    flow, zonation = load_auxmixed()

    np.testing.assert_array_equal(zonation["phase_names"], PHASES)
    np.testing.assert_allclose(zonation["averaging_thickness_m"], DEPTH)
    np.testing.assert_allclose(zonation["x_edges_m"], flow["x_edges_m"])
    np.testing.assert_allclose(zonation["depth_edges_m"], flow["depth_edges_m"])
    edges = zonation["x_edges_m"]
    precipitating = (zonation["mean_change"][-1] > CUTOFF) & (edges[:-1] >= 50.0)
    widths_m = precipitating @ np.diff(edges)
    print(f"Maximum density at 6000 yr = {flow['density_6000_kg_m3'].max():.2f} kg/m³")
    for mineral, width in zip(PHASES, widths_m, strict=True):
        print(f"{mineral} precipitation zone = {width:.2f} m")
    save_paper_png(OUTPUT_DIR / "ex018_fig06.png", figure_06, flow)
    save_paper_png(
        OUTPUT_DIR / "ex018_fig07.png",
        zonation_figure,
        edges,
        zonation["time_yr"],
        zonation["mean_change"],
        style={"text.color": INK, "axes.labelcolor": INK},
    )


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
