"""Reproduce manuscript figure 3 from saved model results."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
from examples.plot_utils import BASE_STYLE, line_grid, panel, require_output, save_paper_png

OUTPUT_DIR = CASE_DIR / "output"

COLORS = ("#267DB5", "#D17B19", "#863568")
WIDTH_MM = 160
HEIGHT_MM = 90
W = WIDTH_MM / 25.4
METHODS = ("SNIA", "Strang", "SIA")
LINES = {
    "SNIA": "-",
    "Strang": (0, (3.5, 1.5)),
    "SIA": (0, (4, 1.2, 1, 1.2)),
}
INK = "#192E3D"
SALT_STYLE = {
    "SNIA": (COLORS[0], "o"),
    "Strang": (COLORS[1], "s"),
    "SIA": (COLORS[2], "D"),
}
STYLE = {
    **BASE_STYLE,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelpad": 1.65,
    "legend.fontsize": 8.2,
}


def load_benchmark(stem):
    arrays = OUTPUT_DIR / f"{stem}_data.npz"
    metrics = OUTPUT_DIR / f"{stem}_metrics.csv"
    require_output(arrays, metrics)
    with np.load(arrays, allow_pickle=False) as data:
        return dict(data), pd.read_csv(metrics)


def benchmark_data():
    a, at = load_benchmark("paper_figure6")
    b, bt = load_benchmark("salt_column")
    # The paper compares unaccelerated SIA with SNIA and Strang at matched intervals.
    at = at.loc[at.method.isin(METHODS)].copy()
    bt = bt.loc[bt.role.eq("comparison") & bt.method.isin(METHODS)].copy()
    for df in (at, bt):
        trials = df[["trial_1_s", "trial_2_s", "trial_3_s"]].to_numpy()
        # Check all three observations even when displaying only their median.
        np.testing.assert_allclose(
            np.sort(trials, axis=1), df[["time_min_s", "wall_time_seconds", "time_max_s"]]
        )
    for frame, col, levels in (
        (at, "cfl", 3),
        (bt, "logical_dt_days", 7),
    ):
        if (
            len(frame) != len(METHODS) * levels
            or set(frame.method) != set(METHODS)
            or frame.duplicated(["method", col]).any()
            or frame[col].nunique() != levels
            or not frame.repeats.eq(3).all()
        ):
            raise ValueError(
                f"Expected each method on {levels} matched {col} levels with three timings"
            )
        if not frame.loc[frame.method.eq("SIA"), "accelerate"].eq(False).all():
            raise ValueError("Expected unaccelerated SIA measurements")
    sia = bt.loc[bt.method.eq("SIA")]
    if not sia.sia_variant.eq("mass_action").all():
        raise ValueError("Regenerate test B with matched mineral integration")
    np.testing.assert_allclose(
        bt.cfl, bt.initial_velocity_m_d * bt.logical_dt_days / bt.grid_spacing_m
    )
    for df in (at, bt):
        np.testing.assert_allclose(
            df.transport_cfl, df.cfl / np.where(df.method.eq("Strang"), 2, 1)
        )
    return a, at, b, bt


def line_style(method, nested=False):
    """Use distinct open symbols for the three coupling schemes."""
    color, marker = SALT_STYLE[method]
    style = dict(
        color=color,
        ls=LINES[method],
        marker=marker,
        lw=1.0,
        mfc="white",
        mew=0.87,
        ms=3.55,
        clip_on=False,
    )
    if method == "Strang" and nested:
        style.update(mfc="white", ms=3.8, lw=1.0, mew=0.87, zorder=2.1)
    if method == "SIA":
        style.update(ms=4.5 if nested else 4.15, lw=1.06, mfc="white", zorder=2.2)
    return style


def legend(fig):
    handles = [
        Line2D([], [], label="Analytical solution", color="#202830", lw=1.0, ls=(0, (2.0, 1.85)))
    ]
    handles.extend(Line2D([], [], label=m, **line_style(m)) for m in METHODS)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        ncol=len(handles),
        fontsize=8.1,
        borderaxespad=0.42,
        handlelength=2.2,
        handletextpad=0.47,
        columnspacing=2.1,
    )


def neat_log(ax, direction, limits, values):
    axis = ax.xaxis if direction == "x" else ax.yaxis
    getattr(ax, "set_" + direction + "scale")("log")
    getattr(ax, "set_" + direction + "lim")(limits)
    axis.set_ticks(values)
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_locator(NullLocator())


def condition(ax, label):
    """Place the fixed Courant number in the same corner in both rows."""
    note = ax.text(
        0.94, 0.93, label, ha="right", va="top", transform=ax.transAxes, fontsize=7.5, color=INK
    )
    clear_vertical_grid_at(note)


def profile(ax, a, at):
    x = np.r_[0, a["x_paper_nodes_m"]]
    rows = at.loc[np.isclose(at.cfl, 1)].set_index("method")
    p = {
        m: np.r_[rows.loc[m, "boundary_endpoint_concentration"], a["profile__" + m + "__cfl_1"]]
        for m in METHODS
    }
    for m in METHODS:
        ax.plot(x, p[m], markevery=2 if m == "SIA" else None, **line_style(m))
    ax.plot(
        a["x_analytical_dense_m"],
        a["analytical_dense"],
        color="#202830",
        lw=0.92,
        ls=(0, (2.0, 1.85)),
        zorder=4,
    )
    ax.set(
        xlabel="Distance (m)",
        ylabel="Concentration, $C/C_0$",
        xlim=(-0.29, 6.26),
        ylim=(-0.075, 1.075),
        xticks=[0, 2, 4, 6],
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    condition(ax, "$Cr$ = 1")


def courant_style(method, dense):
    """Keep the three series readable at the closely spaced low Courant numbers."""
    style = line_style(method, nested=True)
    if dense:
        style.update(
            ms=3.9 if method == "SIA" else 3.2,
            mew=0.78,
        )
    return style


def response_axis(ax, low, high, ticks):
    """Pad a log axis to leave room for the open symbols and error bars."""
    if not 0 < low <= high < np.inf:
        raise ValueError("A log axis needs positive finite observations")
    pad = max(1.15, (high / low) ** 0.082)
    limits = (low / pad, high * pad)
    visible = [x for x in ticks if limits[0] < x < limits[1]]
    if len(visible) < 2:
        visible = np.geomspace(low, high, 4) if high > low else [low]
    neat_log(ax, "y", limits, visible)


def courant_panels(error_ax, time_ax, table, field):
    """Use linear Cr and log response axes with data limits local to each test."""
    # A stores RMSE of C/C0 as a fraction. B stores column-wide NRMSE in percent.
    factor = {"paper_node_rmse": 100.0, "aqueous_nrmse_pct": 1.0}[field]
    decay = field == "paper_node_rmse"
    for m in METHODS:
        df = table.loc[table.method == m].sort_values("cfl")
        style = courant_style(m, len(df) > 3)
        t = df.wall_time_seconds.to_numpy()
        # Panel c shows the medians. Panel f also shows the full timing range.
        if decay:
            time_ax.plot(df.cfl, t, **style)
        else:
            err = np.vstack((t - df.time_min_s.to_numpy(), df.time_max_s.to_numpy() - t))
            time_ax.errorbar(df.cfl, t, yerr=err, capsize=1.3, elinewidth=0.65, **style)
        if m == "Strang" and field == "paper_node_rmse":
            style.update(ms=4.7)
        if m == "SIA" and field == "paper_node_rmse":
            style.update(ms=3.6)
        error_ax.plot(df.cfl, df[field] * factor, **style)
    # The two panels in a row share exactly the same Cr interval. Include the
    # entire timing range, even when the median lies close to the frame.
    cr_min, cr_max = table.cfl.min(), table.cfl.max()
    pad = 0.06 * (cr_max - cr_min)
    for axis in (error_ax, time_ax):
        axis.set(xlabel="Courant number", xlim=(cr_min - pad, cr_max + pad), xticks=[0.1, 0.5, 1.0])

    error_ax.set_ylabel("NRMSE (%)")
    errors = table[field].to_numpy() * factor
    ticks = (0.3, 0.5, 1, 2, 5) if decay else (0.03, 0.1, 0.3, 1, 3)
    response_axis(error_ax, errors.min(), errors.max(), ticks)

    time_ax.set_ylabel("Wall time (s)")
    response_axis(
        time_ax,
        table.time_min_s.min(),
        table.time_max_s.max(),
        (0.2, 0.5, 1, 2, 3, 5, 10, 15, 20, 50, 100, 200),
    )


def draw_budget(ax, b, table, endpoint=False):
    """Cumulative CHD outflow (undefined at t=0) or discharge reconstructed from endpoint K."""
    selected = table.loc[np.isclose(table.logical_dt_days, 0.25)].set_index("method")
    ax.axhline(0.0, color="#8A9AA5", lw=0.6)
    for j, m in enumerate(METHODS):
        stem = m + "_0p25_"
        keep = slice(0 if endpoint else 1, None)
        t = b[stem + "days"][keep]
        idx = np.searchsorted(b["reference_days"], t)
        np.testing.assert_allclose(b["reference_days"][idx], t, rtol=0.0, atol=1e-11)
        field, ref, metric = (
            ("discharge", "reference_discharge_curve", "discharge_error_pct")
            if endpoint
            else ("outflow_m3", "reference_outflow_curve_m3", "outflow_m3_error_pct")
        )
        err = 100 * (b[stem + field][keep] / b[ref][idx] - 1)
        np.testing.assert_allclose(abs(err[-1]), selected.loc[m, metric], atol=1e-10)
        style = line_style(m)
        style["ms"] = 3.4 if j < 2 else 3.65
        style["lw"] = 1.18
        ax.plot(t, err, markevery=((2, 2, 1)[j], 6), **style)
        label_offset = (0.0, -1.65, 1.65)[j] if endpoint else 0.0
        ax.annotate(
            f"{err[-1]:+.2f}".replace("-", "−"),
            (t[-1], err[-1]),
            xytext=(2.5, label_offset),
            textcoords="offset points",
            color=style["color"],
            va="center",
            fontsize=7.15,
        )
    ax.set(
        xlim=(-0.32, 13.25),
        xticks=[0, 2, 4, 6, 8, 10],
        ylim=(-0.24, 0.805),
        yticks=[-0.2, 0, 0.2, 0.4, 0.6],
        xlabel="Time (d)",
        ylabel="Relative error in $V$ (%)",
    )
    if endpoint:
        ax.set(
            ylim=(-0.065, 2.10), yticks=[0, 0.4, 0.8, 1.2, 1.6], ylabel="Relative error in Q (%)"
        )
    # Keep the column of endpoint values clear of the horizontal guides.
    left, right = ax.get_xlim()
    end = (ax.get_xticks()[-1] - left) / (right - left)
    for guide in ax.get_ygridlines():
        guide.set_xdata((0, end))
    condition(ax, f"$Cr_0$ = {selected.cfl.iloc[0]:.3f}")


def figure_03(d):
    a, at, b, bt = d
    fig, axes = plt.subplots(2, 3, figsize=(W, HEIGHT_MM / 25.4))
    fig.subplots_adjust(left=0.074, right=0.988, bottom=0.096, top=0.874, wspace=0.292, hspace=0.45)
    ax = axes.ravel()
    legend(fig)
    titles = (
        "Solute concentration",
        "Concentration error",
        "Computation time",
        "Cumulative outflow error",
        "Concentration error",
        "Computation time",
    )
    for axis, letter, title in zip(ax, "abcdef", titles, strict=True):
        panel(axis, letter, title, pad=4.6, gap=9.0, size=7.8)
        axis.tick_params(axis="both", pad=2.3)
        line_grid(axis)
    profile(ax[0], a, at)
    courant_panels(ax[1], ax[2], at, "paper_node_rmse")
    draw_budget(ax[3], b, bt)
    courant_panels(ax[4], ax[5], bt, "aqueous_nrmse_pct")
    return fig


def clear_vertical_grid_at(label):
    """Interrupt only the part of each vertical gridline under a text label."""
    ax = label.axes
    fig = ax.figure
    bounds = label.get_window_extent(fig.canvas.get_renderer()).padded(fig.dpi / 72)
    box = bounds.transformed(ax.transAxes.inverted())
    for x, guide in zip(ax.get_xticks(), ax.get_xgridlines(), strict=True):
        if bounds.x0 <= ax.get_xaxis_transform().transform((x, 0))[0] <= bounds.x1:
            guide.set_ydata([0, box.y0, np.nan, box.y1, 1])


def main():
    data = benchmark_data()
    save_paper_png(OUTPUT_DIR / "ex019.png", figure_03, data, style=STYLE)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
