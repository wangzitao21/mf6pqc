"""Reproduce manuscript figures 10, 11, 12 from saved model results."""

import json
import string
import sys
from dataclasses import fields
from pathlib import Path

import flopy
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, PowerNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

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
VOLUME_COLORS = ["#80B7B2", "#C7CBCB", "#D49A57", "#D8D2C8", "#B9C6C9", "#C9C1B5", "#8FA5AA"]
SCENARIOS = ("S00", "S10", "S01", "S11")
SCENARIO_COLORS = ("#80868C", *COLORS)
KMAP = LinearSegmentedColormap.from_list(
    "hydraulic", ["#F6F1E6", "#D8E6DF", "#A8D3CE", "#68B2B7", "#367F9D", "#204E70"]
)
LABELS = [
    "S00 · Fixed properties",
    "S10 · Density feedback",
    "S01 · Porosity–$K$ feedback",
    "S11 · Both feedbacks",
]
QMAP = LinearSegmentedColormap.from_list(
    "flow", ["#fffdf7", "#cae5dc", "#76bdbb", "#348d9b", "#225f7b"]
)
CMAP = LinearSegmentedColormap.from_list(
    "potassium", ["#fcf9f1", "#f3dfb4", "#e3b97f", "#cf855f", "#a85858"]
)
DESCRIPTIONS = ("Fixed properties", "Density only", "Porosity and $K$ only", "Both feedbacks")
RMAP = LinearSegmentedColormap.from_list(
    "enhancement", ["#fcfaf5", "#f4e3bc", "#e8bc76", "#cf874b", "#a75c3e"]
)


def load_scenarios():
    from examples.ex020_Brine_Feedback2D.modflow_model import ChemistryConfig, Config

    def load(scenario: str) -> dict:
        label = f"{scenario}_shallow"
        p = OUTPUT_DIR / label
        meta = json.loads((p / "metadata.json").read_text(encoding="utf-8-sig"))
        if meta["scenario"] != scenario:
            raise ValueError(f"Unexpected scenario in {p}")
        chemistry = ChemistryConfig(**meta["chemistry"])
        config = Config(
            **{k: v for k, v in meta["config"].items() if k in {f.name for f in fields(Config)}}
        )
        r = np.load(p / "results.npy")
        headings = (p / "results_headings.txt").read_text(encoding="utf-8-sig").splitlines()
        times = np.load(p / "results_times.npy")
        phi = np.load(p / "results_porosity.npy")
        k = np.load(p / "results_K.npy")
        aq = np.load(p / "aqueous_transport.npy")
        k0 = np.load(p / "initial_K.npy")
        carn = r[:, headings.index("Carnallite")]
        sylvite = r[:, headings.index("Sylvite")]
        polyhalite = r[:, headings.index("Polyhalite")]
        depletion = (carn[0] - carn) / carn[0]
        qx = []
        qz = []
        with flopy.utils.CellBudgetFile(
            SIMULATION_DIR / label / "flow.bud", precision="double"
        ) as bud:
            for t in times[1:]:
                sp = bud.get_data(text="DATA-SPDIS", totim=float(t))[0]
                qx.append(sp["qx"].reshape(config.nz, config.nx))
                qz.append(sp["qz"].reshape(config.nz, config.nx))
        # Heads and fluxes are first available after the first flow solve.
        qx = np.stack(qx)
        qz = np.stack(qz)
        heads = np.load(p / "heads.npy").reshape(-1, config.nz, config.nx)
        if len(heads) != len(times) - 1:
            raise ValueError(f"Hydraulic heads must align with results_times[1:] in {p}")
        krow = meta["components"].index("K")
        potassium = (aq[:, krow] * phi).sum(axis=1) + (carn + sylvite + 2 * polyhalite).sum(axis=1)
        potassium *= config.cell_volume * 1000
        recovered = (
            potassium[0]
            + config.injection_rate * meta["injection_mol_L"][krow] * times * 1000
            - potassium
        )
        return dict(
            config=config,
            chemistry=chemistry,
            times=times,
            k=k,
            k0=k0,
            solute_K=aq[:, krow],
            depletion=depletion,
            qx=qx,
            qz=qz,
            heads=heads,
            recovered_K_mol=recovered,
        )

    def focus(d):
        ix = int(np.argmin(abs(d["config"].x - 300)))
        profiles = np.maximum(d["qx"][:, :, ix], 0.0)
        n = int(np.ceil(d["config"].nz * 0.2))
        return np.sort(profiles, axis=1)[:, -n:].sum(axis=1) / profiles.sum(axis=1)

    ds = {s: load(s) for s in SCENARIOS}
    for scenario, values in ds.items():
        if not np.array_equal(values["times"], ds["S00"]["times"]):
            raise ValueError(f"Inconsistent output times for {scenario} and S00")
    chemistry = ds["S00"]["chemistry"]
    fractions = chemistry.mineral_volume_fractions

    setup_data = {
        "K0": ds["S00"]["k0"].reshape(ds["S00"]["config"].nz, ds["S00"]["config"].nx),
        "mineral_names": np.array(["Pore space", *fractions, "Inert solid"]),
        "bulk_volume_percent": np.array(
            [chemistry.porosity, *fractions.values(), chemistry.inert_fraction]
        )
        * 100,
    }

    config = ds["S00"]["config"]
    section_data = {
        "K0": ds["S00"]["k0"].reshape(config.nz, config.nx),
        "x": config.x,
        "depth": config.height - config.z,
    }
    times = ds["S00"]["times"]
    idx = saved_frame(times, 1600)
    for key in ["depletion", "solute_K", "heads", "qx", "qz"]:
        frame = idx - 1 if key in {"heads", "qx", "qz"} else idx
        section_data[key] = np.stack(
            [d[key][frame].reshape(config.nz, config.nx) for d in ds.values()]
        )

    config = ds["S11"]["config"]
    d = ds["S11"]
    evolution_days = np.array([400, 2400])
    idx = np.array([saved_frame(times, t) for t in evolution_days])
    history_data = {
        "x": config.x,
        "depth": config.height - config.z,
        "time": d["times"],
        "evolution_days": evolution_days,
        "ratio": (d["k"][idx] / d["k0"]).reshape(-1, config.nz, config.nx),
        "evolution_qx": d["qx"][idx - 1],
        "evolution_qz": d["qz"][idx - 1],
    }
    history_data["removed"] = np.stack([d["depletion"].mean(axis=1) for d in ds.values()])
    history_data["recovered"] = np.stack([d["recovered_K_mol"] for d in ds.values()])
    history_data["head_excess"] = np.stack(
        [
            d["heads"][:, d["config"].inlet_layers, 0].mean(axis=1) - d["config"].outlet_head
            for d in ds.values()
        ]
    )
    history_data["focus"] = np.stack([focus(d) for d in ds.values()])

    return setup_data, section_data, history_data


def scenario_style(i):
    """The two digits indicate density feedback and porosity–K feedback, in that order."""
    density, medium = SCENARIOS[i][1:]
    color = SCENARIO_COLORS[i]
    return dict(
        color=color,
        linestyle=(0, (3.3, 2.35)) if density == "1" else "-",
        lw=1.04 if density == "1" else 0.96,
        marker="s" if medium == "1" else "o",
        ms=2.96 if medium == "1" else 3.2,
        mfc=color if density == "1" else "white",
        mec=color,
        mew=0.82,
        solid_capstyle="butt",
    )


def feedback_table(ax):
    """Show which properties are updated in each of the four simulations."""
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    panel(ax, "b", "Feedback scenarios")
    ink = "#182D3B"
    centers = (0.18, 0.493, 0.806)
    edges = (0.354, 0.632, 0.998)
    fill = tuple(1 - (1 - v) * 0.24 for v in to_rgb(VOLUME_COLORS[0]))
    for x, title in zip(centers, ("Scenario", "Density", "Porosity and $K$"), strict=True):
        ax.text(x, 0.926, title, ha="center", va="center", fontsize=8.05, color=ink)
    h = 0.187
    for i, name in enumerate(SCENARIOS):
        y = 0.839 - i * 0.214 - h / 2
        ax.add_patch(Rectangle((0.002, y - h / 2), 0.996, h, fc="none", ec="#161D24", lw=0.55))
        ax.plot(
            [0.092 - 0.139 / 2, 0.092, 0.092 + 0.139 / 2],
            [y] * 3,
            markevery=[1],
            **scenario_style(i),
        )
        ax.text(0.252, y, name, ha="center", va="center", color=ink, fontsize=8.2)
        for x in edges[:-1]:
            ax.plot([x, x], [y - h / 2, y + h / 2], color="#ADB9C0", lw=0.45)
        for j, digit in enumerate(name[1:]):
            on = digit == "1"
            if on:
                ax.add_patch(
                    Rectangle(
                        (edges[j], y - h / 2),
                        edges[j + 1] - edges[j],
                        h,
                        fc=fill,
                        ec="none",
                        zorder=-1,
                    )
                )
            ax.text(
                centers[j + 1],
                y,
                "Updated" if on else "Fixed",
                va="center",
                ha="center",
                fontsize=7.7,
                color="#164F50" if on else "#4F5F69",
            )


def figure_10(d):
    height = 300
    fig = plt.figure(figsize=(W, height / 72))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.067,
        right=0.98,
        bottom=24 / height,
        top=1 - 17 / height,
        height_ratios=[88, 96],
        hspace=75 / 92,
        wspace=0.44,
    )
    a = fig.add_subplot(gs[0, :])
    config = fig.add_subplot(gs[1, 0])
    inventory = fig.add_subplot(gs[1, 1])
    im = field(a, d["K0"], KMAP, LogNorm(0.008, 90))
    panel(a, "a", "Recharge canal, 0–10 m, 5 m$^3$ d$^{-1}$", color="black", size=8)
    a.annotate(
        "Extraction well (DRN), 0–20 m",
        xy=(1, 1),
        xycoords="axes fraction",
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        va="baseline",
        color="black",
        fontsize=8,
    )
    bar(
        fig,
        im,
        [0.255, 1 - 140 / height, 0.535, 5 / height],
        "Initial horizontal hydraulic conductivity (m d$^{-1}$)",
        [0.01, 0.1, 1, 10, 90],
    )

    feedback_table(config)

    names = d["mineral_names"]
    vals = d["bulk_volume_percent"]
    inventory.barh(
        range(len(names)),
        vals,
        height=0.53,
        edgecolor="black",
        linewidth=0.56,
        color=VOLUME_COLORS,
    )
    inventory.set_yticks(range(len(names)), names)
    inventory.invert_yaxis()
    inventory.tick_params(axis="y", pad=3)
    inventory.set_xlim(0, 46)
    inventory.set_xticks([0, 20, 40])
    inventory.set_xlabel("Bulk volume (%)")
    for i, v in enumerate(vals):
        inventory.text(v + 0.9, i, f"{v:g}", va="center", fontsize=7.5)
    panel(inventory, "c", "Initial volume fractions")
    return fig


def field(ax, a, cmap, norm, xlabel=True, ylabel=True):
    """Shared 400 m section and boundary markers for Figures 10–12."""
    im = ax.imshow(
        a,
        origin="upper",
        extent=(0, 400, 100, 0),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
    )
    ax.set(xlim=(0, 400), ylim=(100, 0), xticks=[0, 100, 200, 300, 400], yticks=[0, 50, 100])
    ax.tick_params(labelbottom=xlabel, labelleft=ylabel)
    if xlabel:
        ax.set_xlabel("Distance (m)")
    if ylabel:
        ax.set_ylabel("Depth (m)")
    for x, depth, color in [(0, 10, "#3E79A8"), (400, 20, "#C66A45")]:
        ax.plot(
            [x, x],
            [0, depth],
            color=color,
            lw=2.65,
            solid_capstyle="butt",
            clip_on=False,
            zorder=2.3,
        )
    return im


def bar(fig, im, rect, label, ticks=None):
    cb = colorbar_style(
        fig.colorbar(im, cax=fig.add_axes(rect), orientation="horizontal", ticks=ticks)
    )
    cb.set_label(label, labelpad=2)
    if ticks is not None:
        cb.set_ticklabels([f"{t:g}" for t in ticks])
    return cb


def figure_11(d):
    fig, axes = plt.subplots(4, 2, figsize=(W, 384 / 72))
    fig.subplots_adjust(
        left=0.067, right=0.979, bottom=74 / 384, top=1 - 17 / 384, wspace=0.126, hspace=0.352
    )
    cmin = float(d["solute_K"].min())
    cmax = float(d["solute_K"].max())
    hlevels = [115, 125, 135, 145]
    hstyles = [":", "--", "-.", "-"]
    for row in range(4):
        a, b = axes[row]
        speed = np.hypot(d["qx"][row], d["qz"][row])
        im1 = field(a, speed, QMAP, PowerNorm(gamma=0.5, vmin=0, vmax=1), xlabel=row == 3)
        a.contour(
            d["x"], d["depth"], d["depletion"][row], levels=[0.5], colors="#b8793e", linewidths=0.8
        )
        im2 = field(
            b, d["solute_K"][row], CMAP, Normalize(cmin, cmax), xlabel=row == 3, ylabel=False
        )
        b.contour(
            d["x"],
            d["depth"],
            d["heads"][row],
            levels=hlevels,
            colors="#59676d",
            linewidths=0.6,
            linestyles=hstyles,
            alpha=0.8,
        )
        panel(a, string.ascii_lowercase[2 * row], LABELS[row])
        panel(b, string.ascii_lowercase[2 * row + 1], "Dissolved potassium and hydraulic head")

    def bar_rect(ax):
        p = ax.get_position()
        return [p.x0 + 0.085 * p.width, 40 / 384, 0.83 * p.width, 4.15 / 384]

    bar(
        fig,
        im1,
        bar_rect(axes[-1, 0]),
        "Darcy flux magnitude (m d$^{-1}$)",
        [0, 0.01, 0.05, 0.2, 0.5, 1],
    )
    bar(fig, im2, bar_rect(axes[-1, 1]), "Dissolved potassium (mol L$^{-1}$)")
    handles = [Line2D([], [], color="#b8793e", lw=0.8, label="50% removal")] + [
        Line2D([], [], color="#59676d", ls=ls, lw=0.8, label=f"{h} m head")
        for h, ls in zip(hlevels, hstyles, strict=False)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.523, 0.001),
        borderpad=0,
        borderaxespad=0.2,
        columnspacing=1.2,
        handlelength=1.8,
    )
    return fig


def streams(ax, x, depth, qx, qz):
    ax.streamplot(
        x,
        depth,
        qx,
        -qz,
        color="#4f656a",
        density=(0.6, 0.4),
        linewidth=0.43,
        arrowsize=0.52,
        broken_streamlines=True,
    )


def time_plot(ax, time, values):
    """Plot every time step and place symbols at separate measured times."""
    # Draw dashed lines over their solid counterparts, then place the markers above all lines.
    for i in (0, 2, 1, 3):
        st = scenario_style(i)
        ax.plot(time, values[i], lw=st["lw"], color=st["color"], ls=st["linestyle"], zorder=2)
    for i, days in enumerate(
        ((100, 900, 1700), (300, 1100, 1900), (500, 1300, 2100), (700, 1500, 2300))
    ):
        mark = np.isin(time, days)
        st = scenario_style(i)
        st["linestyle"] = "none"
        ax.plot(time[mark], values[i, mark], zorder=3, **st)
    ax.set_xlim(0, 2400)
    ax.set_xticks([0, 800, 1600, 2400])
    ax.tick_params(axis="y", pad=1.65, labelsize=7.2)
    ax.set_xlabel("Time (d)", labelpad=2)
    line_grid(ax)


def figure_12(d):
    width, height = W * 72, 258
    fig = plt.figure(figsize=(W, height / 72))
    gap = 20
    left, right = 30, width - 10
    curve_w = (right - left - 3 * gap) / 4
    center = (left + right) / (2 * width)

    def axis(x0, top, w, h):
        return fig.add_axes([x0 / width, 1 - (top + h) / height, w / width, h / height])

    for j, day in enumerate(d["evolution_days"]):
        ax = axis(left + 2 * j * (curve_w + gap), 17, 2 * curve_w + gap, 54)
        im = field(
            ax, d["ratio"][j], RMAP, LogNorm(1, max(12.0, float(d["ratio"].max()))), ylabel=j == 0
        )
        streams(ax, d["x"], d["depth"], d["evolution_qx"][j], d["evolution_qz"][j])
        panel(ax, "ab"[j], f"Both feedbacks · {day:,} d")
    bar(
        fig,
        im,
        [center - 0.22, 1 - 100.5 / height, 0.44, 4.5 / height],
        "Hydraulic conductivity ratio $K/K_0$",
        [1, 2, 4, 8, 12],
    )
    titles = [
        "Mineral mobilization",
        "Cumulative extraction",
        "Hydraulic response",
        "Flow at $x$ ≈ 300 m",
    ]
    ylabels = [
        "Carnallite removed (%)",
        "Potassium (Mmol)",
        "Head difference (m)",
        "Top-20% flux share (%)",
    ]
    series = [d["removed"] * 100, d["recovered"] / 1000000.0, d["head_excess"], d["focus"] * 100]
    limits = [(-4, 85), (-0.45, 9.9), (5.1, 42.6), (50, 75)]
    ticksets = [[0, 20, 40, 60, 80], [0, 2, 4, 6, 8], [10, 20, 30, 40], [50, 55, 60, 65, 70, 75]]
    top, curve_h = 146, 69
    for j, values in enumerate(series):
        ax = axis(left + j * (curve_w + gap), top, curve_w, curve_h)
        time_plot(ax, d["time"] if j < 2 else d["time"][1:], values)
        lo, hi = limits[j]
        ax.set_yticks(ticksets[j])
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite output for {titles[j]}")
        if lo <= values.min() <= values.max() <= hi:
            ax.set_ylim(lo, hi)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.autoscale(axis="y")
        panel(ax, "cdef"[j], titles[j], size=8.0, gap=9.4, pad=15)
        # Horizontal y labels above the frames leave more room for each time series.
        ax.annotate(
            ylabels[j],
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, 4.4),
            textcoords="offset points",
            ha="left",
            va="baseline",
            fontsize=7.5,
            color="#324858",
        )
    handles = [
        Line2D([], [], **scenario_style(i), label=f"{name}  {DESCRIPTIONS[i]}")
        for i, name in enumerate(SCENARIOS)
    ]
    fig.legend(
        handles=handles,
        loc="center",
        ncol=4,
        bbox_to_anchor=(center, 1 - (top + curve_h + 33) / height),
        handlelength=2.5,
        columnspacing=1.5,
        handletextpad=0.5,
        borderpad=0.1,
        fontsize=7.65,
    )
    return fig


def main():
    require_output(
        *(OUTPUT_DIR / f"{scenario}_shallow" / "metadata.json" for scenario in SCENARIOS)
    )
    setup_data, section_data, history_data = load_scenarios()
    print("Cumulative potassium extraction at 2400 d (mol)")
    for scenario, values in zip(SCENARIOS, history_data["recovered"], strict=True):
        print(f"{scenario}  {values[-1]:,.0f}")
    save_paper_png(OUTPUT_DIR / "ex020_fig10.png", figure_10, setup_data)
    save_paper_png(OUTPUT_DIR / "ex020_fig11.png", figure_11, section_data)
    save_paper_png(OUTPUT_DIR / "ex020_fig12.png", figure_12, history_data)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
