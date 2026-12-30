"""Reproduce manuscript figure 9 from saved model results."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
from examples.plot_utils import line_grid, panel, require_output, save_paper_png, saved_frame

INPUT_DIR = CASE_DIR / "input_data"
OUTPUT_DIR = CASE_DIR / "output"

WIDTH = 160 / 25.4  # inches
COL = ("#267DB5", "#D17B19", "#863568")
INK = "#192E3D"


def load_run():
    from examples.ex017_Xie2015_B4.run import MINERAL_MOLAR_VOLUMES, PROFILE_YEARS

    manifest = OUTPUT_DIR / "results_manifest.json"
    if manifest.is_file():
        run = json.loads(manifest.read_text(encoding="utf-8-sig"))["run"]
        print("Local coupling method", run["coupling_method"])
        if run["coupling_method"] != "SIA":
            print("Plotting the saved results. The manuscript comparison used SIA.")

    reference_hydro = pd.read_csv(INPUT_DIR / "MIN3P_results.csv")
    reference_minerals = (
        pd.read_csv(INPUT_DIR / "MIN3P_minerals.csv").dropna(how="all").reset_index(drop=True)
    )

    raw = np.load(OUTPUT_DIR / "results.npy")
    headings = (OUTPUT_DIR / "results_headings.txt").read_text(encoding="utf-8-sig").splitlines()
    result_times = np.load(OUTPUT_DIR / "results_times.npy")
    indices = np.array([saved_frame(result_times, year * 365.0) for year in PROFILE_YEARS])

    mineral_order = ["Calcite", "Gypsum", "Ferrihydrite", "Gibbsite", "Siderite", "Jarosite"]
    data = {
        "reference_x_m": np.linspace(0, 2, len(reference_hydro)),
        "reference_mineral_x_m": np.linspace(0.025, 1.975, len(reference_minerals)),
        "reference_phi": np.array(
            [reference_hydro[f"Porosity {t}years"].to_numpy() for t in PROFILE_YEARS]
        ),
        "reference_De_m2_s": np.array(
            [reference_hydro[f"Diffusion coefficient {t}years"].to_numpy() for t in PROFILE_YEARS]
        ),
        "reference_minerals": np.array(
            [
                [reference_minerals[f"{m} {t}years"].to_numpy() for m in mineral_order]
                for t in PROFILE_YEARS
            ]
        ),
    }
    # The two prescribed boundary nodes are at the ends of the 2 m column.
    data["x_m"] = np.linspace(0.0, 2.0, raw.shape[-1])
    data["phi"] = np.load(OUTPUT_DIR / "results_porosity.npy")[indices]

    data["time_yr"] = result_times[indices] / 365.0
    data["mineral_names"] = np.array(mineral_order)
    data["molar_volumes_L_mol"] = np.array(
        [MINERAL_MOLAR_VOLUMES[name] for name in data["mineral_names"]]
    )
    data["minerals"] = np.stack(
        [
            raw[indices, headings.index(n)] * v
            for n, v in zip(data["mineral_names"], data["molar_volumes_L_mol"], strict=True)
        ],
        axis=1,
    )
    data["selected_yr"] = np.asarray(PROFILE_YEARS)
    # Diffusion is stored for completed steps only, without the time-zero frame.
    completed = np.load(OUTPUT_DIR / "results_diffc.npy")
    if len(completed) != len(result_times) - 1 or np.any(indices == 0):
        raise ValueError("Diffusion results must align with results_times[1:]")
    data["Dp_m2_s"] = completed[indices - 1] / 86400.0
    data["De_m2_s"] = data["phi"] * data["Dp_m2_s"]
    return data


def curves(ax, d, key, refkey, component=None, scale=1, refscale=1, interior=False, xmax=2):
    colors = COL if len(d["selected_yr"]) == 3 else [COL[0], COL[-1]]
    for j, (t, c) in enumerate(zip(d["selected_yr"], colors, strict=False)):
        idx = saved_frame(d["time_yr"], t)
        y = d[key][idx] if component is None else d[key][idx, component]
        # Clip the plotted interval before export so off-panel paths do not
        # extend beneath the next panel's text in the vector file.
        cells = d["x_m"] <= xmax + 1e-10
        if interior:
            cells[[0, -1]] = False
        ax.plot(d["x_m"][cells], y[cells] * scale, color=c, lw=1.13)
        rx = d["reference_mineral_x_m"] if refkey == "reference_minerals" else d["reference_x_m"]
        ry = d[refkey][j] if component is None else d[refkey][j, component]
        visible = rx <= xmax + 1e-10
        ax.plot(
            rx[visible],
            ry[visible] * refscale,
            ls="none",
            marker="o",
            ms=1.94,
            mfc="white",
            mec=c,
            mew=0.46,
        )
    ax.set(
        xlim=(0, xmax), xlabel="Distance (m)", xticks=[0, 0.4, 0.8] if xmax == 0.8 else [0, 1, 2]
    )
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_locator(MaxNLocator(4))


def figure_09(d):
    fig, axs = profile_grid(3, 3, last=2, panel_height=66)
    legend(fig, d["selected_yr"])
    for i, name in enumerate(d["mineral_names"]):
        curves(axs[i], d, "minerals", "reference_minerals", component=i, interior=True, xmax=0.8)
        panel(axs[i], chr(97 + i), str(name))
        axs[i].set_ylabel("Volume fraction", labelpad=2)
    curves(axs[6], d, "phi", "reference_phi", interior=True, xmax=0.8)
    panel(axs[6], "g", "Porosity")
    axs[6].set_ylabel("Porosity")
    axs[6].axhline(0.35, color=".65", ls="--", lw=0.7)
    curves(
        axs[7],
        d,
        "De_m2_s",
        "reference_De_m2_s",
        scale=10000000000.0,
        refscale=10000000000.0,
        interior=True,
        xmax=0.8,
    )
    panel(axs[7], "h", "Effective diffusion")
    axs[7].set_ylabel("$D_e$ ($10^{-10}$ m$^2$ s$^{-1}$)")
    for ax in axs:
        vals = np.concatenate(
            [
                line.get_ydata()[(line.get_xdata() >= 0) & (line.get_xdata() <= 0.8)]
                for line in ax.lines
                if len(line.get_xdata()) > 2
            ]
        )
        lo, hi = (float(vals.min()), float(vals.max()))
        margin = (hi - lo) * 0.06
        ax.set_ylim(lo - margin, hi + margin)
        line_grid(ax)
    return fig


def profile_grid(rows, cols, *, last=None, panel_height=None):
    """Evenly spaced profile panels with a centered final row in Figure 9."""
    four = cols == 4
    left, right, top, bottom = (29 if four else 34), 7, 33, 26
    gap, row_gap, panel_h = (37, 40, 59) if four else (40, 40, 76)
    if panel_height is not None:
        panel_h = panel_height
    w = 72 * WIDTH
    h = top + bottom + rows * panel_h + (rows - 1) * row_gap
    panel_w = (w - left - right - (cols - 1) * gap) / cols
    fig = plt.figure(figsize=(WIDTH, h / 72))
    # Half-column spans allow centering 2 panels below 3 without shifting the SVG.
    gs = fig.add_gridspec(
        rows,
        cols * 2,
        left=left / w,
        right=1 - right / w,
        bottom=bottom / h,
        top=1 - top / h,
        wspace=2 * gap / (panel_w - gap),
        hspace=row_gap / panel_h,
    )
    axes = []
    for row in range(rows):
        n = last if row == rows - 1 and last else cols
        for i in range(n):
            col = cols - n + 2 * i
            axes.append(fig.add_subplot(gs[row, col : col + 2]))
    return fig, axes


def legend(fig, times, unit="yr", ref="MIN3P"):
    handles = [
        Line2D([], [], color=c, lw=1.3, label=f"{t:,} {unit}")
        for t, c in zip(times, COL, strict=True)
    ]
    handles += [
        Line2D([], [], color=INK, lw=1.1, label="MF6PQC"),
        Line2D([], [], color=INK, ls="none", marker="o", mfc="white", ms=3, mew=0.7, label=ref),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.998),
        ncol=len(handles),
        columnspacing=1.7,
        handlelength=2.2,
        borderpad=0.1,
        borderaxespad=0.1,
        handletextpad=0.6,
    )


def main():
    require_output(OUTPUT_DIR / "results.npy")
    profiles = load_run()
    save_paper_png(OUTPUT_DIR / "ex017.png", figure_09, profiles)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
