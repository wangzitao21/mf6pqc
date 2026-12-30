"""Reproduce manuscript figure 8 from saved model results."""

import json
import sys
from pathlib import Path

import flopy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
from examples.plot_utils import line_grid, panel, require_output, save_paper_png, saved_frame

INPUT_DIR = CASE_DIR / "input_data"
OUTPUT_DIR = CASE_DIR / "output"
SIMULATION_DIR = CASE_DIR / "simulation"

WIDTH = 160 / 25.4  # inches
COL = ("#267DB5", "#D17B19", "#863568")
INK = "#192E3D"
X_MAX = 1.0  # m, limit for the paper panels only


def load_run():
    from examples.ex016_Xie2015_B3.run import MINERAL_MOLAR_VOLUMES, PROFILE_YEARS

    manifest = OUTPUT_DIR / "results_manifest.json"
    if manifest.is_file():
        run = json.loads(manifest.read_text(encoding="utf-8-sig"))["run"]
        print("Local coupling method", run["coupling_method"])
        if run["coupling_method"] != "SIA":
            print("Plotting the saved results. The manuscript comparison used SIA.")

    reference_hydro = pd.read_csv(INPUT_DIR / "MIN3P_hydro.csv")
    reference_minerals = pd.read_csv(INPUT_DIR / "MIN3P_minerals.csv")

    raw = np.load(OUTPUT_DIR / "results.npy")
    headings = (OUTPUT_DIR / "results_headings.txt").read_text(encoding="utf-8-sig").splitlines()
    result_times = np.load(OUTPUT_DIR / "results_times.npy")
    indices = np.array([saved_frame(result_times, year * 365.0) for year in PROFILE_YEARS])

    mineral_order = ["Calcite", "Gypsum", "Ferrihydrite", "Gibbsite", "Siderite", "Jarosite"]
    data = {
        "reference_x_m": np.linspace(0, 2, len(reference_hydro)),
        "reference_mineral_x_m": np.linspace(0, 2, len(reference_minerals)),
        "reference_minerals": np.array(
            [
                [reference_minerals[f"{m} {t}years"].to_numpy() for m in mineral_order]
                for t in PROFILE_YEARS
            ]
        ),
    }
    for key, column in [
        ("reference_phi", "Porosity"),
        ("reference_K_m_s", "Hydraulic conductivity"),
        ("reference_head_m", "Hydraulic head"),
    ]:
        data[key] = np.array(
            [reference_hydro[f"{column} {t}years"].to_numpy() for t in PROFILE_YEARS]
        )
    model = flopy.mf6.MFSimulation.load(sim_ws=str(SIMULATION_DIR), verbosity_level=0)
    dx = model.get_model("gwf_model").dis.delr.array.ravel()
    data["x_m"] = np.cumsum(dx) - dx / 2
    data["phi"] = np.load(OUTPUT_DIR / "results_porosity.npy")[indices]
    data["K_m_d"] = np.load(OUTPUT_DIR / "results_K.npy")[indices]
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
    with flopy.utils.HeadFile(SIMULATION_DIR / "gwf_model.hds", precision="double") as hf:
        available = np.asarray(hf.get_times())
        data["head_m"] = np.stack(
            [
                hf.get_data(totim=float(available[saved_frame(available, year * 365)])).ravel()
                for year in data["time_yr"]
            ]
        )
    return data


def profile(ax, x, y, **style):
    """Keep the full vertical scale, but emit only the part through the 1 m node."""
    ax.update_datalim(np.column_stack((x, y)))
    visible = x <= X_MAX + 1e-10
    ax.plot(x[visible], y[visible], **style)


def curves(ax, d, key, refkey, component=None, scale=1, refscale=1, interior=False):
    colors = COL if len(d["selected_yr"]) == 3 else [COL[0], COL[-1]]
    for j, (t, c) in enumerate(zip(d["selected_yr"], colors, strict=False)):
        idx = saved_frame(d["time_yr"], t)
        y = d[key][idx] if component is None else d[key][idx, component]
        cells = slice(1, -1) if interior else slice(None)
        profile(ax, d["x_m"][cells], y[cells] * scale, color=c, lw=1.13)
        rx = d["reference_mineral_x_m"] if refkey == "reference_minerals" else d["reference_x_m"]
        ry = d[refkey][j] if component is None else d[refkey][j, component]
        profile(ax, rx, ry * refscale, ls="none", marker="o", ms=1.94, mfc="white", mec=c, mew=0.46)
    ax.set(xlim=(0, X_MAX), xlabel="Distance (m)", xticks=np.linspace(0, X_MAX, 5))
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_locator(MaxNLocator(4))


def figure_08(d):
    if np.any(d["K_m_d"] <= 0) or np.any(d["reference_K_m_s"] <= 0):
        raise ValueError("Hydraulic conductivity must be positive on the logarithmic axis")
    fig, axs = profile_grid(3, 3, panel_height=66)
    legend(fig, d["selected_yr"])
    for i, name in enumerate(d["mineral_names"]):
        curves(axs[i], d, "minerals", "reference_minerals", component=i)
        panel(axs[i], chr(97 + i), str(name))
        axs[i].set_ylabel("Volume fraction", labelpad=2)
    curves(axs[6], d, "phi", "reference_phi")
    panel(axs[6], "g", "Porosity")
    axs[6].set_ylabel("Porosity")
    axs[6].axhline(0.35, color=".65", ls="--", lw=0.7)
    curves(axs[7], d, "K_m_d", "reference_K_m_s", scale=1 / 86400)
    panel(axs[7], "h", "Hydraulic conductivity")
    axs[7].set_ylabel("$K$ (m s$^{-1}$)")
    axs[7].set_yscale("log")
    axs[7].yaxis.set_major_locator(FixedLocator([1e-10, 1e-8, 1e-6, 1e-4]))
    curves(axs[8], d, "head_m", "reference_head_m", scale=1000, refscale=1000)
    panel(axs[8], "i", "Hydraulic head")
    axs[8].set_ylabel("Head (mm)")
    for ax in axs:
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
    save_paper_png(OUTPUT_DIR / "ex016.png", figure_08, profiles)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
