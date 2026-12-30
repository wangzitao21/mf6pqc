"""Reproduce manuscript figure 4 from saved model results."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
    raw = np.load(OUTPUT_DIR / "results.npy", allow_pickle=False)
    headings = (OUTPUT_DIR / "results_headings.txt").read_text(encoding="utf-8-sig").splitlines()
    times = np.load(OUTPUT_DIR / "results_times.npy")
    reference_keys = {
        "pH": "ph",
        "pe": "pe",
        "Calcite": "calcite",
        "Ca": "ca",
        "C(4)": "c4",
        "Siderite": "siderite",
        "Fe(2)": "fe2",
        "Fe(3)": "fe3",
        "Gibbsite": "gibbsite",
        "Al": "al",
        "S(6)": "s6",
        "Gypsum": "gypsum",
    }
    ref = np.load(INPUT_DIR / "PHT3D_03_results.npy", allow_pickle=False)
    data = {"x_m": ref["x_m"], "time_d": ref["time_days"]}
    idx = [saved_frame(times, t) for t in data["time_d"]]
    for name, key in reference_keys.items():
        scale = (
            1
            if name in ["pH", "pe"]
            else 1000 / 0.35
            if name in ["Calcite", "Siderite", "Gibbsite", "Gypsum"]
            else 1000
        )
        data[name + "_MF6PQC"] = raw[idx, headings.index(name)] * scale
        data[name + "_reference"] = ref[key] * scale
    return data


def figure_04(d):
    x = d["x_m"]
    names = [
        "Ca",
        "Fe(2)",
        "Fe(3)",
        "Al",
        "S(6)",
        "C(4)",
        "pH",
        "pe",
        "Calcite",
        "Siderite",
        "Gibbsite",
        "Gypsum",
    ]
    display = {"Fe(2)": "Fe(II)", "Fe(3)": "Fe(III)", "S(6)": "S(VI)", "C(4)": "C(IV)"}
    # Keep the three groups in their original rows. The first column carries
    # the common unit for each group. pH and pe retain their own axis labels.
    width = WIDTH * 72
    left, right, gap = 26, 7, 22
    panel_width = (width - left - right - 3 * gap) / 4
    top, bottom, panel_height, row_gap = 33, 26, 59, 40
    height = top + bottom + 3 * panel_height + 2 * row_gap
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, height / 72))
    fig.subplots_adjust(
        left=left / width,
        right=1 - right / width,
        top=1 - top / height,
        bottom=bottom / height,
        wspace=gap / panel_width,
        hspace=row_gap / panel_height,
    )
    legend(fig, d["time_d"].astype(int), "d", "PHT3D")
    for i, (ax, name) in enumerate(zip(axes.flat, names, strict=True)):
        for j, c in enumerate(COL):
            ax.plot(x, d[name + "_MF6PQC"][j], color=c, lw=1.13)
            ax.plot(
                x,
                d[name + "_reference"][j],
                ls="none",
                marker="o",
                ms=1.68,
                mfc="white",
                mec=c,
                mew=0.45,
            )
        ax.set(xlim=(0, 0.4), xticks=[0, 0.2, 0.4], xlabel="Distance (m)")
        ax.xaxis.set_major_formatter("{x:g}")
        ax.tick_params(axis="y", pad=1.7)
        if i % 4 == 0:
            unit = "mmol L$^{-1}$ pore water" if i == 8 else "mmol kg$^{-1}$ water"
            ax.set_ylabel(unit, labelpad=1.5, fontsize=7.7)
        elif name in ("pH", "pe"):
            ax.set_ylabel(name, labelpad=1.2, fontsize=7.7)
        panel(ax, chr(97 + i), display.get(name, name), pad=8.5)
        if name == "Fe(2)":
            if any(np.any(line.get_ydata() <= 0) for line in ax.lines):
                raise ValueError("Fe(II) profiles must be positive")
            ax.set_yscale("log")
            ax.set_ylim(0.01, 100)
            ax.set_yticks([0.01, 1, 100])
        elif name == "Fe(3)":
            ax.set_yticks([0, 0.01, 0.02])
            ax.yaxis.set_major_formatter("{x:g}")
        else:
            ax.yaxis.set_major_locator(MaxNLocator(4))
        line_grid(ax)
    return fig


def legend(fig, times, unit="yr", ref="MIN3P"):
    from matplotlib.lines import Line2D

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
    save_paper_png(OUTPUT_DIR / "ex003.png", figure_04, profiles)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
