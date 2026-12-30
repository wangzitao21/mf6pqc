"""Plot the saved ex004_PHT3D_04 results and print the numerical checks."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))

from examples.plot_utils import require_output, save_png

INPUT_DIR = CASE_DIR / "input_data"
OUTPUT_DIR = CASE_DIR / "output"


def make_figure():
    comparison_rows = []
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200})
    SPECIES = ("Ca", "Cl", "Na", "K")
    COLORS = {"Ca": "red", "Cl": "blue", "Na": "magenta", "K": "green"}
    results = np.load(OUTPUT_DIR / "results.npy")
    headings = (OUTPUT_DIR / "results_headings.txt").read_text(encoding="utf-8-sig").splitlines()
    reference = np.load(INPUT_DIR / "PHT3D_04_results.npy")
    pore_volumes = reference["pore_volumes"]
    mf6pqc = {name: results[:, headings.index(name), -1] * 1000 for name in SPECIES}
    pht3d = {name: reference[name] * 1000 for name in SPECIES}
    for name in SPECIES:
        comparison_rows.append(
            {
                "Variable": name,
                "RMSE": np.sqrt(np.mean((mf6pqc[name] - pht3d[name]) ** 2)),
                "Unit": "mmol/L",
            }
        )
    fig, ax = plt.subplots(figsize=(6, 4))
    for species in SPECIES:
        ax.plot(
            pore_volumes,
            mf6pqc[species],
            color=COLORS[species],
            linewidth=1.5,
            label=f"{species} (MF6PQC)",
        )
    for species in SPECIES:
        ax.plot(
            pore_volumes,
            pht3d[species],
            linestyle="none",
            marker="o",
            markersize=4.2,
            markerfacecolor=COLORS[species],
            markeredgecolor="black",
            markeredgewidth=0.35,
            label=f"{species} (PHT3D)",
        )
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(0.0, 1.2)
    ax.set_xlabel("PV", fontsize=14)
    ax.set_ylabel("(mmol L$^{-1}$)", fontsize=14)
    ax.tick_params(labelsize=12, direction="in", top=True, right=True)
    ax.legend(
        loc="upper right",
        ncol=1,
        fontsize=10.5,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        framealpha=1.0,
    )
    ax.grid(visible=True, which="major", axis="both", alpha=0.5, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison.set_index("Variable")
    print(comparison.to_string(float_format=lambda v: f"{v:.6g}"))
    return fig


def main():
    require_output(OUTPUT_DIR / "results.npy")
    with plt.rc_context():
        save_png(make_figure(), OUTPUT_DIR / "ex004.png")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
