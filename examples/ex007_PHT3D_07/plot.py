"""Plot the saved ex007_PHT3D_07 results and print the numerical checks."""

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
    results = np.load(OUTPUT_DIR / "results.npy")
    expected_headings = ["S_a", "S_b", "S_c", "S_cc", "S_ccc"]
    reference = np.load(INPUT_DIR / "PHT3D_07_results.npy")
    x_m = reference["x_m"]
    official = np.vstack([reference[name] for name in ("s_a", "s_b", "s_c", "s_cc", "s_ccc")])
    mf6pqc = results[-1] * 1000.0
    official = official * 1000.0
    species_titles = ["Species A", "Species B", "Species C$_1$", "Species C$_2$", "Species C$_3$"]
    ylabels = ["A", "B", "C$_1$", "C$_2$", "C$_3$"]
    ylimits = [(0.0, 1.0), (0.0, 0.2), (0.0, 0.06), (0.0, 0.04), (0.0, 0.02)]
    for name, a, b in zip(expected_headings, mf6pqc, official, strict=True):
        comparison_rows.append(
            {"Variable": name, "RMSE": np.sqrt(np.mean((a - b) ** 2)), "Unit": "mmol/L"}
        )
    fig, axes = plt.subplots(5, 1, figsize=(7, 8), sharex=True, constrained_layout=True)
    for index, ax in enumerate(axes):
        ax.plot(x_m, official[index], color="tab:blue", linewidth=2.0, label="PHT3D 2.10")
        ax.plot(x_m, mf6pqc[index], "--", color="tab:orange", linewidth=1.8, label="MF6PQC")
        ax.set_title(species_titles[index], pad=3)
        ax.set_ylabel(f"{ylabels[index]} (mmol/L)")
        ax.set_xlim(0.0, 40.0)
        ax.set_ylim(*ylimits[index])
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Distance (m)")
    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison.set_index("Variable")
    print(comparison.to_string(float_format=lambda v: f"{v:.6g}"))
    return fig


def main():
    require_output(OUTPUT_DIR / "results.npy")
    with plt.rc_context():
        save_png(make_figure(), OUTPUT_DIR / "ex007.png")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
