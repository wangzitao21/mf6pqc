"""Plot the saved ex012_PHT3D_12 results and print the numerical checks."""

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
    all_results = np.load(OUTPUT_DIR / "results.npy")
    results = all_results[1:]
    headings = np.atleast_1d(np.loadtxt(OUTPUT_DIR / "results_headings.txt", dtype=str))
    source = np.load(INPUT_DIR / "PHT3D_12_results.npy")
    official = {name: source[name].copy() for name in source.dtype.names}
    row = {name: int(np.where(headings == name)[0][0]) for name in headings}
    for name in ["U_6", "pH", "Tracer"]:
        for i, hour in enumerate(official["actual_hours"]):
            comparison_rows.append(
                {
                    "Variable": name,
                    "Time (h)": hour,
                    "RMSE": np.sqrt(np.mean((results[i, row[name]] - official[name][i]) ** 2)),
                }
            )
    x = official["x"]
    nominal_hours = official["target_hours"]
    colors = ("#00a63c", "#2457d6", "#e33d32")
    model_styles = ("-", "-.", "--")
    reference_styles = ("-", (0, (1, 1)), (0, (5, 3)))
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 7.2), sharex=True)
    for index, (hour, color, model_style, reference_style) in enumerate(
        zip(nominal_hours, colors, model_styles, reference_styles, strict=False)
    ):
        axes[0].plot(
            x,
            results[index, row["U_6"]] * 1000000.0,
            color=color,
            linestyle=model_style,
            linewidth=1.7,
            label=f"MF6PQC {hour:g} h",
        )
        axes[0].plot(
            x,
            official["U_6"][index] * 1000000.0,
            color="black",
            linestyle=reference_style,
            linewidth=1.25,
            label=f"PHT3D {hour:g} h",
        )
        axes[1].plot(
            x, results[index, row["pH"]], color=color, linestyle=model_style, linewidth=1.7
        )
        axes[1].plot(
            x, official["pH"][index], color="black", linestyle=reference_style, linewidth=1.25
        )
    axes[0].set_ylabel("U(VI) ($\\mu$mol/L)")
    axes[1].set_ylabel("pH")
    axes[1].set_xlabel("Distance (m)")
    axes[0].set_ylim(0.0, 50.0)
    axes[1].set_ylim(3.8, 4.6)
    axes[1].set_xlim(0.0, 0.212)
    axes[0].legend(
        ncol=3, fontsize=8, frameon=False, loc="upper right", columnspacing=1.0, handlelength=2.5
    )
    axes[0].text(0.012, 0.9, "a", transform=axes[0].transAxes, weight="bold")
    axes[1].text(0.012, 0.9, "b", transform=axes[1].transAxes, weight="bold")
    for axis in axes:
        axis.grid(alpha=0.18, linewidth=0.6)
        axis.tick_params(direction="in", top=True, right=True)
        for spine in axis.spines.values():
            spine.set_linewidth(1.1)
    fig.suptitle("PHT3D Example 12: PHT3D vs MF6PQC", y=1.01)
    fig.tight_layout()
    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison.pivot(index="Variable", columns="Time (h)", values="RMSE").reindex(
        comparison["Variable"].drop_duplicates()
    )
    print(comparison.to_string(float_format=lambda v: f"{v:.6g}"))
    return fig


def main():
    require_output(OUTPUT_DIR / "results.npy")
    with plt.rc_context():
        save_png(make_figure(), OUTPUT_DIR / "ex012.png")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
