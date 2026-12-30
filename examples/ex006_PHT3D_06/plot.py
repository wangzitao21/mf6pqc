"""Plot the saved ex006_PHT3D_06 results and print the numerical checks."""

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
    headings = (OUTPUT_DIR / "results_headings.txt").read_text(encoding="utf-8-sig").splitlines()
    times = np.load(OUTPUT_DIR / "results_times.npy")
    reference = np.load(INPUT_DIR / "PHT3D_06_results.npy")
    observations = np.load(INPUT_DIR / "observations.npy")
    save_times = reference["time_days"]
    fig = plt.figure(figsize=(8, 5.5))
    for i, (name, label, color, upper) in enumerate(
        [("Ca", "Ca", "m", 2), ("T", "Tenside", "r", 5), ("Na", "Na", "b", 10)], 1
    ):
        actual = np.interp(save_times, times, results[:, headings.index(name), -1] * 1000)
        expected = reference[name] * 1000
        comparison_rows.append(
            {"Variable": name, "RMSE": np.sqrt(np.mean((actual - expected) ** 2)), "Unit": "mmol/L"}
        )
        ax = fig.add_subplot(3, 1, i)
        ax.plot(save_times * 24 * 60, actual, color, label=label)
        ax.plot(save_times * 24 * 60, expected, color + "--", label="PHT3D")
        ax.plot(
            observations["time_minutes"],
            observations[name],
            color + "o",
            label=f"{name} (observed)",
        )
        ax.grid(True)
        ax.set_xlim([0, 300])
        ax.set_ylim([0, upper])
        ax.tick_params(axis="both", labelsize=12)
        ax.set_ylabel(f"{name} (mmol/L)", fontsize=12)
        ax.legend(fontsize=12)
    ax.set_xlabel("time (min)", fontsize=12)
    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison.set_index("Variable")
    print(comparison.to_string(float_format=lambda v: f"{v:.6g}"))
    return fig


def main():
    require_output(OUTPUT_DIR / "results.npy")
    with plt.rc_context():
        save_png(make_figure(), OUTPUT_DIR / "ex006.png")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
