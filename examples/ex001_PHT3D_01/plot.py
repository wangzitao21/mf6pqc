"""Plot the saved ex001_PHT3D_01 results and print the numerical checks."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))

from examples.plot_utils import require_output, save_png

OUTPUT_DIR = CASE_DIR / "output"


def make_figure():
    comparison_rows = []
    results = np.load(OUTPUT_DIR / "results.npy")
    headings = (OUTPUT_DIR / "results_headings.txt").read_text(encoding="utf-8-sig").splitlines()
    mf6pqc = results[-1, headings.index("Spe")]
    pht3d = np.load(CASE_DIR / "input_data/PHT3D_01_results.npy")["Spe"]
    comparison_rows.append({"Variable": "Spe", "RMSE": np.sqrt(np.mean((mf6pqc - pht3d) ** 2))})
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(np.arange(pht3d.size), pht3d, label="PHT3D", linewidth=2)
    ax.plot(np.arange(mf6pqc.size), mf6pqc, "--", label="MF6PQC", linewidth=2)
    ax.set(xlabel="Distance (m)", ylabel="$C/C_0$", xlim=(0, 150), ylim=(0, 1.02))
    ax.legend()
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
        save_png(make_figure(), OUTPUT_DIR / "ex001.png")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
