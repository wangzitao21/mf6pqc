"""Plot the saved ex015_Xie2015_B2 results and print the numerical checks."""

import sys
from pathlib import Path

import flopy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
from examples.ex015_Xie2015_B2.run import MINERAL_MOLAR_VOLUMES
from examples.plot_utils import require_output, save_png

INPUT_DIR = CASE_DIR / "input_data"
OUTPUT_DIR = CASE_DIR / "output"
SIMULATION_DIR = CASE_DIR / "simulation"


def make_figure():
    comparison_rows = []
    plt.rcParams.update(
        {"font.family": "Arial", "font.size": 10, "xtick.direction": "in", "ytick.direction": "in"}
    )
    PROFILE_YEARS = (10, 100, 1000)
    LENGTH = 2.0
    SECONDS_PER_DAY = 86400.0
    results = np.load(OUTPUT_DIR / "results.npy")
    headings = (OUTPUT_DIR / "results_headings.txt").read_text(encoding="utf-8-sig").splitlines()
    result_times = np.load(OUTPUT_DIR / "results_times.npy")
    porosity = np.load(OUTPUT_DIR / "results_porosity.npy", mmap_mode="r")
    permeability = np.load(OUTPUT_DIR / "results_K.npy", mmap_mode="r")
    reference = pd.read_csv(INPUT_DIR / "MIN3P_results.csv")
    sim = flopy.mf6.MFSimulation.load(
        sim_ws=str(SIMULATION_DIR), sim_name="model", verbosity_level=0
    )
    gwf = sim.get_model("gwf_model")
    delr = gwf.dis.delr.array.ravel()
    x_mf6 = np.cumsum(delr) - 0.5 * delr
    x_min3p = np.linspace(0.0, LENGTH, len(reference))
    years = result_times / 365.0
    with flopy.utils.HeadFile(str(SIMULATION_DIR / "gwf_model.hds")) as head_file:
        head_times = np.asarray(head_file.get_times()) / 365.0
        head_kstpkper = head_file.get_kstpkper()

        def nearest_index(values, target):
            return int(np.abs(np.asarray(values) - target).argmin())

        def saved_index(year):
            index = nearest_index(years, year)
            return index

        def mineral_profile(year, mineral):
            return (
                results[saved_index(year), headings.index(mineral), :]
                * MINERAL_MOLAR_VOLUMES[mineral]
            )

        head_profiles = {
            year: head_file.get_data(kstpkper=head_kstpkper[nearest_index(head_times, year)])[0, 0]
            for year in PROFILE_YEARS
        }
        right_ghb = gwf.get_package("ghb_right")
        right_bhead = float(right_ghb.stress_period_data.get_data(key=0)["bhead"][0])
        right_distance = 0.5 * delr[-1]
        saved_right_head = np.array(
            [
                head_file.get_data(kstpkper=head_kstpkper[nearest_index(head_times, year)])[
                    0, 0, -1
                ]
                for year in years
            ]
        )
    saved_flux = permeability[:, -1] * (saved_right_head - right_bhead) / right_distance
    saved_flux[0] = permeability[0, -1] * 0.007 / LENGTH
    styles = {10: "-", 100: "--", 1000: ":"}
    fig, axes = plt.subplots(3, 2, figsize=(9.2, 10.8), constrained_layout=True)

    def min3p_grid_values(mf6_profile):
        return np.interp(x_min3p, x_mf6, np.asarray(mf6_profile))

    def plot_profiles(
        ax,
        reference_key,
        mf6_values,
        ylabel,
        ylim=None,
        log=False,
        label="",
        profile_years=PROFILE_YEARS,
        record_errors=True,
    ):
        for year in profile_years:
            style = styles[year]
            if record_errors:
                error = (
                    min3p_grid_values(mf6_values(year)) - reference[f"{reference_key} {year}years"]
                )
                comparison_rows.append(
                    {
                        "Variable": reference_key,
                        "Time (yr)": year,
                        "RMSE": np.sqrt(np.mean(error**2)),
                        "Max abs": np.max(np.abs(error)),
                    }
                )
            ax.plot(
                x_min3p,
                reference[f"{reference_key} {year}years"],
                color="tab:green",
                ls=style,
                lw=1.7,
            )
            ax.plot(
                x_min3p,
                min3p_grid_values(mf6_values(year)),
                color="tab:red",
                ls=style,
                lw=1.1,
                marker="o",
                ms=2.2,
                markevery=4,
                zorder=3,
            )
        ax.set(xlim=(0, LENGTH), xlabel="Distance [m]", ylabel=ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if log:
            ax.set_yscale("log")

    plot_profiles(
        axes[0, 0],
        "Porosity",
        lambda year: porosity[saved_index(year)],
        "Porosity [-]",
        (0.001, 1.0),
        log=True,
    )
    plot_profiles(
        axes[0, 1],
        "Hydraulic head",
        lambda year: head_profiles[year],
        "Hydraulic head [m]",
        (0.0, 0.008),
    )
    plot_profiles(
        axes[1, 0],
        "Gypsum",
        lambda year: mineral_profile(year, "Gypsum"),
        "Volume fraction of gypsum [m$^3$ m$^{-3}$]",
        (0.0, 0.7),
    )
    plot_profiles(
        axes[1, 1],
        "Hydraulic conductivity",
        lambda year: permeability[saved_index(year)] / SECONDS_PER_DAY,
        "Hydraulic conductivity [m s$^{-1}$]",
        (1e-12, 0.01),
        log=True,
    )
    plot_profiles(
        axes[2, 0],
        "Calcite",
        lambda year: mineral_profile(year, "Calcite"),
        "Volume fraction of calcite [m$^3$ m$^{-3}$]",
        (0.0, 0.7),
    )
    plot_flux = np.maximum(saved_flux, 1e-12)
    axes[2, 1].plot(years, plot_flux, color="tab:red", lw=1.5, marker="o", ms=2.4, markevery=10)
    for year, style in styles.items():
        axes[2, 1].axvline(year, color="0.55", ls=style, lw=0.9)
    axes[2, 1].set(
        xlim=(0, float(years[-1])),
        ylim=(1e-08, 0.1),
        xlabel="Time [years]",
        ylabel="Flux of outflow [m$^3$ d$^{-1}$]",
    )
    axes[2, 1].set_yscale("log")
    for ax, label in zip(axes.flat, ("(a)", "(b)", "(c)", "(d)", "(e)", "(f)"), strict=False):
        ax.text(0.04, 0.95, label, transform=ax.transAxes, va="top", fontsize=14, fontweight="bold")
        ax.tick_params(top=True, right=True)
        ax.xaxis.label.set_fontweight("bold")
        ax.yaxis.label.set_fontweight("bold")
    legend_handles = [
        item
        for year, style in styles.items()
        for item in (
            Line2D([], [], color="tab:green", ls=style, lw=1.7, label=f"MIN3P {year} years"),
            Line2D(
                [],
                [],
                color="tab:red",
                ls=style,
                marker="o",
                lw=1.1,
                ms=3,
                label=f"MF6PQC {year} years",
            ),
        )
    ]
    axes[0, 1].legend(handles=legend_handles, frameon=False, fontsize=8, loc="upper right")
    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison.pivot(
        index="Variable", columns="Time (yr)", values=["RMSE", "Max abs"]
    ).reindex(comparison["Variable"].drop_duplicates())
    print(comparison.to_string(float_format=lambda v: f"{v:.6g}"))
    return fig


def main():
    require_output(OUTPUT_DIR / "results.npy")
    with plt.rc_context():
        save_png(make_figure(), OUTPUT_DIR / "ex015.png")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
