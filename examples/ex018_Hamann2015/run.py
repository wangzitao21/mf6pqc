"""Run ex018 with zero-solute evaporation in a new pair of run directories.

Use run_auxmixed("auxmixed_repeat") for an independent repeat, or
run_auxmixed("auxmixed_check1000", check=True) for the tighter first-period test.
Use run_auxmixed("auxmixed_sia50", method="SIA", steps=50) to test BUY coupling.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
import numpy as np

from examples.ex018_Hamann2015.modflow_model import Grid, TimeConfig, build_model
from examples.example_utils import modflow_paths
from mf6pqc import (
    MF6PQC,
    BackendPaths,
    CellFields,
    ChemistryOptions,
    CouplingHooks,
    FeedbackOptions,
    OutputOptions,
    ProcessBackendFactory,
    SIAOptions,
    SimulationConfig,
)
from mf6pqc.utils import require_integer

INPUT_DIR = CASE_DIR / "input_data"
MODFLOW_LIBRARY, MODFLOW_EXECUTABLE = modflow_paths()

DAYS_PER_YEAR = 365.25
POROSITY = 0.25
HYDRAULIC_CONDUCTIVITY = 1e-05 * 86400.0
RECHARGE_RATE = 80.0 / 1000.0 / DAYS_PER_YEAR
ALH = 2.0
ATH1 = 1.0
DIFFC = 1e-09 * 86400.0
REFERENCE_DENSITY = 1000.0
SPLIT_X = 50.0


def build_reference_grid() -> Grid:
    recharge_delr = np.ones(50, dtype=float)
    playa_raw = np.geomspace(1.0, 0.1, 128)
    playa_delr = playa_raw * (50.0 / playa_raw.sum())
    delr = np.r_[recharge_delr, playa_delr]
    surface_layer = 0.062
    deeper_layers = np.full(10, (10.0 - surface_layer) / 10.0)
    delv = np.r_[surface_layer, deeper_layers]
    grid = Grid(delr=delr, delv=delv, top=10.0)
    if not np.isclose(grid.delr.sum(), 100.0):
        raise AssertionError("Grid length must be 100 m")
    if not np.isclose(grid.delv.sum(), 10.0):
        raise AssertionError("Grid depth must be 10 m")
    if grid.delr.max() > 1.0 + 1e-12 or grid.delv.max() > 1.0 + 1e-12:
        raise AssertionError("Reference grid must satisfy the <=1 m paper criterion")
    return grid


def build_time_config(*, first_period_only: bool = False, steps: int | None = None) -> TimeConfig:
    perioddata = ((1000.0 * DAYS_PER_YEAR, 10000, 1.0), (5000.0 * DAYS_PER_YEAR, 50000, 1.0))
    snapshots = (1.0, 20.0, 40.0, 70.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0)
    if first_period_only:
        perioddata = perioddata[:1]
        snapshots = tuple(y for y in snapshots if y <= 1000.0)
    if steps is not None:
        # Shorten the run without changing dt or crossing a period boundary.
        remaining = require_integer("steps", steps)
        periods = []
        for length, count, ratio in perioddata:
            used = min(remaining, count)
            periods.append((length * used / count, used, ratio))
            remaining -= used
            if not remaining:
                break
        if remaining:
            raise ValueError("steps exceeds the selected ex018 simulation duration")
        perioddata = tuple(periods)
        end = sum(length for length, _, _ in perioddata) / DAYS_PER_YEAR
        snapshots = (*(year for year in snapshots if year < end), end)
    global_steps: list[int] = []
    by_period: dict[int, list[int]] = {}
    for year in snapshots:
        found = False
        period_start_year = 0.0
        cumulative_steps = 0
        for kper, (perlen_days, nstp, _) in enumerate(perioddata):
            period_years = perlen_days / DAYS_PER_YEAR
            if period_start_year < year <= period_start_year + period_years + 1e-12:
                dt_years = period_years / nstp
                local_step = int(round((year - period_start_year) / dt_years))
                if not np.isclose(period_start_year + local_step * dt_years, year):
                    raise ValueError(f"Snapshot year {year} is not on a time-step boundary")
                global_steps.append(cumulative_steps + local_step)
                by_period.setdefault(kper, []).append(local_step)
                found = True
                break
            period_start_year += period_years
            cumulative_steps += nstp
        if not found:
            raise ValueError(f"Snapshot year {year} exceeds the simulation duration")
    return TimeConfig(
        perioddata=perioddata,
        snapshot_years=snapshots,
        snapshot_steps_global=tuple(global_steps),
        snapshot_steps_by_period=by_period,
    )


def evaporation_rates_mm_per_year(grid: Grid, split_x: float = SPLIT_X) -> np.ndarray:
    x = grid.x_centres
    mask = x >= split_x
    rates = 92.0 - 24.0 * ((x[mask] - split_x) / (100.0 - split_x))
    weighted_mean = np.average(rates, weights=grid.delr[mask])
    if not np.isclose(weighted_mean, 80.0, atol=1e-12):
        raise AssertionError(f"Evaporation water balance failed: mean={weighted_mean}")
    return rates


def run_auxmixed(
    label: str,
    *,
    check: bool = False,
    method: str = "SNIA",
    steps: int | None = None,
    density_depth: int = 6,
) -> None:
    """Run the original SNIA or native SIA with a common 36.525-day step.

    In SIA, depth zero retains source Aitken and half-relaxed density.
    Positive depths use joint Anderson mixing with unit relaxation.
    """
    method = method.upper()
    if method not in ("SNIA", "SIA"):
        raise ValueError("ex018 supports SNIA or SIA")
    sia = method == "SIA"
    if not label.startswith("auxmixed") or Path(label).name != label:
        raise ValueError("Use a single directory name starting with auxmixed")
    output_dir = CASE_DIR / "output" / label
    workspace = CASE_DIR / "simulation" / label
    grid = build_reference_grid()
    evaporation_rates = evaporation_rates_mm_per_year(grid, split_x=SPLIT_X)
    time_config = build_time_config(first_period_only=check, steps=steps)
    options = SIAOptions()
    if sia:
        options.kinetics = "phreeqc"
        options.native_density_depth = require_integer("density_depth", density_depth, minimum=0)
        if options.native_density_depth:
            options.source_relaxation = options.density_relaxation = 1.0
    # The original compensated run lives in the parent directories.
    if workspace.exists() or output_dir.exists():
        raise FileExistsError(f"Run {label!r} exists. Use run_auxmixed with a new label.")
    output_dir.mkdir(parents=True)
    workspace.mkdir(parents=True)
    equilibrium_phases = np.full(grid.nxyz, 2, dtype=np.int32)
    equilibrium_phases[: grid.ncol] = 1
    simulation_config = SimulationConfig(
        case_name="ex018",
        nxyz=grid.nxyz,
        nthreads=1,
        backend_factory=ProcessBackendFactory(
            processes=min(7 if check else 24, os.cpu_count() or 1)
        ),
        paths=BackendPaths(
            database=INPUT_DIR / "database.dat",
            chemistry_input=INPUT_DIR / "input.pqi",
            modflow_library=MODFLOW_LIBRARY,
            workspace=workspace,
            output_directory=output_dir,
        ),
        fields=CellFields(porosity=POROSITY, density_kg_per_litre=0.99987),
        chemistry=ChemistryOptions(transport_water_component=True),
        sia=options,
        feedback=FeedbackOptions(
            update_density=True,
            use_phreeqc_calculated_density=True,
        ),
        output=OutputOptions(
            save_steps=list(time_config.snapshot_steps_global), progress_interval=100
        ),
        fail_on_modflow_nonconvergence=True,
    )
    with MF6PQC.from_config(simulation_config) as simulator:
        initial_concentrations = simulator.setup(
            ic_map={"solution": 0, "equilibrium_phases": equilibrium_phases}
        )
        species = simulator.get_components()
        if "H2O" not in species or simulator.has_water_only_sinks:
            raise ValueError("AUXMIXED requires explicit H2O and no SRC compensation.")
        recharge_concentrations = simulator.get_initial_concentrations(0)
        build_model(
            mf6_executable=MODFLOW_EXECUTABLE,
            workspace=workspace,
            sia=sia,
            transport_tolerance=1e-10 if check else 1e-6,
            species=species,
            initial_concentrations=initial_concentrations,
            recharge_concentrations=recharge_concentrations,
            grid=grid,
            time_config=time_config,
            porosity=POROSITY,
            hydraulic_conductivity=HYDRAULIC_CONDUCTIVITY,
            recharge_rate=RECHARGE_RATE,
            alh=ALH,
            ath1=ATH1,
            diffc=DIFFC,
            days_per_year=DAYS_PER_YEAR,
            evaporation_rates=evaporation_rates,
            reference_density=REFERENCE_DENSITY,
            split_x=SPLIT_X,
        )
        # Check raw GWT concentrations, including signed Charge. For SIA
        # only the accepted trial contributes to the physical water balance.
        cells = slice(int(np.count_nonzero(grid.x_centres < SPLIT_X)), grid.ncol)
        minimum = np.full(len(species), np.inf)
        saved = frozenset(time_config.snapshot_steps_global)
        aqueous = [np.array(initial_concentrations).reshape(len(species), -1).copy()]

        def check_transport(sim, state, dt):
            field = state.transported.reshape(len(species), grid.nxyz)
            np.minimum(minimum, field[:, cells].min(axis=1), out=minimum)

        def save_frame(sim, state):
            if sia:
                check_transport(sim, state, state.current_dt)
            if state.logical_step not in saved:
                return
            aqueous.append(state.reacted.reshape(len(species), -1).copy())
            tmp = output_dir / "snapshot.npz"
            diagnostics = {}
            if sia:
                diagnostics = dict(
                    sia_iterations=sim.sia_iterations,
                    flow_solves=[d["density_iterations"] for d in sim.sia_diagnostics],
                    density_residual=[d["density_residual"] for d in sim.sia_diagnostics],
                    native_density_depth=options.native_density_depth,
                )
            np.savez(
                tmp,
                results=np.asarray(sim.results),
                headings=sim.headings,
                years=np.asarray(sim.result_times) / DAYS_PER_YEAR,
                delr=grid.delr,
                delv=grid.delv,
                components=species,
                aqueous=aqueous,
                min_transport_evaporation=minimum,
                steps=state.logical_step,
                evaporation_mm_yr=evaporation_rates,
                **diagnostics,
            )
            tmp.replace(output_dir / "results.npz")

        simulator.run(
            method=method,
            hooks=CouplingHooks(on_transport=None if sia else check_transport, on_step=save_frame),
        )
        np.testing.assert_allclose(
            simulator.result_times / DAYS_PER_YEAR, [0.0, *time_config.snapshot_years]
        )
    print(f"ex018 done. Results in {output_dir}")


def main() -> None:
    run_auxmixed("auxmixed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
