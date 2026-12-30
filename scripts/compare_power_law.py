"""Compare ex020 hydraulic conductivity relations in S01 and S11.

With no arguments, reproduce the original KC and PL3 comparison. Use
--law added for PL2, PL4.5 and TW15, or --law all for all five relations.
Write the comparison CSV under the case output directory or use --output.
The reference tables in input_data and the four scenario runs are preserved.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import flopy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.ex020_Brine_Feedback2D import run as case
from mf6pqc import BackendPaths, CouplingHooks
from mf6pqc.permeability import BasePermeabilityUpdater, KozenyCarmanUpdater, PowerLawUpdater

POWER_EXPONENTS = {"PL2": 2.0, "PL3": 3.0, "PL4.5": 4.5}
ADDED = ("PL2", "PL4.5", "TW15")
LAWS = ("KC", *POWER_EXPONENTS, "TW15")
EPSILON = 15.0


class TsypkinWoodsUpdater(BasePermeabilityUpdater):
    """Hommel et al. (2018), Eq. (36), applied as a relative K change.

    Originally for salt precipitation in fractures. Epsilon = 15 is a
    sensitivity choice within 10–30, not a calibration for the leaching case.
    """

    def update(self, K_old, porosity_old, porosity_new, **kwargs):
        if np.any(porosity_old <= 0) or np.any(porosity_new <= 0):
            raise ValueError("The exponential relation requires positive porosities")
        factor = np.expm1(EPSILON * porosity_new) / np.expm1(EPSILON * porosity_old)
        return K_old * factor


def make_updater(law):
    if law == "KC":
        return KozenyCarmanUpdater()
    if law == "TW15":
        return TsypkinWoodsUpdater()
    return PowerLawUpdater(n=POWER_EXPONENTS[law])


def comparison_paths(tmp: Path, label: str) -> BackendPaths:
    """Stage inputs in the temporary run directory without changing case defaults."""
    inputs = tmp / "input_data"
    inputs.mkdir()
    for name in ("database.dat", "input.pqi"):
        shutil.copyfile(case.INPUT_DIR / name, inputs / name)
    return BackendPaths(
        database=inputs / "database.dat",
        chemistry_input=inputs / "input.pqi",
        modflow_library=case.MODFLOW_LIBRARY,
        workspace=tmp / "flow" / label,
        output_directory=tmp / "chem" / label,
    )


def simulate(scenario, law, workers, tmp):
    cfg, chem = case.DEFAULT_CONFIG, case.CHEMISTRY
    k0 = cfg.k_field()
    updater = make_updater(law)
    saves = frozenset(cfg.save_steps)
    screen = cfg.outlet_layers * cfg.nx + cfg.nx - 1
    ix = int(np.argmin(abs(cfg.x - 300)))
    n_top = int(np.ceil(0.2 * cfg.nz))
    rows = []
    start = perf_counter()
    print(f"Starting {law} {scenario} in {tmp}", flush=True)

    label = f"{law}_{scenario}"
    with case.create_simulator(
        nxyz=cfg.nxyz,
        nthreads=workers,
        scenario=scenario,
        label=label,
        chemistry=chem,
        save_steps=cfg.save_steps,
        k33_ratio=cfg.kv_ratio,
        permeability_updater=updater,
        paths=comparison_paths(tmp, label),
    ) as sim:
        initial = sim.setup({"solution": 0, "equilibrium_phases": 1})
        inflow = sim.get_initial_concentrations(1)
        j = sim.components.index("Charge")
        initial.reshape(sim.ncomps, cfg.nxyz)[j] = 0.0
        inflow[j] = 0.0
        case.build_model(
            mf6_executable=case.MODFLOW_EXECUTABLE,
            workspace=sim.workspace,
            species=sim.components,
            initial_concentrations=initial,
            inflow_concentrations=inflow,
            config=cfg,
            porosity=chem.porosity,
            hydraulic_conductivity=k0,
            reference_density=float(sim.phreeqc_rm.GetDensityCalculated()[0]) * 1000,
            update_density=scenario == "S11",
        )
        work = Path(sim.workspace)
        elems = [sim.components.index(e) for e in case.AUDIT_ELEMENTS]
        potassium = case.AUDIT_ELEMENTS.index("K")
        car = sim.headings.index("Carnallite")
        car0 = sim.results[0][car].copy()
        inventory0 = case.inventories(sim, initial, cfg, chemistry=chem)
        net = np.zeros_like(inventory0)
        peak_error = 0.0
        peak_flow_error = 0.0
        qout = None

        def initialize(sim, state):
            nonlocal qout
            api = sim.modflow_api
            qout = api.get_value_ptr(api.get_var_address("SIMVALS", "gwf_model", "OUTLET"))

        def transport(sim, state, dt):
            if np.any(qout > 1e-10):
                raise ValueError("Unexpected inflow through the drain")
            trans = state.transported.reshape(sim.ncomps, cfg.nxyz)
            net[:] += (
                (cfg.injection_rate * inflow[elems] + trans[elems][:, screen] @ qout) * dt * 1000
            )

        def step(sim, state):
            nonlocal peak_error, peak_flow_error
            current = case.inventories(sim, state.reacted, cfg, chemistry=chem)
            peak_error = max(peak_error, np.max(abs(current - inventory0 - net) / inventory0))
            peak_flow_error = max(peak_flow_error, abs(qout.sum() + cfg.injection_rate))
            if state.logical_step not in saves:
                return
            api = sim.modflow_api
            heads = api.get_value(api.get_var_address("X", "gwf_model")).reshape(cfg.nz, cfg.nx)
            added = cfg.injection_rate * inflow[elems[potassium]] * state.current_time * 1000
            ratio = state.current_k11 / k0
            if law == "TW15":
                expected = (1 - np.exp(EPSILON * sim.porosity)) / (
                    1 - np.exp(EPSILON * chem.porosity)
                )
            else:
                expected = (sim.porosity / chem.porosity) ** POWER_EXPONENTS.get(law, 3.0)
                if law == "KC":
                    expected *= ((1 - chem.porosity) / (1 - sim.porosity)) ** 2
            # FloPy rounds the text NPF input. Check against the K read by MF6,
            # retaining the plotting script's unrounded denominator for the reported ratio.
            np.testing.assert_allclose(state.current_k11 / sim.results_K[0], expected, rtol=1e-10)
            rows.append(
                dict(
                    law=law,
                    scenario=scenario,
                    day=round(state.current_time, 8),
                    max_phi=sim.porosity.max(),
                    max_K_ratio=ratio.max(),
                    head_difference_m=heads[cfg.inlet_layers, 0].mean() - cfg.outlet_head,
                    mean_drain_cell_head_m=heads[cfg.outlet_layers, -1].mean(),
                    drain_m3_d=-qout.sum(),
                    active_drain_cells=int(np.sum(qout < -1e-10)),
                    net_carnallite_dissolved_pct=100
                    * np.mean((car0 - sim.selected_output[car]) / car0),
                    potassium_extracted_Mmol=(inventory0[potassium] + added - current[potassium])
                    / 1e6,
                    potassium_flux_Mmol=(added - net[potassium]) / 1e6,
                    added_pore_volume_m3=(sim.porosity - chem.porosity).sum() * cfg.cell_volume,
                    max_relative_mass_residual=peak_error,
                    max_flow_residual_m3_d=peak_flow_error,
                )
            )
            print(
                f"{law} {scenario} day {state.current_time:g} elapsed {perf_counter() - start:.1f}s "
                f"max mass residual {peak_error:.3g}",
                flush=True,
            )

        sim.run(hooks=CouplingHooks(on_initialize=initialize, on_transport=transport, on_step=step))
        if sim.modflow_convergence_failures or sim.porosity_clipping:
            raise RuntimeError("Convergence or porosity bounds check failed")
    if len(rows) != len(saves) or rows[-1]["day"] != cfg.days:
        raise RuntimeError("Incomplete run")
    budget = flopy.utils.CellBudgetFile(str(work / "flow.bud"), precision="double")
    try:
        for row in rows:
            sp = budget.get_data(text="DATA-SPDIS", totim=row["day"])[0]
            qx = sp["qx"].reshape(cfg.nz, cfg.nx)[:, ix].clip(min=0)
            row["section_x_m"] = cfg.x[ix]
            row["top20_flux_share_pct"] = np.sort(qx)[-n_top:].sum() / qx.sum() * 100
    finally:
        budget.close()
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["S01", "S11"])
    parser.add_argument("--law", choices=[*LAWS, "added", "all"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    groups = {None: ("KC", "PL3"), "added": ADDED, "all": LAWS}
    laws = groups.get(args.law, (args.law,))
    if args.output is None:
        suffix = "_" + args.scenario if args.scenario else ""
        args.output = case.OUTPUT_DIR / f"ex020_{'_'.join(laws)}{suffix}.csv"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for law in laws:
        for scenario in [args.scenario] if args.scenario else ["S01", "S11"]:
            with TemporaryDirectory(prefix=f"ex020_{law}_{scenario}_") as tmp:
                rows.extend(simulate(scenario, law, args.workers, Path(tmp)))
    with args.output.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
