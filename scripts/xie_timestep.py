"""Run a Xie benchmark in isolation. Write accepted states and solver statistics.

python scripts/xie_timestep.py B1 0.3 results/B1.npz
python scripts/xie_timestep.py B2 0.1 results/B2.npz
python scripts/xie_timestep.py B3 0.1 results/B3.npz
python scripts/xie_timestep.py B4 1 results/B4.npz
Append --tvd for B1-B3 to record native TVD fluxes at every accepted substep.
Use --method Implicit for a separate conservative comparison. The B1/B2
controls use finite differences and the SR outputs of their original inputs.
"""

import argparse
import sys
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.ex014_Xie2015_B1 import run as b1
from examples.ex015_Xie2015_B2 import run as b2
from examples.ex016_Xie2015_B3 import run as b3
from examples.ex017_Xie2015_B4 import run as b4
from mf6pqc import CouplingHooks, ImplicitOptions, __version__
from mf6pqc.utils import get_gwt_model_name


def run(case, maximum, target, *, scale_potassium=False, method="SIA", tvd=False):
    if case is not b3 and scale_potassium:
        raise ValueError("Potassium scaling is a B3 control only")
    extra = {"scale_potassium": True} if scale_potassium else {}
    if tvd:
        if method != "SIA" or case is b4:
            raise ValueError("--tvd requires SIA and an advective Xie example")
        extra["advection"] = "TVD"
    if method == "Implicit":
        extra["implicit"] = ImplicitOptions(
            dense_limit=1024,
            derivative_refresh=1,
            maximum_iterations=80,
            absolute_tolerance=1.0e-6 if case is b4 else 1.0e-8,
            chemical_jacobian="finite_difference" if case in (b1, b2) else "species",
            predict_porosity=False,
            porosity_coupling="conservative",
        )
    target = Path(target).resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    names = list(case.MINERAL_MOLAR_VOLUMES)
    data = dict(
        names=names,
        vm=[case.MINERAL_MOLAR_VOLUMES[name] for name in names],
        constants=[case.POROSITY, case.DIFFC, maximum, case.FINAL_YEARS],
        scale_potassium=scale_potassium,
        version=[
            f"mf6pqc {__version__}",
            *(f"{p} {version(p)}" for p in ("numpy", "flopy", "scipy", "modflowapi", "phreeqcrm")),
        ],
    )
    live = {}
    internal = []
    split_keys = (
        "substeps",
        "retries",
        "min_dt_days",
        "attempted_sweeps",
        "rejected_chemistry_calls",
        "tvd_native_checks",
        "max_substep_iterations",
    )

    def initialize(sim, state):
        api = sim.modflow_api
        ptr = api.get_value_ptr
        nc, nx, nt = sim.ncomps, sim.nxyz, len(state.time_step_schedule)
        live["head"] = ptr("GWF_MODEL/X")
        live["ghb"] = [ptr(f"GWF_MODEL/{pkg}/SIMVALS") for pkg in ("BUSHUI", "GHB_RIGHT")]
        live["c"] = [v["ptr"] for v in state.concentration_variables.values()]
        live["rows"] = [sim.headings.index(m) for m in names]
        if tvd:
            models = [get_gwt_model_name(c).upper() for c in sim.components]
            if not all(ptr(m + "/ADV/IADVWT")[0] == 2 for m in models):
                raise ValueError("Expected native TVD in every GWT model")
            live["inlet"] = ptr("GWF_MODEL/BUSHUI/AUXVAR_IDM").ravel()
            data["litres"] = state.bulk_cell_volume.copy() * 1000.0
            data["advection"] = "TVD"
            for key in split_keys:
                data[key] = np.empty(nt)
        if case is b4:
            live["cnc"] = [
                ptr(f"{get_gwt_model_name(c)}/fixed_cnc/simvals".upper()) for c in sim.components
            ]
            data["cnc"] = np.empty((nt, nc, 2))
        use_sia = method == "SIA"
        settings = sim.config.sia if use_sia else sim.config.implicit
        live["rm_start"] = sim.phreeqc_rm.run_cells_calls
        live["positive_start"] = sim.phreeqc_rm.positive_time_calls
        data.update(
            days=np.empty(nt),
            head=np.empty((nt, nx)),
            phi=np.empty((nt, nx)),
            K=np.empty((nt, nx)),
            minerals=np.empty((nt, len(names), nx)),
            component=np.empty((nt, nc, nx)),
            ghb=np.empty((nt, 2)),
            method=method,
            ions=list(sim.components),
            init=np.array(live["c"]),
            m0=sim.selected_output[live["rows"]].copy(),
            phi0=sim.porosity.copy(),
            coupling="conservative" if use_sia else settings.porosity_coupling,
            tolerance=settings.mineral_tolerance if use_sia else settings.absolute_tolerance,
            max_iterations=settings.maximum_iterations,
            predict_porosity=False if use_sia else settings.predict_porosity,
        )
        if use_sia:
            for key in (
                "iterations",
                "chemistry_calls",
                "activity_updates",
                "kinetic_integrations",
                "linear_refinements",
                "max_gwt_defect",
                "max_kinetic_residual",
                "max_transport_residual",
                "max_transport_reaction_closure",
            ):
                data[key] = np.empty(nt)
        else:
            data["peak_newton_residual"] = np.empty(nt)
        print(
            target.name,
            method,
            nt,
            "steps",
            data["coupling"],
            "tolerance",
            data["tolerance"],
            flush=True,
        )
        if data["coupling"] != "conservative" or data["predict_porosity"]:
            raise ValueError("Expected conservative correction with step-start porosity")

    def substep(sim, state, d):
        if not d["converged"] or d["variant"] != "mass_action" or not d["tvd_native_checks"]:
            raise RuntimeError("TVD step has not passed both solvers")
        left, right = (v[0] for v in live["ghb"])
        if left < 0 or right > 0:
            raise ValueError("Reverse flow needs separate inlet data in the budget")
        # The actual GWT sink uses concentrations before the porosity handoff.
        c = state.transported.reshape(sim.ncomps, -1)
        mass = state.reacted.reshape(c.shape) @ (state.mobile_water_volume * 1000.0)
        solid = sim.selected_output[live["rows"]] @ data["litres"]
        internal.append(
            (
                state.current_time,
                d["dt_days"],
                state.logical_step,
                d["iterations"],
                d["chemistry_calls"],
                d["substep_depth"],
                d["max_gwt_defect"],
                d["max_kinetic_residual"],
                d["max_transport_reaction_closure"],
                left,
                right,
                mass,
                solid,
                live["inlet"] * left * 1000.0,
                c[:, -1] * right * 1000.0,
            )
        )
        if len(internal) % 250 == 0:
            print(
                target.name,
                "substeps",
                len(internal),
                "step",
                state.logical_step + 1,
                "year",
                round(state.current_time / 365.0, 6),
                "dt",
                round(d["dt_days"], 7),
                "s",
                round(time.perf_counter() - start, 1),
                flush=True,
            )

    def record(sim, state):
        i = state.logical_step - 1
        data["days"][i] = state.current_time
        data["head"][i] = live["head"]
        data["ghb"][i] = [v[0] for v in live["ghb"]]
        if "cnc" in live:
            data["cnc"][i] = live["cnc"]
        data["phi"][i] = sim.porosity
        data["K"][i] = state.current_k11
        data["component"][i] = live["c"]
        data["minerals"][i] = sim.selected_output[live["rows"]]
        if method == "SIA":
            step = sim.sia_diagnostics[-1]
            if tvd:
                for key in split_keys:
                    data[key][i] = step[key]
            if (
                not step["converged"]
                or sim.modflow_convergence_failures
                or sim.sia_convergence_failures
            ):
                raise RuntimeError(f"Unconverged step {i + 1}")
            for key in (
                "iterations",
                "chemistry_calls",
                "activity_updates",
                "kinetic_integrations",
                "linear_refinements",
                "max_gwt_defect",
                "max_kinetic_residual",
                "max_transport_residual",
                "max_transport_reaction_closure",
            ):
                data[key][i] = step.get(key, np.nan)
            data["run_cells"] = sim.phreeqc_rm.run_cells_calls - live["rm_start"]
            data["full_integrations"] = sim.phreeqc_rm.positive_time_calls - live["positive_start"]
        else:
            data["peak_newton_residual"][i] = sim.implicit_diagnostics["max_newton_residual"]
        live["count"] = i + 1
        if i == 0 or (i + 1) % 100 == 0:
            print(
                f"step {i + 1}, year {state.current_time / 365:.5g}, "
                f"phi_min {sim.porosity.min():.7g}, elapsed {time.perf_counter() - start:.1f}s",
                flush=True,
            )

    with TemporaryDirectory(prefix="mf6pqc_xie_") as directory:
        work = Path(directory)
        diagnostics = case.run_case(
            maximum,
            work / "simulation",
            work / "output",
            hooks=CouplingHooks(
                on_initialize=initialize, on_step=record, on_substep=substep if tvd else None
            ),
            method=method,
            save_results=False,
            **extra,
        )
    if live["count"] != data["days"].size or not np.isclose(
        data["days"][-1], 365 * case.FINAL_YEARS, rtol=0, atol=1e-6
    ):
        raise RuntimeError("Incomplete integration")
    data.update({"diag_" + k: v for k, v in diagnostics.items() if np.isscalar(v)})
    if tvd:
        keys = (
            "days",
            "dt",
            "parent",
            "iterations",
            "calls",
            "depth",
            "gwt",
            "kinetic",
            "closure",
            "q_in",
            "q_out",
            "aqueous",
            "solid",
            "in_rate",
            "out_rate",
        )
        for k, values in zip(keys, zip(*internal, strict=True), strict=True):
            data["sub_" + k] = np.asarray(values)
        end = np.cumsum(data["substeps"].astype(int)) - 1
        np.testing.assert_array_equal(data["days"], data["sub_days"][end])
        np.testing.assert_allclose(
            np.bincount(data["sub_parent"], weights=data["sub_dt"]),
            np.diff(data["days"], prepend=0.0),
            rtol=1e-9,
            atol=1e-10,
        )
        if data["run_cells"] != sum(data["chemistry_calls"]) or data["full_integrations"]:
            raise RuntimeError("Unexpected chemistry call count")
    data.update(finished=True, elapsed=time.perf_counter() - start)
    with target.open("xb") as stream:
        np.savez_compressed(stream, **data)
    print(target.name, "completed", data["days"].size, "steps", data["elapsed"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("B1", "B2", "B3", "B4"))
    parser.add_argument("max_step_years", type=float)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=("SIA", "Implicit"), default="SIA")
    parser.add_argument("--tvd", action="store_true", help="Run native TVD and audit all substeps")
    parser.add_argument(
        "--scale-potassium", action="store_true", help="B3 only, scale GWT K diagonally"
    )
    args = parser.parse_args(argv)
    run(
        {"B1": b1, "B2": b2, "B3": b3, "B4": b4}[args.case],
        args.max_step_years,
        args.output,
        scale_potassium=args.scale_potassium,
        method=args.method,
        tvd=args.tvd,
    )


if __name__ == "__main__":
    main()
