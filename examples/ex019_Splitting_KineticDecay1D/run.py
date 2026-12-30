"""ex019: analytical decay (A) and feedback from kinetic salt dissolution (B).

Run this file to regenerate the two numerical archives and CSV tables. All
methods share a time grid within a comparison. Strang uses two MF6 half-steps.
Wall times cover the coupling loop (including diagnostics), excluding model
construction, native initialization and export. Each group rotates order.

Use run_benchmarks(salt=False) for A or run_benchmarks(decay=False) for B.
Both SIA variants use the same instantaneous rate in A. SIA_accel enables
source prediction and dynamic Aitken relaxation. In salt_column_metrics.csv
select role=comparison for the four timed configurations. Both SIA variants
use the same local mineral integrator and differ only in Anderson mixing.
The native_kinetics control uses PHREEQC time integration. For both tests
cfl uses the full coupling interval and initial pore velocity. The separate
transport_cfl records the actual MF6 increment (half as long for Strang).
For B, cumulative volume is the integral of the accepted outlet flux. The
interval mean is its increment divided by the full coupling step. Keep these
diagnostics distinct from instantaneous discharge calculated from endpoint K.
run_courant_check() completes the matched transport increments for a separate
sensitivity check. The optional pulse_archive() and pulse_metrics() routines
test a finite injection and are excluded from the constant-feed comparison.
salt_equal_accuracy.csv separates interpolated equal-error times from the
fastest measured settings meeting each target. Optional pinned workers
require psutil and a list of distinct logical IDs on separate physical cores.
"""

from __future__ import annotations

import logging
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
import numpy as np
import pandas as pd
from scipy.special import erfc

from examples.ex019_Splitting_KineticDecay1D.modflow_model import build_model
from examples.example_utils import modflow_paths
from mf6pqc import (
    MF6PQC,
    BackendPaths,
    CellFields,
    CouplingHooks,
    FeedbackOptions,
    OutputOptions,
    SIAOptions,
    SimulationConfig,
)
from mf6pqc.utils import get_gwt_model_name

INPUT_DIR = CASE_DIR / "input_data"
OUTPUT_DIR = CASE_DIR / "output"
MODFLOW_LIBRARY, MODFLOW_EXECUTABLE = modflow_paths()


DAYS_PER_YEAR = 365.25
NGRID_NODES = 16
NINTERIOR_NODES = NGRID_NODES - 1
LENGTH_M = 6.0
GRID_SPACING_M = LENGTH_M / NINTERIOR_NODES
VOLUMETRIC_WATER_CONTENT = 1.0
VELOCITY_M_PER_YEAR = 100.0
DISPERSIVITY_M = 0.2
FINAL_TIME_YEARS = 0.5
DECAY_RATE_PER_YEAR = 100.0
VELOCITY_M_PER_DAY = VELOCITY_M_PER_YEAR / DAYS_PER_YEAR
FINAL_TIME_DAYS = FINAL_TIME_YEARS * DAYS_PER_YEAR
DECAY_RATE_PER_DAY = DECAY_RATE_PER_YEAR / DAYS_PER_YEAR
PAPER_CFL_VALUES = (1.0, 0.5, 0.1)
METHODS = ("SNIA", "Strang", "SIA", "SIA_accel")
REPEATS = 3
NTHREADS = 1

# B uses 16 cells of width 0.4 m. The two fixed-head centres are 6 m apart.
PITZER_DB = CASE_DIR.parent / "ex020_Brine_Feedback2D" / "input_data" / "database.dat"
# 16, 20, 40, 80, 160, 320 and 640 coupling intervals over 10 d.
SALT_DT = (0.625, 0.5, 0.25, 0.125, 1 / 16, 1 / 32, 1 / 64)
SALT_METHODS = METHODS
# The two finest levels for extrapolation are finer than every timed step.
REFERENCE_DT = (1 / 64, 1 / 128, 1 / 256)
SALT_DAYS = 10.0
SALT_PHI = 0.25
SALT_VELOCITY = 0.75  # m/d at t=0
SALT_K0 = SALT_PHI * SALT_VELOCITY * LENGTH_M
PULSE_DAYS = 5.0
PULSE_END = 15.0
PULSE_DT = tuple(2.0**-j for j in range(7))
IONS = ("Na", "K", "Cl")
VOLUMES = {"Halite": 0.0271, "Sylvite": 0.0375}  # L/mol
STOICH = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


def logical_steps_for_cfl(cfl: float) -> int:
    if cfl <= 0.0:
        raise ValueError("CFL must be positive")
    raw_steps = VELOCITY_M_PER_YEAR * FINAL_TIME_YEARS / (GRID_SPACING_M * cfl)
    steps = int(round(raw_steps))
    if not np.isclose(raw_steps, steps, rtol=0.0, atol=1e-10):
        raise ValueError(
            f"CFL={cfl:g} does not divide the fixed final time into an integer number of logical steps"
        )
    return steps


def _cfl_token(cfl: float) -> str:
    return format(cfl, "g").replace(".", "p")


def _profile_key(method: str, cfl: float) -> str:
    return f"profile__{method}__cfl_{_cfl_token(cfl)}"


class PhreeqcInstantaneousRateEvaluator:
    """Evaluate instantaneous rates without retaining trial chemistry states."""

    def __init__(self) -> None:
        self.simulator: MF6PQC | None = None
        self.calls = 0

    def bind(self, simulator: MF6PQC) -> None:
        self.simulator = simulator

    def __call__(
        self, components: tuple[str, ...], concentrations: np.ndarray, target_time_days: float
    ) -> np.ndarray:
        simulator = self.simulator
        if simulator is None:
            raise RuntimeError("The PhreeqcRM rate evaluator is not bound")
        self.calls += 1
        state_id = 3
        simulator.phreeqc_rm.StateSave(state_id)
        try:
            simulator.phreeqc_rm.SetConcentrations(
                np.asarray(concentrations, dtype=float).reshape(-1)
            )
            simulator.phreeqc_rm.SetTime(target_time_days * 24.0 * 60.0 * 60.0)
            simulator.phreeqc_rm.SetTimeStep(0.0)
            simulator.phreeqc_rm.RunCells()
            selected = np.asarray(simulator.phreeqc_rm.GetSelectedOutput(), dtype=float).reshape(
                -1, simulator.nxyz
            )
        finally:
            simulator.phreeqc_rm.StateApply(state_id)
            simulator.phreeqc_rm.StateDelete(state_id)
        rates = np.zeros_like(concentrations)
        spe_index = components.index("Spe")
        rate_index = simulator.headings.index("Spe_rate_per_day")
        rates[spe_index] = selected[rate_index]
        rates[spe_index, 0] = 0.0
        return rates


def analytical_solution(x_m: np.ndarray) -> np.ndarray:
    x_m = np.asarray(x_m, dtype=float)
    dispersion = VELOCITY_M_PER_YEAR * DISPERSIVITY_M
    root = np.sqrt(VELOCITY_M_PER_YEAR**2 + 4.0 * DECAY_RATE_PER_YEAR * dispersion)
    scale = 2.0 * np.sqrt(dispersion * FINAL_TIME_YEARS)
    return (
        0.5
        * np.exp(VELOCITY_M_PER_YEAR * x_m / (2.0 * dispersion))
        * (
            np.exp(-root * x_m / (2.0 * dispersion)) * erfc((x_m - root * FINAL_TIME_YEARS) / scale)
            + np.exp(root * x_m / (2.0 * dispersion))
            * erfc((x_m + root * FINAL_TIME_YEARS) / scale)
        )
    )


def error_metrics(profile: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    difference = np.asarray(profile) - np.asarray(reference)
    return {
        "l2": float(np.linalg.norm(difference)),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "l1_mean": float(np.mean(np.abs(difference))),
        "linf": float(np.max(np.abs(difference))),
    }


class Work:
    """Count native solution cycles, including rejected SIA trials.

    MF6 has one IMS solution per transported component in this example.
    Count local mass-action sweeps separately from the native GWT solves.
    """

    def initialize(self, sim, state):
        api = sim.modflow_api
        self.api = api
        self.flow = int(api.get_value_ptr("GWF_MODEL/IDSOLN")[0])
        self.ids = [
            int(api.get_value_ptr(get_gwt_model_name(c).upper() + "/IDSOLN")[0])
            for c in sim.components
        ]
        if len(set([self.flow, *self.ids])) != sim.ncomps + 1:
            raise RuntimeError("This counter needs separate flow and component solvers")
        self.cycles = dict.fromkeys([self.flow, *self.ids], 0)
        self.orig_prepare = api.prepare_solve
        self.calls0 = sim.phreeqc_rm.run_cells_calls
        self.positive0 = sim.phreeqc_rm.positive_time_calls
        api.prepare_solve = self.prepare

    def prepare(self, sid):
        self.cycles[sid] += 1
        return self.orig_prepare(sid)

    def restore(self):
        if hasattr(self, "orig_prepare"):
            self.api.prepare_solve = self.orig_prepare

    def measure(self, sim, method, steps, dt, on_step=None):
        try:
            sim.run(method, hooks=CouplingHooks(on_initialize=self.initialize, on_step=on_step))
        finally:
            self.restore()
        d = sim.sia_diagnostics
        if (
            sim.final_time_step_index != steps
            or not np.isclose(sim.result_times[-1], steps * dt, rtol=1e-12, atol=1e-10)
            or sim.modflow_convergence_failures
            or sim.sia_convergence_failures
            or sim.porosity_clipping
            or (method == "SIA" and (len(d) != steps or not all(v["converged"] for v in d)))
        ):
            raise RuntimeError(f"Unverified endpoint for {method} at dt={dt}")
        positive = sim.phreeqc_rm.positive_time_calls - self.positive0
        count = sum(self.cycles[i] for i in self.ids)
        return dict(
            method=method,
            logical_steps=steps,
            logical_dt_days=dt,
            nthreads=NTHREADS,
            ncomponents=sim.ncomps,
            gwt_solves=count,
            gwf_solves=self.cycles[self.flow],
            chemistry_calls=sim.phreeqc_rm.run_cells_calls - self.calls0,
            full_phreeqc_reaction_steps=positive,
            sia_variant=sim.coupling_diagnostics()["variant"] if d else "",
            total_sia_iterations=sum(sim.sia_iterations) if d else None,
            mean_sia_iterations=np.mean(sim.sia_iterations) if d else None,
            max_sia_iterations=max(sim.sia_iterations) if d else None,
            source_cutbacks=sum(v.get("source_cutbacks", 0) for v in d),
            max_transport_residual=max(
                (v["max_transport_residual"] for v in d if "max_transport_residual" in v),
                default=None,
            ),
            max_kinetic_residual=max(
                (v["max_kinetic_residual"] for v in d if "max_kinetic_residual" in v), default=None
            ),
            wall_time_seconds=sim.last_run_wall_time_seconds,
        )


def run_method(method: str, cfl: float) -> tuple[np.ndarray, dict]:
    """A: compare C/C0 with the analytical profile at the 15 reference nodes."""
    if method not in METHODS:
        raise ValueError(f"Unknown comparison method: {method}")
    accelerated = method == "SIA_accel"
    solver = "SIA" if accelerated else method
    steps = logical_steps_for_cfl(cfl)
    evaluator = PhreeqcInstantaneousRateEvaluator() if solver == "SIA" else None
    with TemporaryDirectory(prefix="mf6pqc_decay_") as folder:
        workspace = Path(folder) / "model"
        cfg = SimulationConfig(
            "ex019_A",
            NGRID_NODES,
            BackendPaths(
                INPUT_DIR / "database.dat",
                INPUT_DIR / "input.pqi",
                MODFLOW_LIBRARY,
                workspace,
                Path(folder) / "out",
            ),
            nthreads=NTHREADS,
            fields=CellFields(pressure_atm=1.0, porosity=VOLUMETRIC_WATER_CONTENT),
            sia=SIAOptions(
                maximum_iterations=80,
                relative_tolerance=1.0e-6,
                absolute_tolerance=1.0e-9,
                source_relaxation=1.0,
                rate_evaluator=evaluator,
                accelerate=accelerated,
            ),
            output=OutputOptions(save_steps=[steps]),
            fail_on_modflow_nonconvergence=True,
        )
        with MF6PQC.from_config(cfg) as sim:
            if evaluator:
                evaluator.bind(sim)
            zones = np.full(NGRID_NODES, int(evaluator is None), dtype=np.int32)
            zones[0] = 0
            initial = sim.setup(ic_map={"solution": 0, "kinetics": zones})
            inlet = sim.get_initial_concentrations(1)
            build_model(
                mf6_executable=MODFLOW_EXECUTABLE,
                workspace=workspace,
                species=sim.get_components(),
                initial_concentrations=initial,
                inflow_concentrations=inlet,
                ncol=NGRID_NODES,
                length=LENGTH_M,
                perlen=FINAL_TIME_DAYS,
                nstp=steps * (2 if method == "Strang" else 1),
                porosity=VOLUMETRIC_WATER_CONTENT,
                alh=DISPERSIVITY_M,
                advection_scheme="CENTRAL",
                boundary_node_species="Spe",
                pore_velocity=VELOCITY_M_PER_DAY,
            )
            dt = FINAL_TIME_DAYS / steps
            work = Work()
            meta = work.measure(sim, solver, steps, dt)
            meta["method"] = method
            meta["accelerate"] = accelerated if evaluator else None
            counts = [work.cycles[i] for i in work.ids]
            if len(set(counts)) != 1:
                raise RuntimeError("A requires complete component sweeps")
            address = sim.modflow_api.get_var_address("X", get_gwt_model_name("Spe"))
            c0 = float(inlet[sim.components.index("Spe")])
            c = sim.modflow_api.get_value(address).copy().ravel() / c0
            if not (
                np.isclose(c[0], 1.0, atol=1.0e-8) and np.all(np.isfinite(c)) and np.min(c) >= 0
            ):
                raise RuntimeError("Invalid decay profile")
            meta.update(
                cfl=cfl,
                transport_cfl=cfl / (2 if method == "Strang" else 1),
                logical_dt_years=dt / DAYS_PER_YEAR,
                damkohler_per_step=DECAY_RATE_PER_DAY * dt,
                phreeqc_inlet_concentration_mol_per_l=c0,
                boundary_endpoint_concentration=c[0],
                advection_scheme="CENTRAL",
                sia_source_form="instantaneous" if evaluator else "",
                reported_interior_nodes=NINTERIOR_NODES,
                transport_solves=counts[0],
                reaction_evaluations=evaluator.calls if evaluator else steps,
                instantaneous_phreeqc_rate_evaluations=evaluator.calls if evaluator else 0,
                diagnostic_respeciations=steps if method == "Strang" else 0,
            )
            return c[1:], meta


class SaltBudget(Work):
    """Integrate boundary fluxes before reactions and audit the accepted inventory."""

    def __init__(self, sim, initial, inlet, method, dt, restore_at=None):
        self.subdt = dt / 2 if method == "Strang" else dt
        self.rows = [sim.components.index(i) for i in IONS]
        self.mrows = [sim.headings.index(i) for i in VOLUMES]
        self.inlet = inlet[self.rows]
        self.brine = initial[self.rows, 0].copy()
        self.switch = None if restore_at is None else round(restore_at / self.subdt)
        self.substep = 0
        self.net = np.zeros(len(IONS))
        self.cumulative = 0.0
        aq = initial[self.rows].copy()
        solids = sim.selected_output[self.mrows].copy()
        # Constant cell volume in litres, concentrations in mol/L solution,
        # mineral inventory in mol/L bulk. Unit cross-section in m2.
        self.litres = GRID_SPACING_M * 1000.0
        self.m0 = self.inventory(aq, solids, sim.porosity)
        self.frames = []
        self.capture(0.0, aq, solids, sim.porosity, np.full(NGRID_NODES, SALT_K0))

    def inventory(self, aq, solids, phi):
        return self.litres * (aq @ phi + STOICH @ solids.sum(axis=1))

    def initialize(self, sim, state):
        super().initialize(sim, state)
        self.values = [state.concentration_variables[c]["ptr"] for c in IONS]
        self.qin = self.api.get_value_ptr("GWF_MODEL/INLET/SIMVALS")
        self.qout = self.api.get_value_ptr("GWF_MODEL/OUTLET/SIMVALS")
        # Observe both accepted MF6 substeps in Strang. A logical-step hook
        # alone misses the first discharge and samples post-reaction water.
        self.original_finalize = self.api.finalize_time_step
        self.api.finalize_time_step = self.flux

    def flux(self):
        self.original_finalize()
        qi, qo = float(self.qin[0]), float(self.qout[0])
        if qi < 0 or qo > 0:
            raise RuntimeError("Reversed flow requires a different boundary budget")
        self.cumulative -= qo * self.subdt
        feed = self.brine if self.switch is not None and self.substep >= self.switch else self.inlet
        self.net += (qi * feed + qo * np.array([c[-1] for c in self.values])) * self.subdt * 1000.0
        self.substep += 1

    def restore(self):
        if hasattr(self, "original_finalize"):
            self.api.finalize_time_step = self.original_finalize
        super().restore()

    def capture(self, t, aq, solids, phi, k):
        # Reconstruct discharge from end-of-step K with the same 1 m head
        # drop and half-cell resistances for all three splitting orders.
        q = 1.0 / np.sum(0.5 * GRID_SPACING_M * (1.0 / k[:-1] + 1.0 / k[1:]))
        balance = (self.inventory(aq, solids, phi) - self.m0 - self.net) / self.m0
        self.frames.append(
            dict(
                days=t,
                aqueous=aq,
                minerals=solids,
                porosity=phi.copy(),
                K=k.copy(),
                discharge=q,
                outflow_m3=self.cumulative,
                element_balance=balance,
            )
        )

    def record(self, sim, state):
        k = state.current_k11 if sim.if_update_porosity_K else np.full(NGRID_NODES, SALT_K0)
        self.capture(
            state.current_time,
            np.array(self.values).reshape(len(IONS), -1),
            sim.selected_output[self.mrows].copy(),
            sim.porosity,
            k,
        )

    def fields(self):
        data = {k: np.stack([row[k] for row in self.frames]) for k in self.frames[0]}
        if (
            not all(np.isfinite(a).all() for a in data.values())
            or data["aqueous"].min() < 0
            or data["minerals"].min() < 0
            or np.max(np.abs(data["element_balance"])) > 1.0e-7
        ):
            raise RuntimeError("Salt test failed the physical or element balance checks")
        return data


def run_salt(
    method,
    dt,
    *,
    feedback=True,
    kinetics="auto",
    accelerate=True,
    duration=SALT_DAYS,
    restore_at=None,
):
    """B: two kinetic salts sharing Cl, constant density and fixed end heads."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Time step must be finite and positive")
    steps = round(duration / dt)
    if steps < 1 or not np.isclose(steps * dt, duration, rtol=1e-12, atol=1e-12):
        raise ValueError("Time step must divide the duration exactly")
    if restore_at is not None and (
        not 0.0 < restore_at < duration
        or not np.isclose(round(restore_at / dt) * dt, restore_at, rtol=0.0, atol=1e-11)
    ):
        raise ValueError("Switch the inflow only between complete coupling intervals")
    with TemporaryDirectory(prefix="mf6pqc_salt_") as folder:
        workspace = Path(folder) / "model"
        cfg = SimulationConfig(
            "ex019_B",
            NGRID_NODES,
            BackendPaths(
                PITZER_DB,
                INPUT_DIR / "salt_column.pqi",
                MODFLOW_LIBRARY,
                workspace,
                Path(folder) / "out",
            ),
            nthreads=NTHREADS,
            fields=CellFields(
                pressure_atm=1.0, porosity=SALT_PHI, free_water_diffusion_model_units=0.0
            ),
            feedback=FeedbackOptions(
                update_porosity_and_k=feedback,
                vertical_to_horizontal_k_ratio=1.0,
                mineral_molar_volumes=VOLUMES,
                fail_on_porosity_clipping=True,
            ),
            sia=SIAOptions(
                relative_tolerance=1.0e-6,
                absolute_tolerance=1.0e-9,
                mineral_tolerance=1.0e-8,
                kinetics=kinetics,
                accelerate=accelerate,
            ),
            output=OutputOptions(save_steps=[steps]),
            fail_on_modflow_nonconvergence=True,
        )
        with MF6PQC.from_config(cfg) as sim:
            initial = (
                sim.setup(ic_map={"solution": 0, "kinetics": 1}).reshape(sim.ncomps, -1).copy()
            )
            inlet = sim.get_initial_concentrations(1).copy()
            # Both solutions were charge-balanced by PHREEQC. Remove only
            # their initial charge-balance roundoff in the GWT input.
            j = sim.components.index("Charge")
            if max(np.max(abs(initial[j])), abs(inlet[j])) > 1.0e-8:
                raise ValueError("Input solutions must be charge-balanced")
            initial[j] = 0.0
            inlet[j] = 0.0
            build_model(
                mf6_executable=MODFLOW_EXECUTABLE,
                workspace=workspace,
                species=sim.get_components(),
                initial_concentrations=initial.ravel(),
                inflow_concentrations=inlet,
                ncol=NGRID_NODES,
                length=NGRID_NODES * GRID_SPACING_M,
                perlen=duration,
                nstp=steps * (2 if method == "Strang" else 1),
                porosity=SALT_PHI,
                alh=DISPERSIVITY_M,
                advection_scheme="UPSTREAM",
                boundary_node_species=None,
                pore_velocity=SALT_VELOCITY,
                restore_at=restore_at,
            )
            monitor = SaltBudget(sim, initial, inlet, method, dt, restore_at)
            meta = monitor.measure(sim, method, steps, dt, monitor.record)
            if method == "SIA":
                mineral = kinetics == "mass_action" or (kinetics == "auto" and accelerate)
                expected = "mass_action" if mineral else "phreeqc"
                if meta["sia_variant"] != expected:
                    raise RuntimeError(f"Requested {expected}, got {meta['sia_variant']}")
            h = monitor.fields()
            if restore_at is not None:
                count = 2 if method == "Strang" else 1
                if monitor.substep != steps * count:
                    raise RuntimeError("Incomplete boundary flux history")
                if method == "SIA":
                    h["iterations"] = np.asarray(sim.sia_iterations, dtype=int)
            meta.update(
                cfl=SALT_VELOCITY * dt / GRID_SPACING_M,
                transport_cfl=SALT_VELOCITY * monitor.subdt / GRID_SPACING_M,
                initial_velocity_m_d=SALT_VELOCITY,
                grid_spacing_m=GRID_SPACING_M,
                advection_scheme="UPSTREAM",
                accelerate=accelerate if method == "SIA" else None,
                kinetics=kinetics if method == "SIA" else None,
                feedback=feedback,
                restore_at_days=restore_at,
                discharge_m3_d=h["discharge"][-1],
                outflow_m3=h["outflow_m3"][-1],
                flow_change_pct=100 * (h["discharge"][-1] / h["discharge"][0] - 1),
                k_max_ratio=h["K"][-1].max() / SALT_K0,
                max_phi=h["porosity"][-1].max(),
                max_relative_element_error=np.abs(h["element_balance"]).max(),
            )
            return h, meta


def rms(a):
    return float(np.sqrt(np.mean(a * a)))


def differences(h, ref):
    """Endpoint NRMSE scales each ion and mineral by its own initial concentration."""
    row = {}
    for key, names in (("aqueous", IONS), ("minerals", tuple(VOLUMES))):
        delta = h[key][-1] - ref[key]
        scaled = delta / h[key][0]
        row[key + "_nrmse_pct"] = 100 * rms(scaled)
        for name, err in zip(names, scaled, strict=True):
            row[name + "_nrmse_pct"] = 100 * rms(err)
    row["phi_rmse"] = rms(h["porosity"][-1] - ref["porosity"])
    for key in ("discharge", "outflow_m3"):
        row[key + "_error_pct"] = 100 * abs(h[key][-1] / ref[key] - 1)
    return row


def discharge_reference(runs):
    """Extrapolate endpoint Q and the actual cumulative CHD budget independently."""
    t = runs["SNIA", REFERENCE_DT[0]]["days"]
    curves = {}
    for method in ("SNIA", "Strang"):
        q = []
        for dt in REFERENCE_DT:
            h = runs[method, dt]
            idx = np.rint(t / dt).astype(int)
            np.testing.assert_allclose(h["days"][idx], t, rtol=0, atol=1e-10)
            q.append(h["discharge"][idx])
        curves[method] = 2 * q[2] - q[1]
    result = dict(
        reference_days=t,
        reference_discharge_curve=0.5 * (curves["SNIA"] + curves["Strang"]),
        reference_discharge_spread=abs(curves["SNIA"] - curves["Strang"]),
    )
    # Cumulative outflow includes both MF6 half-steps of the symmetric split.
    # Directly extrapolate the volume, without integrating reconstructed Q(K).
    for method in ("SNIA", "Strang"):
        volumes = []
        for dt in REFERENCE_DT:
            h = runs[method, dt]
            volumes.append(h["outflow_m3"][np.rint(t / dt).astype(int)])
        result[method + "_vol_coarse"] = 2 * volumes[1] - volumes[0]
        result[method + "_vol_fine"] = 2 * volumes[2] - volumes[1]
    result["reference_outflow_curve_m3"] = 0.5 * (
        result["SNIA_vol_fine"] + result["Strang_vol_fine"]
    )
    return result


def interval_flow(h, reference):
    """Compare mean outlet rates over exactly the same physical intervals."""
    times = h["days"]
    idx = np.searchsorted(reference["reference_days"], times)
    np.testing.assert_allclose(reference["reference_days"][idx], times, rtol=0, atol=1.0e-10)
    widths = np.diff(times)
    if not np.all(widths > 0):
        raise ValueError("Expected increasing output times")
    mean_q = np.diff(h["outflow_m3"]) / widths

    def rates(key):
        return np.diff(reference[key][idx]) / widths

    ref_q = rates("reference_outflow_curve_m3")
    if not np.all(ref_q > 0):
        raise ValueError("Interval reference discharge must be positive")
    err = 100 * (mean_q / ref_q - 1)
    spread = 100 * rms((rates("SNIA_vol_fine") - rates("Strang_vol_fine")) / ref_q)
    refinement = max(
        100 * rms((rates(m + "_vol_coarse") - rates(m + "_vol_fine")) / ref_q)
        for m in ("SNIA", "Strang")
    )
    if max(spread, refinement) >= rms(err):
        raise ValueError("Reference needs finer time steps for the outlet flux")
    series = dict(
        flow_mid_days=(times[1:] + times[:-1]) / 2,
        mean_q_m3_d=mean_q,
        reference_mean_q_m3_d=ref_q,
        mean_q_bias_pct=err,
    )
    summary = dict(
        mean_q_rmsre_pct=rms(err),
        mean_q_peak_abs_pct=np.max(abs(err)),
        mean_q_ref_spread_pct=spread,
        mean_q_ref_refinement_pct=refinement,
    )
    return series, summary


def temporal_reference(cpus=()):
    """Independently extrapolate SNIA and Strang on the same fixed grid.

    The underlying backward-Euler transport is first order even in the
    symmetric split. Check both successive extrapolations and agreement
    across schemes. Use the mean of the two finest extrapolations.
    """
    keys = ("aqueous", "minerals", "porosity", "discharge", "outflow_m3")
    estimates = []
    extra = {}
    rows = []
    targets = [(m, dt) for m in ("SNIA", "Strang") for dt in REFERENCE_DT]
    if cpus:
        with ProcessPoolExecutor(max_workers=min(len(targets), len(cpus))) as pool:
            raw = dict(zip(targets, pool.map(_reference_run, targets), strict=True))
    else:
        raw = {pair: _reference_run(pair) for pair in targets}
    extra.update(discharge_reference({key: value[0] for key, value in raw.items()}))
    for method in ("SNIA", "Strang"):
        history = []
        for dt in REFERENCE_DT:
            h, row = raw[method, dt]
            history.append(h)
            rows.append((h, row))
            print(
                "B reference",
                method,
                dt,
                "days",
                round(row["wall_time_seconds"], 2),
                "s",
                flush=True,
            )
        for level, (a, b) in enumerate(pairwise(history)):
            estimate = {k: 2 * b[k][-1] - a[k][-1] for k in keys}
            for k in keys:
                extra[f"{method}_extrap_{level}_{k}"] = estimate[k]
            estimates.append(estimate)
    r = {k: 0.5 * (estimates[1][k] + estimates[3][k]) for k in keys}
    for k, v in r.items():
        extra["reference_" + k] = v
        extra["crosscheck_" + k] = np.max(abs(estimates[1][k] - estimates[3][k]))
    for h, row in rows:
        row.update(differences(h, r))
    # Empirical sensitivity of the reference under refinement and change of scheme.
    for key in ("aqueous", "minerals"):
        scale = rows[0][0][key][0]
        for title, pairs in (("refinement", ((0, 1), (2, 3))), ("crosscheck", ((1, 3),))):
            extra[f"{title}_{key}_pct"] = 100 * max(
                rms((estimates[i][key] - estimates[j][key]) / scale) for i, j in pairs
            )
    return r, extra, [row for _, row in rows]


def _reference_run(pair):
    return run_salt(*pair)


def _record(data, key, result, tag, turn, cpu=None):
    fields, meta = result
    if key not in data:
        data[key] = (fields, meta, [])
    first, stats, times = data[key]
    for name in ("gwt_solves", "logical_steps", "sia_variant"):
        if meta[name] != stats[name]:
            raise RuntimeError(f"Non-repeatable {name} at {key}")
    for name in first:
        np.testing.assert_allclose(fields[name], first[name], rtol=1.0e-8, atol=1.0e-10)
    times.append(meta["wall_time_seconds"])
    if cpu is not None:
        stats[f"cpu_{turn + 1}"] = cpu
    print(tag, key, "repeat", turn + 1, "time", round(times[-1], 3), "s", flush=True)


def _summarize(data):
    for _, meta, times in data.values():
        meta["wall_time_seconds"] = float(np.median(times))
        meta["time_min_s"] = min(times)
        meta["time_max_s"] = max(times)
        meta["repeats"] = len(times)
        for i, t in enumerate(times, 1):
            meta[f"trial_{i}_s"] = t
    return data


def compare_group(run, settings, tag):
    """Rotate positions within each block of repeats."""
    data = {}
    for turn in range(REPEATS):
        for key in settings[turn % len(settings) :] + settings[: turn % len(settings)]:
            _record(data, key, run(*key), tag, turn)
    return _summarize(data)


def _benchmark_block(task):
    """Keep the four variants of a matched run on the same core."""
    dt, turn, offset, cpu, tag = task
    if cpu is not None:
        import psutil

        psutil.Process().cpu_affinity([cpu])
    order = METHODS[offset:] + METHODS[:offset]
    results = {}
    for label in order:
        if tag == "A":
            profile, meta = run_method(label, dt)
            result = ({"profile": profile}, meta)
        elif tag == "pulse":
            result = run_pulse(label, dt)
        elif label in ("SIA", "SIA_accel"):
            result = run_salt("SIA", dt, kinetics="mass_action", accelerate=label == "SIA_accel")
        else:
            result = run_salt(label, dt)
        result[1]["method"] = label
        results[label] = result
        if cpu is not None:
            print(
                tag,
                dt,
                label,
                turn + 1,
                "finished",
                round(result[1]["wall_time_seconds"], 2),
                flush=True,
            )
    return results


def _run_lane(lane):
    return [(task, _benchmark_block(task)) for task in lane]


def _matched_grid(tag, levels, cpus):
    """Optional parallel runs use independent solver processes on disjoint CPU cores."""
    if len(set(cpus)) != len(cpus):
        raise ValueError("Provide distinct CPU identifiers")
    tasks = [
        (dt, turn, (i + turn) % len(METHODS))
        for turn in range(REPEATS)
        for i, dt in enumerate(levels)
    ]
    if cpus:
        # Balance work by step count, keeping each four-way block together.
        lanes = {cpu: [] for cpu in cpus}
        load = dict.fromkeys(cpus, 0.0)
        for dt, turn, offset in sorted(tasks):
            cpu = min(load, key=load.get)
            lanes[cpu].append((dt, turn, offset, cpu, tag))
            load[cpu] += 1 / dt
        with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
            blocks = [pair for lane in pool.map(_run_lane, lanes.values()) for pair in lane]
    else:
        blocks = _run_lane([(*task, None, tag) for task in tasks])
    data = {}
    for (dt, turn, _, cpu, _), block in sorted(blocks, key=lambda item: (-item[0][0], item[0][1])):
        for label in METHODS:
            _record(data, (label, dt), block[label], tag, turn, cpu)
    return _summarize(data)


def salt_grid(cpus=()):
    return _matched_grid("B", SALT_DT, cpus)


def run_pulse(label, dt, *, feedback=True):
    """Displace brine with dilute water, then return to the initial feed composition."""
    if label not in METHODS:
        raise ValueError(f"Unknown pulse method: {label}")
    solver = "SIA" if label == "SIA_accel" else label
    h, meta = run_salt(
        solver,
        dt,
        feedback=feedback,
        duration=PULSE_END,
        restore_at=PULSE_DAYS,
        kinetics="mass_action" if solver == "SIA" else "auto",
        accelerate=label == "SIA_accel",
    )
    meta["method"] = label
    return h, meta


def _pulse_ref_run(pair):
    return run_pulse(*pair)


def pulse_archive(cpus=()):
    """Retain complete trajectories so all accuracy metrics can be checked independently."""
    data = _matched_grid("pulse", PULSE_DT, cpus)
    store = dict(
        pulse_days=PULSE_DAYS,
        duration_days=PULSE_END,
        ions=IONS,
        mineral_names=list(VOLUMES),
        x_m=np.arange(NGRID_NODES) * GRID_SPACING_M,
        reference_dt_days=REFERENCE_DT,
    )
    rows = []

    def record(key, h, meta, role):
        store.update({key + "_" + field: v for field, v in h.items()})
        rows.append(dict(meta, role=role, key=key))

    for (label, dt), (h, meta, _) in data.items():
        record(f"{label}_{_cfl_token(dt)}", h, meta, "comparison")
    targets = [(m, dt) for m in ("SNIA", "Strang") for dt in REFERENCE_DT]
    if cpus:
        with ProcessPoolExecutor(max_workers=min(len(cpus), len(targets))) as pool:
            refs = list(pool.map(_pulse_ref_run, targets))
    else:
        refs = list(map(_pulse_ref_run, targets))
    for (method, dt), (h, meta) in zip(targets, refs, strict=True):
        record(f"ref_{method}_{_cfl_token(dt)}", h, meta, "reference_grid")
    fixed, meta = run_pulse("SNIA", 0.5, feedback=False)
    record("fixed", fixed, meta, "fixed_properties")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_DIR / "pulse_runs.npz", **store)
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "pulse_runs.csv", index=False)
    print("Pulse histories saved", len(table), flush=True)


def pulse_metrics():
    """Score concurrent snapshots. All methods include the same 15 days and 16 cells."""
    with np.load(OUTPUT_DIR / "pulse_runs.npz", allow_pickle=False) as runs:
        data = {k: runs[k] for k in runs.files}
    table = pd.read_csv(OUTPUT_DIR / "pulse_runs.csv")
    horizon = float(data["duration_days"])
    refinement = tuple(data["reference_dt_days"])
    common = data["ref_SNIA_" + _cfl_token(refinement[0]) + "_days"]
    days = np.arange(1, int(horizon) + 1, dtype=float)

    def index(source, query):
        idx = np.searchsorted(source, query)
        np.testing.assert_allclose(source[idx], query, atol=1e-10, rtol=0)
        return idx

    daily = index(common, days)

    def discrepancy(left, right, initial):
        return 100 * rms((left[daily] - right[daily]) / initial)

    data.update(reference_days=common, evaluation_days=days)
    tests = ("aqueous", "minerals", "discharge", "outflow_m3", "porosity")
    for name in tests:
        limits = []
        for method in ("SNIA", "Strang"):
            trajectories = []
            for step in refinement:
                key = f"ref_{method}_{_cfl_token(step)}"
                traj = data[key + "_" + name]
                trajectories.append(traj[index(data[key + "_days"], common)])
            coarse, medium, fine = trajectories
            limits.extend([2 * medium - coarse, 2 * fine - medium])
        r = 0.5 * (limits[1] + limits[3])
        if not np.isfinite(r).all():
            raise ValueError("Invalid reference history")
        data["reference_" + name] = r
        if name in ("aqueous", "minerals", "discharge"):
            data["refinement_" + name + "_pct"] = max(
                discrepancy(limits[0], limits[1], r[0]),
                discrepancy(limits[2], limits[3], r[0]),
            )
            data["crosscheck_" + name + "_pct"] = discrepancy(limits[1], limits[3], r[0])
    rows = []
    for row in table.to_dict("records"):
        stem = row["key"] + "_"
        t = data[stem + "days"]
        di = index(t, days)
        out = row.copy()
        if row["role"] != "fixed_properties":
            for field, names in (("aqueous", IONS), ("minerals", tuple(VOLUMES))):
                x = data[stem + field]
                ref = data["reference_" + field]
                delta = (x[di] - ref[daily]) / x[0]
                out[field + "_nrmse_pct"] = 100 * rms(delta)
                out["final_" + field + "_nrmse_pct"] = 100 * rms(delta[-1])
                for k, name in enumerate(names):
                    out[name + "_nrmse_pct"] = 100 * rms(delta[:, k, :])
            q = data[stem + "discharge"]
            qr = data["reference_discharge"]
            out["discharge_nrmse_pct"] = 100 * rms((q[di] - qr[daily]) / qr[0])
            out["discharge_error_pct"] = 100 * abs(q[-1] / qr[-1] - 1)
            out["outflow_m3_error_pct"] = 100 * abs(
                data[stem + "outflow_m3"][-1] / data["reference_outflow_m3"][-1] - 1
            )
            aq = data[stem + "aqueous"]
            cl = IONS.index("Cl")
            out["Cl_outlet_nrmse_pct"] = 100 * rms(
                (aq[di, cl, -1] - data["reference_aqueous"][daily, cl, -1]) / aq[0, cl, -1]
            )
        rows.append(out)
    result = pd.DataFrame(rows)
    compared = result[result.role == "comparison"]
    if len(compared) != len(METHODS) * len(PULSE_DT) or not compared.repeats.eq(REPEATS).all():
        raise ValueError("Incomplete time-step grid")
    if not np.isclose(data["pulse_days"], PULSE_DAYS) or not np.isclose(horizon, PULSE_END):
        raise ValueError("Incompatible pulse archive")
    for name in ("aqueous", "minerals", "discharge"):
        uncertainty = max(
            data[label + "_" + name + "_pct"] for label in ("crosscheck", "refinement")
        )
        if not uncertainty < compared[name + "_nrmse_pct"].min():
            raise RuntimeError(f"{name} needs additional reference refinement")
    # Paired changes on halving the full coupling step. No order is imposed.
    for m in METHODS:
        block = compared[compared.method == m].sort_values("logical_dt_days", ascending=False)
        for name in ("aqueous", "minerals", "discharge"):
            v = block[name + "_nrmse_pct"].to_numpy()
            result.loc[block.index[1:], name + "_order"] = np.log2(v[:-1] / v[1:])
    np.savez_compressed(
        OUTPUT_DIR / "pulse_column_data.npz",
        **{k: v for k, v in data.items() if not k.startswith("ref_")},
    )
    result.to_csv(OUTPUT_DIR / "pulse_column_metrics.csv", index=False)
    return result


def test_a(cpus=()):
    x = np.arange(1, NGRID_NODES) * GRID_SPACING_M
    centers = x + GRID_SPACING_M / 2
    dense = np.linspace(0, LENGTH_M, 601)
    reference = analytical_solution(x)
    center_reference = analytical_solution(centers)
    profiles = {}
    rows = []

    data = _matched_grid("A", PAPER_CFL_VALUES, cpus)
    for (method, cfl), (fields, meta, _) in data.items():
        p = fields["profile"]
        profiles[_profile_key(method, cfl)] = p
        for prefix, ref in (("paper_node_", reference), ("cell_center_", center_reference)):
            meta.update({prefix + k: v for k, v in error_metrics(p, ref).items()})
        rows.append(meta)
    return (
        dict(
            **profiles,
            x_paper_nodes_m=x,
            x_modflow_cell_centers_m=centers,
            x_analytical_dense_m=dense,
            analytical_paper_nodes=reference,
            analytical_cell_centers=center_reference,
            analytical_dense=analytical_solution(dense),
        ),
        rows,
    )


def test_b(cpus=()):
    grid = salt_grid(cpus)
    r, store, refs = temporal_reference(cpus)
    store.update(
        ions=np.array(IONS),
        mineral_names=np.array(list(VOLUMES)),
        x_m=np.arange(NGRID_NODES) * GRID_SPACING_M,
        reference_dt_days=REFERENCE_DT,
    )
    rows = []
    for (method, dt), (fields, meta, _) in grid.items():
        label = f"{method}_{_cfl_token(dt)}"
        flow, stats = interval_flow(fields, store)
        fields.update(flow)
        meta.update(stats)
        store.update({label + "_" + k: v for k, v in fields.items()})
        meta.update(role="comparison", **differences(fields, r))
        rows.append(meta)
    # The fixed-property run measures feedback, not error w.r.t. a different
    # physical model. Native SIA controls for the mineral integration choice.
    fixed, f_meta = run_salt("SNIA", 0.25, feedback=False)
    store.update({"fixed_" + k: v for k, v in fixed.items()})
    rows.append(dict(f_meta, role="fixed_properties"))
    key = ("SIA", 0.25)
    native_run = partial(run_salt, kinetics="phreeqc")
    native, n_meta, _ = compare_group(native_run, [key], "B native control")[key]
    store.update({"native_" + k: v for k, v in native.items()})
    rows.append(dict(n_meta, role="native_kinetics", **differences(native, r)))
    rows.extend(dict(meta, role="reference_grid") for meta in refs)
    return store, rows


# Error levels in percent. Use only targets bracketed by all four methods.
ERROR_LEVELS = {"aqueous": (0.25, 0.5, 1.0), "minerals": (0.125, 0.25, 0.5)}


def equal_accuracy(table):
    """Estimate time at a matched NRMSE and also report the best measured run below it.

    Interpolate piecewise in log(error) and log(time) between consecutive
    step sizes. Wall time may go either way. Never extrapolate, bridge a
    missing run, or confuse the selected discrete step with an estimate.
    """
    cols = ["wall_time_seconds", "time_min_s", "time_max_s"]
    comp = table.loc[table.role == "comparison"]
    series = {m: comp[comp.method == m].sort_values("logical_dt_days") for m in SALT_METHODS}
    for method, block in series.items():
        if not np.array_equal(block.logical_dt_days.to_numpy(), sorted(SALT_DT)):
            raise ValueError(f"Unmatched time grid for {method}")
        t = block[cols].to_numpy()
        if not (
            np.isfinite(t).all()
            and (t > 0).all()
            and (t[:, 1] <= t[:, 0]).all()
            and (t[:, 0] <= t[:, 2]).all()
        ):
            raise ValueError(f"Invalid timings for {method}")
    rows = []
    for quantity, targets in ERROR_LEVELS.items():
        col = f"{quantity}_nrmse_pct"
        for target in targets:
            matches = []
            for method, block in series.items():
                err = block[col].to_numpy(float)
                if not (np.isfinite(err).all() and (err > 0).all()):
                    raise ValueError(f"Invalid {quantity} errors for {method}")
                steps = block.logical_dt_days.to_numpy()
                times = block[cols].to_numpy(float)
                pairs = []
                for i, (e0, e1) in enumerate(zip(err[:-1], err[1:], strict=True)):
                    if min(e0, e1) <= target <= max(e0, e1):
                        if e0 == e1:
                            weight = float(times[i + 1, 0] < times[i, 0])
                        else:
                            weight = np.log(target / e0) / np.log(e1 / e0)
                        val = np.exp(
                            (1 - weight) * np.log(times[i]) + weight * np.log(times[i + 1])
                        )
                        pairs.append((val[0], i, val))
                if not pairs:
                    break
                _, i, (median, low, high) = min(pairs, key=lambda item: item[0])
                best = block[block[col] <= target].sort_values(["wall_time_seconds", col]).iloc[0]
                matches.append(
                    dict(
                        quantity=quantity,
                        target_pct=target,
                        method=method,
                        interpolated_seconds=median,
                        interpolated_low_s=low,
                        interpolated_high_s=high,
                        finer_dt_days=steps[i],
                        coarser_dt_days=steps[i + 1],
                        finer_error_pct=err[i],
                        coarser_error_pct=err[i + 1],
                        best_measured_seconds=best.wall_time_seconds,
                        measured_min_s=best.time_min_s,
                        measured_max_s=best.time_max_s,
                        measured_dt_days=best.logical_dt_days,
                        achieved_pct=best[col],
                        measured_gwt_solves=best.gwt_solves,
                    )
                )
            if len(matches) == len(SALT_METHODS):
                rows.extend(matches)
    out = pd.DataFrame(rows)
    if not out.empty:
        groups = out.groupby(["quantity", "target_pct"])
        for src, label in (
            ("interpolated_seconds", "interpolated"),
            ("best_measured_seconds", "measured"),
        ):
            out[f"{label}_rank"] = groups[src].rank(method="min").astype(int)
            out[f"{label}_relative_time"] = out[src] / groups[src].transform("min")
    return out


def run_benchmarks(*, decay=True, salt=True, cpus=()):
    logging.basicConfig(level=logging.WARNING)
    environment = [
        platform.platform(),
        platform.machine(),
        platform.python_version(),
        *(f"{p} {version(p)}" for p in ("numpy", "flopy", "modflowapi", "phreeqcrm")),
    ]
    print("ex019", environment, "threads", NTHREADS, flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, runner, enabled in (
        ("paper_figure6", partial(test_a, cpus), decay),
        ("salt_column", partial(test_b, cpus), salt),
    ):
        if not enabled:
            continue
        arrays, rows = runner()
        np.savez_compressed(OUTPUT_DIR / f"{name}_data.npz", environment=environment, **arrays)
        table = pd.DataFrame(rows)
        table.to_csv(OUTPUT_DIR / f"{name}_metrics.csv", index=False)
        if name == "salt_column":
            matched = equal_accuracy(table)
            if not matched.empty:
                matched.to_csv(OUTPUT_DIR / "salt_equal_accuracy.csv", index=False)


def courant_check(table, ref):
    """Compare errors on both grids without interpolating measured quantities.

    Hold the entire coupling step fixed first, then match the MF6 transport
    increment instead. The latter doubles the Strang coupling interval. Only
    missing endpoints are solved again, so no timings are pooled here.
    """
    grid = table.loc[table.role.eq("comparison")].set_index(["method", "logical_dt_days"])
    expected = {(m, dt) for m in SALT_METHODS for dt in SALT_DT}
    if not grid.index.is_unique or set(grid.index) != expected:
        raise ValueError("Need the complete matched coupling grid")
    if not grid.loc[["SIA", "SIA_accel"], "sia_variant"].eq("mass_action").all():
        raise ValueError("Use the same mineral integration for both SIA variants")
    metrics = (
        "aqueous_nrmse_pct",
        "minerals_nrmse_pct",
        "discharge_error_pct",
        "outflow_m3_error_pct",
        "max_relative_element_error",
    )
    rows = []
    for basis in ("coupling", "transport"):
        for dt in sorted(SALT_DT):
            for label in SALT_METHODS:
                factor = 2 if label == "Strang" else 1
                interval = dt * factor if basis == "transport" else dt
                key = (label, interval)
                if key in expected:
                    meta = grid.loc[key]
                else:
                    assert label == "Strang" and basis == "transport"
                    fields, meta = run_salt(label, interval)
                    meta.update(differences(fields, ref))
                common = SALT_VELOCITY * dt / GRID_SPACING_M
                actual = meta["cfl" if basis == "coupling" else "transport_cfl"]
                np.testing.assert_allclose(actual, common, rtol=1e-12, atol=0)
                rows.append(
                    dict(
                        matched_interval=basis,
                        matched_cr0=common,
                        method=label,
                        coupling_days=interval,
                        transport_days=interval / factor,
                        coupling_cr0=meta["cfl"],
                        transport_cr0=meta["transport_cfl"],
                        source="comparison" if key in expected else "additional_run",
                        **{field: meta[field] for field in metrics},
                    )
                )
    return pd.DataFrame(rows)


def run_courant_check():
    """Export the optional two-interval sensitivity table separately from timed runs."""
    table = pd.read_csv(OUTPUT_DIR / "salt_column_metrics.csv")
    with np.load(OUTPUT_DIR / "salt_column_data.npz", allow_pickle=False) as data:
        ref = {
            k: data["reference_" + k]
            for k in ("aqueous", "minerals", "porosity", "discharge", "outflow_m3")
        }
    results = courant_check(table, ref)
    results.to_csv(OUTPUT_DIR / "salt_courant_check.csv", index=False)
    return results


def main():
    run_benchmarks()
    run_courant_check()


if __name__ == "__main__":
    main()
