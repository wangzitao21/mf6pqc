"""Closed vertical brine section: native GWF-BUY, GWT and kinetic halite."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mf6pqc import (
    MF6PQC,
    BackendPaths,
    CellFields,
    CouplingHooks,
    FeedbackOptions,
    ProcessBackendFactory,
    SIAOptions,
    SimulationConfig,
)
from mf6pqc.exceptions import BackendError, ConfigurationError, ConvergenceError
from mf6pqc.utils import get_gwt_model_name
from tests.test_implicit_native import LIBRARY, ROOT

DATABASE = ROOT / "examples/ex020_Brine_Feedback2D/input_data/database.dat"
POROSITY = 0.32
VM = 0.0271
CHEMISTRY = """SOLUTION 0
    units mol/kgw
    pH 7
    Na 0.35
    Cl 0.35 charge
END
SOLUTION 1
    units mol/kgw
    pH 7
    Na 6.6
    Cl 6.6 charge
END
KINETICS 1
Halite
    -m0 0.75
    -parms 5e-7
    -tol 1e-12
END
RATES
Halite
    -start
10 salinity = ACT("Na+")
15 k0 = PARM(1)*(1+salinity)
17 k = k0 * EXP(2000*(1/298.15 - 1/TK))
30 moles = k * (1 - SR("Halite")^0.5) * TIME
50 SAVE moles * 1
    -end
END
USER_PUNCH 1
    -headings Halite d_Halite
    -start
10 PUNCH KIN("Halite"), KIN_DELTA("Halite")
    -end
END
SELECTED_OUTPUT 1
    -reset false
    -high_precision true
END
PRINT
 -warnings 0
END
"""


def brine_model(
    workspace,
    components,
    initial,
    shape,
    steps,
    dt,
    density,
    *,
    scheme="UPSTREAM",
    convertible=False,
    chloride_diffusion=0.0008,
):
    import flopy.mf6 as mf

    nl, nc = shape
    model = mf.MFSimulation(sim_ws=workspace, verbosity_level=0)
    model.simulation_data.float_precision = 16
    model.simulation_data.float_characters = 24
    mf.ModflowTdis(model, time_units="DAYS", perioddata=[(steps * dt, steps, 1.0)])
    gwf = mf.ModflowGwf(model, modelname="gwf_model", save_flows=True)

    def ims(name):
        solver = mf.ModflowIms(
            model,
            filename=name + ".ims",
            linear_acceleration="BICGSTAB",
            inner_dvclose=1e-12,
            outer_dvclose=1e-12,
            rcloserecord=1e-12,
            inner_maximum=300,
            outer_maximum=150,
        )
        model.register_ims_package(solver, [name])

    ims(gwf.name)
    grid = dict(
        nlay=nl, nrow=1, ncol=nc, delr=0.5, delc=1.0, top=0.0, botm=-0.5 * np.arange(1, nl + 1)
    )
    mf.ModflowGwfdis(gwf, **grid)
    types = [1] + [0] * (nl - 1) if convertible else 0
    mf.ModflowGwfnpf(gwf, k=1.0, icelltype=types, save_specific_discharge=True)
    h0 = -0.2 if convertible else 1.0
    mf.ModflowGwfic(gwf, strt=h0)
    if convertible:
        mf.ModflowGwfsto(gwf, ss=1.0e-5, sy=0.2, iconvert=types, transient={0: True})
        mf.ModflowGwfchd(
            gwf,
            pname="DATUM",
            save_flows=True,
            auxiliary=list(components),
            stress_period_data=[((0, 0, 0), h0, *initial.reshape(len(components), -1)[:, 0])],
        )
    else:
        # Only one head datum. In a closed steady flow field its net flux is zero.
        mf.ModflowGwfchd(gwf, save_flows=True, stress_period_data=[((0, 0, 0), 1.0)])
    for component, field in zip(
        components, initial.reshape(len(components), nl, 1, nc), strict=True
    ):
        name = get_gwt_model_name(component)
        gwt = mf.ModflowGwt(model, modelname=name)
        ims(name)
        mf.ModflowGwtdis(gwt, **grid)
        mf.ModflowGwtic(gwt, strt=field)
        mf.ModflowGwtmst(gwt, porosity=POROSITY)
        mf.ModflowGwtadv(gwt, scheme=scheme)
        mf.ModflowGwtdsp(
            gwt, diffc=chloride_diffusion if component == "Cl" else 0.0008, xt3d_off=True
        )
        mf.ModflowGwtssm(gwt, sources=[("DATUM", "AUX", component)] if convertible else None)
        mf.ModflowGwtsrc(
            gwt, pname="SRC", stress_period_data=[(cell, 0.0) for cell in np.ndindex(nl, 1, nc)]
        )
        mf.ModflowGwfgwt(
            model,
            exgtype="GWF6-GWT6",
            exgmnamea=gwf.name,
            exgmnameb=name,
            filename=name + ".gwfgwt",
        )
    if density:
        mf.ModflowGwfbuy(
            gwf,
            pname="BUY",
            denseref=1000.0,
            nrhospecies=1,
            packagedata=[(0, 0.0, 0.0, get_gwt_model_name("Cl"), "CONCENTRATION")],
        )
    model.write_simulation(silent=True)


def calculate(
    *,
    density=True,
    mode="auto",
    steps=6,
    dt=0.2,
    shape=(4, 8),
    chemistry=CHEMISTRY,
    relaxation=0.5,
    rho_tol=1.0e-6,
    max_outer=50,
    threads=2,
    calculated=True,
    trace=False,
    check=None,
    scheme="UPSTREAM",
    convertible=False,
    chloride_diffusion=0.0008,
    charge_transport="independent",
):
    with tempfile.TemporaryDirectory(prefix="mf6pqc_brine_") as tmp:
        root = Path(tmp)
        pqi = root / "input.pqi"
        pqi.write_text(chemistry)
        n = np.prod(shape).item()
        cfg = SimulationConfig(
            "brine",
            n,
            BackendPaths(DATABASE, pqi, LIBRARY, root / "model", root / "output"),
            nthreads=threads,
            fields=CellFields(porosity=POROSITY, pressure_atm=1.0),
            feedback=FeedbackOptions(
                update_density=density,
                use_phreeqc_calculated_density=calculated,
                update_porosity_and_k=True,
                vertical_to_horizontal_k_ratio=1.0,
                mineral_molar_volumes={"Halite": VM},
                fail_on_porosity_clipping=True,
            ),
            sia=SIAOptions(
                charge_transport=charge_transport,
                kinetics=mode,
                density_relaxation=relaxation,
                density_tolerance=rho_tol,
                density_max_iterations=max_outer,
                relative_tolerance=1e-8,
                absolute_tolerance=1e-10,
                maximum_iterations=600,
            ),
            fail_on_modflow_nonconvergence=True,
        )
        zone = np.zeros(shape, dtype=np.int32)
        zone[: shape[0] // 2, 1 : shape[1] // 2 + 1] = 1
        with MF6PQC.from_config(cfg) as sim:
            initial = sim.setup({"solution": zone.ravel(), "kinetics": 1})
            brine_model(
                cfg.paths.workspace,
                sim.components,
                initial,
                shape,
                steps,
                dt,
                density,
                scheme=scheme,
                convertible=convertible,
                chloride_diffusion=chloride_diffusion,
            )
            ions = [sim.components.index(c) for c in ("Na", "Cl")]
            mrow = sim.headings.index("Halite")
            drow = sim.headings.index("d_Halite")
            m0 = sim.selected_output[mrow].copy()
            initial_sat = np.ones(n)
            if convertible:
                initial_sat[: shape[1]] = 0.6
            inventory = (initial.reshape(-1, n)[ions] * POROSITY * initial_sat + m0).sum(axis=1)
            net = np.zeros(len(ions))
            history = []

            def record(sim, state):
                c = np.array([v["ptr"] for v in state.concentration_variables.values()])
                m = sim.selected_output[mrow].copy()
                if convertible:
                    flow = sim.modflow_api.get_value_ptr("GWF_MODEL/DATUM/SIMVALS")[0]
                    old_phi = history[-1]["phi"][0] if history else POROSITY
                    before = c[ions, 0] * sim.porosity[0] / old_phi
                    # The common bulk volume is 0.25 m3. Account for the
                    # actual CHD exchange at the old-porosity GWT endpoint.
                    net[:] += (
                        dt * flow / 0.25 * (initial.reshape(-1, n)[ions, 0] if flow > 0 else before)
                    )
                budget = (
                    (c[ions] * sim.porosity * sim.saturation + m).sum(axis=1) - net
                ) / inventory - 1.0
                head = sim.modflow_api.get_value_ptr("GWF_MODEL/X").copy()
                row = dict(
                    c=c,
                    m=m,
                    dm=sim.selected_output[drow].copy(),
                    phi=sim.porosity.copy(),
                    k=state.current_k11.copy(),
                    head=head,
                    budget=budget,
                    sat=sim.saturation.copy(),
                    net=net.copy(),
                    rho_accepted=state.candidate_density.copy() if density else None,
                    rho=sim.density_ptr.copy() if density else None,
                    diag=sim.sia_diagnostics[-1],
                )
                history.append(row)
                if trace:
                    print(
                        "step",
                        state.logical_step,
                        "budget",
                        budget,
                        "m",
                        m.min(),
                        m.max(),
                        "head",
                        np.ptp(head),
                        "rho",
                        np.ptp(row["rho"]) if density else 0,
                        row["diag"],
                        flush=True,
                    )

            start = time.perf_counter()
            sim.run("SIA", hooks=CouplingHooks(on_step=record, on_initialize=check))
            return history, time.perf_counter() - start


PUNCHED = CHEMISTRY.replace("Halite d_Halite", "Halite d_Halite RHO").replace(
    'KIN_DELTA("Halite")', 'KIN_DELTA("Halite"), RHO'
)


class NativeDensityControlTests(unittest.TestCase):
    def test_reuse_ends_as_soon_as_the_density_residual_grows(self):
        from mf6pqc.coupling.sia import run_picard_loop
        from tests.test_porosity_handoff import make_case

        sim, state, _ = make_case(feedback=False, density=True)
        head = np.zeros(3)
        sim.head_addr = "GWF/X"
        sim.modflow_api.get_value_ptr = lambda name: head
        sim.config = SimpleNamespace(sia=SIAOptions(native_density_depth=3))
        sim.sia_density_tolerance = 1e-6
        sim.sia_rtol = 1e-4
        state.verified_transport = object()
        state.accelerate = True
        state.cutbacks = 0
        state.current_dt = 1.0
        state.previous_density = np.full(3, 1000.0)
        state.feasible_rates = np.zeros_like(state.source_rates)
        state.source_difference.fill(0.0)
        state.concentration_difference.fill(0.0)
        state.coupling_difference.fill(0.0)
        seen = []

        def trial(sim, state, start, dt):
            seen.append((state.hold_density, head[0]))
            head[:] = 2.0
            error = (5e-7, 2e-4, 1e-7)[state.picard_iteration]
            state.density_difference = np.full(3, error)
            state.candidate_density = state.previous_density + state.density_difference
            return state.picard_iteration == 2

        with patch("mf6pqc.coupling.sia.run_picard_iteration", trial):
            self.assertEqual(run_picard_loop(sim, state, 0.0, 1.0), 3)
        self.assertEqual(seen, [(False, 0.0), (True, 2.0), (False, 0.0)])
        self.assertEqual(sim.sia_diagnostics[0]["density_iterations"], 2)
        self.assertEqual(sim.sia_diagnostics[0]["density_reuses"], 1)

    def test_joint_mixing_needs_buy_and_a_nonnegative_depth(self):
        for density, depth in [(False, 6), (True, -1), (True, 1.5)]:
            with self.subTest(density=density, depth=depth), self.assertRaises(ConfigurationError):
                MF6PQC(if_update_density=density, sia_native_density_depth=depth)

    def test_failed_trial_restores_head_buy_and_selected_output(self):
        from mf6pqc.coupling.sia import sia_time_step
        from tests.test_porosity_handoff import make_case, packed_concentrations

        sim, state, initial = make_case(feedback=False, density=True)
        head = np.arange(3.0)
        sim.head_addr = "GWF/X"
        sim.modflow_api.get_value_ptr = lambda name: head
        state.previous_density = np.full(3, 1000.0)
        state.candidate_density = state.previous_density.copy()
        sim.density_ptr[:] = 1000.0

        def fail(*_):
            head[:] = -1
            sim.density_ptr[:] = 1200.0
            state.previous_density[:] = 1200.0
            state.candidate_density[:] = 1220.0
            sim.selected_output[:] = 99.0
            state.concentration_variables["Tracer"]["ptr"][:] = 99.0
            sim.phreeqc_rm.backend = SimpleNamespace(closed=True)
            sim.phreeqc_rm.StateApply = sim.phreeqc_rm.StateDelete = self.fail
            raise BackendError("original worker error")

        with (
            patch("mf6pqc.coupling.sia.run_picard_loop", fail),
            self.assertRaisesRegex(BackendError, "original worker error"),
        ):
            sia_time_step(sim, state)
        np.testing.assert_array_equal(head, np.arange(3.0))
        np.testing.assert_array_equal(sim.density_ptr, 1000.0)
        np.testing.assert_array_equal(state.previous_density, 1000.0)
        np.testing.assert_array_equal(state.candidate_density, 1000.0)
        np.testing.assert_array_equal(sim.selected_output, 0.0)
        np.testing.assert_array_equal(packed_concentrations(state), initial.ravel())
        self.assertEqual(state.logical_step, 0)

    def test_tvd_factorization_reuse_requires_identical_coefficients_and_indices(self):
        from scipy.sparse import csr_matrix

        from mf6pqc.coupling.matrix_transport import MatrixTransport

        transport = MatrixTransport.__new__(MatrixTransport)
        transport._tvd_matrix = transport._tvd_factor = None
        matrix = csr_matrix([[2.0, 0.0], [0.0, 3.0]])
        rhs = np.array([2.0, 6.0])
        np.testing.assert_allclose(transport._tvd_predictor(matrix, rhs), [1, 2])
        first = transport._tvd_factor
        np.testing.assert_allclose(transport._tvd_predictor(matrix.copy(), 2 * rhs), [2, 4])
        self.assertIs(transport._tvd_factor, first)
        swapped = csr_matrix([[0.0, 2.0], [3.0, 0.0]])
        np.testing.assert_allclose(transport._tvd_predictor(swapped, rhs), [2, 1])
        np.testing.assert_allclose(transport._tvd_predictor(swapped * 2, rhs), [1, 0.5])


@unittest.skipUnless(
    os.getenv("MF6PQC_NATIVE_TESTS") == "1" and LIBRARY.exists(),
    "Set MF6PQC_NATIVE_TESTS=1 for BUY and TST tests",
)
class NativeDensityTests(unittest.TestCase):
    def test_ex018_parallel_equilibrium_and_joint_mixing(self):
        from examples.ex018_Hamann2015 import run

        # Keep ex018's explicit H2O, Pitzer chemistry, atmospheric CO2,
        # TVD and evaporative SSM on a much smaller two-layer mesh.
        grid = run.Grid(delr=np.full(4, 25.0), delv=np.ones(2), top=2.0)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "CASE_DIR", Path(tmp)),
            patch.object(run, "build_reference_grid", return_value=grid),
            patch.object(run, "ProcessBackendFactory", return_value=ProcessBackendFactory(2)),
        ):
            outputs = []
            for depth in (0, 6):
                label = f"auxmixed_test{depth}"
                run.run_auxmixed(label, method="SIA", steps=2, density_depth=depth)
                with np.load(Path(tmp) / "output" / label / "results.npz") as z:
                    self.assertEqual(z["results"].shape, (2, 15, 8))
                    self.assertEqual(z["headings"][-1], "RHO")
                    self.assertEqual(z["native_density_depth"], depth)
                    np.testing.assert_allclose(z["years"], [0, 0.2])
                    self.assertTrue(np.all(np.isfinite(z["min_transport_evaporation"])))
                    self.assertTrue(np.all(z["min_transport_evaporation"] >= 0.0))
                    self.assertEqual(len(z["density_residual"]), 2)
                    self.assertLessEqual(z["density_residual"].max(), 1e-6)
                    self.assertTrue(np.all(z["flow_solves"] > 0))
                    self.assertTrue(np.all(z["flow_solves"] <= z["sia_iterations"]))
                    if not depth:
                        np.testing.assert_array_equal(z["flow_solves"], z["sia_iterations"])
                    outputs.append((z["aqueous"], z["results"]))
            for control, mixed in zip(*outputs, strict=True):
                np.testing.assert_allclose(mixed, control, atol=1e-7, rtol=1e-7)

    def test_missing_output_columns_are_generated_internally(self):
        bare = CHEMISTRY.split("USER_PUNCH")[0]
        with_ph = bare + "SELECTED_OUTPUT 1\n-reset false\n-pH true\nEND\n"
        # Converge more tightly than the field-to-field comparison, including
        # the case where RHO must be requested from a private output table.
        original, _ = calculate(steps=1, rho_tol=1e-10, threads=1)
        for text in (bare, with_ph):
            observed, _ = calculate(
                steps=1, chemistry=text, calculated=False, rho_tol=1e-10, threads=1
            )
            self.assertEqual(observed[0]["diag"]["variant"], "mass_action")
            for key in ("c", "m", "rho", "k"):
                np.testing.assert_allclose(observed[0][key], original[0][key], rtol=0, atol=1e-9)

    def test_stratified_brine_closure(self):
        states, _ = calculate()
        self.assertGreater(np.ptp(states[0]["head"]), 0.01)
        self.assertGreater(np.ptp(states[0]["rho"]), 100)
        self.assertGreater(states[0]["dm"].max(), 0)
        self.assertLess(states[0]["dm"].min(), 0)
        old = np.full_like(states[0]["m"], 0.75)
        for row in states:
            d = row["diag"]
            self.assertEqual(d["variant"], "mass_action")
            self.assertTrue(d["converged"])
            self.assertEqual(d["kinetic_integrations"], 0)
            self.assertGreater(d["density_iterations"], 1)
            self.assertLessEqual(d["density_residual"], 1e-6)
            self.assertLessEqual(d["max_kinetic_residual"], 1e-8)
            self.assertLessEqual(d["max_transport_residual"], 2e-12)
            np.testing.assert_allclose(row["rho"], row["rho_accepted"], atol=1e-6, rtol=0)
            self.assertLess(abs(row["budget"]).max(), 1e-10)
            np.testing.assert_allclose(row["m"] - old, row["dm"], atol=2e-15, rtol=0)
            np.testing.assert_allclose(
                row["phi"], POROSITY + VM * (0.75 - row["m"]), rtol=0, atol=1e-14
            )
            expected = (row["phi"] / POROSITY) ** 3 * ((1 - POROSITY) / (1 - row["phi"])) ** 2
            np.testing.assert_allclose(row["k"], expected, atol=1e-13, rtol=0)
            old = row["m"]

    def test_relaxation_and_public_density_column_agree(self):
        first, _ = calculate(steps=3, relaxation=0.25)
        second, _ = calculate(steps=3, relaxation=1.0, chemistry=PUNCHED, calculated=False)
        for a, b in zip(first, second, strict=True):
            for field in ("c", "rho", "m", "phi", "k", "head"):
                np.testing.assert_allclose(
                    a[field], b[field], atol=3.0e-6 if field == "rho" else 3.0e-8, rtol=0
                )

    def test_no_buy_never_enters_density_loop(self):
        with patch("mf6pqc.coupling.density_picard.solve_density", side_effect=AssertionError):
            rows, _ = calculate(steps=2, density=False)
        self.assertTrue(all("density_iterations" not in r["diag"] for r in rows))
        np.testing.assert_allclose(rows[-1]["head"], 1.0, atol=1e-11, rtol=0)
        self.assertLess(abs(rows[-1]["budget"]).max(), 1e-10)

    def test_failed_outer_iteration_cannot_commit(self):
        from mf6pqc.coupling import density_picard

        original = density_picard.solve_density

        def verify(sim, state, transport, trial):
            # MF6 exposes a tentative TDIS endpoint at prepare_time_step.
            # Only finalize_time_step and the logical clock commit it.
            prepared_time = sim.modflow_api.get_current_time()
            phi = sim.porosity.copy()
            k = state.current_k11.copy()
            m = sim.selected_output[sim.headings.index("Halite")].copy()
            old = np.array(transport.ptrs)
            head = transport.ptr("GWF_MODEL/X").copy()
            with (
                patch.object(sim.modflow_api, "finalize_time_step", side_effect=AssertionError),
                self.assertRaisesRegex(ConvergenceError, "density Picard"),
            ):
                original(sim, state, transport, trial)
            self.assertEqual(sim.modflow_api.get_current_time(), prepared_time)
            self.assertEqual(state.current_time, 0.0)
            self.assertEqual(state.logical_step, 0)
            np.testing.assert_array_equal(head, transport.ptr("GWF_MODEL/X"))
            np.testing.assert_array_equal(old, np.array(transport.ptrs))
            np.testing.assert_array_equal(phi, sim.porosity)
            np.testing.assert_array_equal(k, state.current_k11)
            sim.phreeqc_rm.RunCells()
            result = sim.phreeqc_rm.GetSelectedOutput().reshape(-1, sim.nxyz)
            np.testing.assert_allclose(
                result[sim.headings.index("Halite")], m, rtol=0, atol=1.0e-14
            )
            raise ConvergenceError("verified rollback")

        with (
            patch.object(density_picard, "solve_density", verify),
            self.assertRaisesRegex(ConvergenceError, "verified rollback"),
        ):
            calculate(max_outer=1, steps=1)

    def test_tst_full_reaction_discrepancy_decreases_with_refinement(self):
        # Both use the original BASIC expressions; time integration differs.
        differences = []
        for steps in (1, 4):
            fast, _ = calculate(steps=steps, dt=0.2 / steps)
            native, _ = calculate(steps=steps, dt=0.2 / steps, mode="phreeqc")
            self.assertTrue(all(h["diag"]["kinetic_integrations"] > 0 for h in native))
            self.assertLess(max(abs(h["budget"]).max() for h in native), 1e-9)
            differences.append(abs(fast[-1]["m"] - native[-1]["m"]).max())
        self.assertLess(differences[1], 0.5 * differences[0])

    def test_linear_reactive_surface_uses_log_inventory(self):
        linear = CHEMISTRY.replace(
            'k * (1 - SR("Halite")^0.5)', 'k * (M/M0) * (1 - SR("Halite")^0.5)'
        )
        self.assertNotEqual(linear, CHEMISTRY)
        differences = []
        for n in (1, 4):
            fast, _ = calculate(chemistry=linear, steps=n, dt=0.1 / n)
            native, _ = calculate(chemistry=linear, steps=n, dt=0.1 / n, mode="phreeqc")
            self.assertEqual(fast[-1]["diag"]["variant"], "mass_action")
            self.assertLess(max(abs(row["budget"]).max() for row in fast), 1e-10)
            differences.append(np.max(abs(fast[-1]["m"] - native[-1]["m"])))
        self.assertLess(differences[1], differences[0] / 2)
