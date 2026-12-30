"""Regression checks for the two SIA chemistry paths and their common invariants."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mf6pqc import MF6PQC, BackendPaths, CellFields, SIAOptions, SimulationConfig
from mf6pqc.coupling.mineral_input import _read_laws
from mf6pqc.coupling.sia import (
    _feasible_trial,
    _map_sources,
    apply_sia_sources,
    run_picard_iteration,
    sia_time_step,
)
from mf6pqc.exceptions import ConfigurationError, ConvergenceError
from mf6pqc.utils import get_gwt_model_name
from tests.test_implicit_native import INPUT, LIBRARY, ROOT, build_closed_model
from tests.test_porosity_handoff import make_case, packed_concentrations


class SourceTests(unittest.TestCase):
    def test_negative_transport_not_replaced_before_source_correction(self):
        sim, s, _ = make_case(feedback=False)
        s.picard_iteration = 2
        s.current_dt = 1.0
        s.source_rates[0] = -1.0e-4 * s.mobile_water_volume[0]
        s.previous_iteration_concentrations[0] = -6e-8
        sim.phreeqc_rm.StateSave(1)

        def transport(sim, s):
            s.concentration_variables["Tracer"]["ptr"][0] = -6.0e-8

        def reaction(sim, base, out, t, dt):
            out[:] = base
            out[0] = 1.0e-12

        with (
            patch("mf6pqc.coupling.sia.solve_modflow_picard", transport),
            patch("mf6pqc.coupling.sia.run_reaction_step", reaction),
        ):
            self.assertFalse(run_picard_iteration(sim, s, 0.0, 1.0))
        self.assertEqual(s.transported[0], -6.0e-8)
        self.assertAlmostEqual(s.reaction_input[0], 1.0e-4 - 6.0e-8, places=18)
        self.assertGreater(s.coupling_difference[0], 6.0e-8)

    def test_infeasible_source_is_backtracked_without_changing_input(self):
        sim, s, _ = make_case(feedback=False)
        s.feasible_rates = np.zeros_like(s.source_rates)
        s.cutbacks = 0
        s.source_rates[0] = 1.0
        s.reaction_input[0] = -1.0
        self.assertFalse(_feasible_trial(sim, s, s.reaction_input))
        self.assertEqual(s.reaction_input[0], -1.0)
        self.assertEqual(s.source_rates[0], 0.5)

    def test_nonconvergence_never_commits_or_leaves_a_trial_state(self):
        sim, s, initial = make_case(feedback=False)
        sim.sia_max_iterations = 1
        sim.sia_fail_on_nonconvergence = False
        before = sim.phreeqc_rm.moles.copy()
        with self.assertRaises(ConvergenceError):
            sia_time_step(sim, s)
        self.assertEqual(sim.modflow_api.current_time, 0.0)
        np.testing.assert_array_equal(sim.phreeqc_rm.moles, before)
        self.assertFalse(sim.phreeqc_rm.states)
        np.testing.assert_array_equal(packed_concentrations(s), initial.ravel())
        self.assertEqual(len(sim.sia_convergence_failures), 1)

    def test_src_order_and_duplicated_cells(self):
        sim, s, _ = make_case(feedback=False)
        for info in s.source_variables.values():
            info.update(NODELIST=np.array([3, 1, 2]), NBOUND=np.array([3]), IBOUND=np.ones(3))
        _map_sources(s)
        s.source_rates[:3] = [4.0, -1.0, 9.0]
        apply_sia_sources(sim, s)
        info = s.source_variables["Tracer"]
        np.testing.assert_array_equal(info["ptr"], [9.0, 4.0, -1.0])
        info["NODELIST"][:] = [1, 1, 3]
        with self.assertRaises(ConfigurationError):
            _map_sources(s)

    def test_input_load_is_not_a_chemical_transfer(self):
        sim, s, _ = make_case(feedback=False)
        for info in s.source_variables.values():
            info.update(NODELIST=np.array([2, 3, 1]), NBOUND=np.array([3]), IBOUND=np.ones(3))
        ptr = s.source_variables["Tracer"]["ptr"]
        ptr[:] = [1.0, 4.0, -3.0]
        _map_sources(s)
        s.source_rates[:3] = [5.0, 3.0, 7.0]
        for _ in range(3):
            apply_sia_sources(sim, s)
            np.testing.assert_array_equal(ptr, [4.0, 11.0, 2.0])
        np.testing.assert_array_equal(s.source_rates[:3], [5.0, 3.0, 7.0])

    def test_reservoir_transfer_includes_chemistry_and_changed_volume(self):
        sim, s, initial = make_case()
        for info in s.source_variables.values():
            info.update(NODELIST=np.arange(1, 4), NBOUND=np.array([3]), IBOUND=np.array([-1, 1, 1]))
        original = sim.phreeqc_rm.RunCells

        def react():
            original()
            sim.phreeqc_rm.moles[0, 0] -= 0.01

        sim.phreeqc_rm.RunCells = react
        before = s.mobile_water_volume[0]
        sia_time_step(sim, s)
        self.assertAlmostEqual(packed_concentrations(s)[0], initial[0, 0])
        expected = 0.01 * s.bulk_cell_volume[0] + initial[0, 0] * (
            s.mobile_water_volume[0] - before
        )
        self.assertAlmostEqual(s.reservoir_transfer[0], expected)
        self.assertEqual(s.source_rates[0], 0.0)

    def test_whole_rate_definition_is_required(self):
        text = (INPUT / "input.pqi").read_text()
        parsed = _read_laws(text)
        self.assertAlmostEqual(parsed["Calcite"][0], 2 / 3)
        self.assertEqual(parsed["Gypsum"][0], 0.0)
        for change in (
            "50 SAVE 0",
            "45 IF M > 0 THEN moles = 2 * moles\n50 SAVE moles",
            "50 SAVE moles * 0.99",
        ):
            with self.assertRaises(ValueError):
                _read_laws(text.replace("50 SAVE moles", change))
        with self.assertRaises(ValueError):
            _read_laws(text.replace("-m0", "-formula CaCO3\n    -m0"))

    def test_tst_equivalent_programs_and_stateful_fallback(self):
        from mf6pqc.coupling.tst import parse_program

        text = (INPUT / "input.pqi").read_text()
        self.assertEqual(_read_laws(text.replace("SAVE moles", "SAVE moles * 1")), _read_laws(text))
        law = parse_program(
            "Mineral",
            [
                'rate = PARM(1) + PARM(2)*ACT("H+")^0.5',
                "area = (M/M0)^(2/3)",
                'affinity = 1 - 10^(SI("Mineral")/2)',
                "SAVE rate * area * affinity * TIME",
            ],
            1.0,
            [1.0e-7, 2.0e-6],
        )
        self.assertAlmostEqual(law.power, 2 / 3)
        self.assertAlmostEqual(law.affinity_power, 0.5)
        self.assertIn('ACT("H+")', law.expression)
        for line in (
            'SAVE KIN("X")*(1-SR("Mineral"))*TIME',
            'SAVE GET(3)*(1-SR("Mineral"))*TIME',
            'SAVE (1-SR("Other"))*TIME',
            'SAVE (1-SR("Mineral"))*TIME*TIME',
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_program("Mineral", [line], 1.0, [])

    def test_null_potential_direction_does_not_drop_a_balance(self):
        from mf6pqc.coupling.sia_mass_action import _capacity_step

        matrix = np.array([[[1.0, 1.0], [1.0, 1.0]], [[2.0, 0.0], [0.0, 1.0]]])
        residual = np.array([[1.0, 1.0], [2.0, 3.0]])
        step = _capacity_step(matrix, residual)
        np.testing.assert_allclose((matrix @ step[..., None])[..., 0], -residual, rtol=1e-13)


@unittest.skipUnless(
    os.getenv("MF6PQC_NATIVE_TESTS") == "1" and LIBRARY.exists(),
    "Set MF6PQC_NATIVE_TESTS=1 for real MF6 and PHREEQC",
)
class NativeSIATests(unittest.TestCase):
    def simulate(
        self,
        source=INPUT,
        *,
        phase="kinetics",
        mode="auto",
        custom=False,
        accel=True,
        steps=4,
        dt=0.01,
        method="SIA",
        alter_transport=None,
    ):
        # Small 2x2x3 closed system, unequal chemical states and reversed SRC records.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = shutil.copyfile(source / "database.dat", root / "database.dat")
            pqi = root / "input.pqi"
            text = (source / "input.pqi").read_text()
            if custom:
                self.assertIn("50 SAVE moles", text)
                text = text.replace("50 SAVE moles", "50 SAVE 0")
            pqi.write_text(text)
            cfg = SimulationConfig(
                "verify",
                12,
                BackendPaths(db, pqi, LIBRARY, root / "model", root / "out"),
                fields=CellFields(porosity=0.35),
                nthreads=2,
                sia=SIAOptions(kinetics=mode, maximum_iterations=200, accelerate=accel),
            )
            with MF6PQC.from_config(cfg) as sim:
                init = sim.setup({"solution": [0, 0, 1] * 4, phase: 1})
                build_closed_model(cfg.paths.workspace, sim.components, init, steps, steps * dt)
                if alter_transport:
                    dsp = root / "model" / (get_gwt_model_name(alter_transport) + ".dsp")
                    raw = dsp.read_text()
                    replaced = raw.replace("3.0000000000000001E-03", "5.0000000000000001E-03")
                    if raw == replaced:
                        import re

                        replaced = re.sub(r"(?i)(diffc\s+constant\s+)\S+", r"\g<1>0.005", raw)
                    self.assertNotEqual(raw, replaced)
                    dsp.write_text(replaced)
                with patch("mf6pqc.coupling.implicit.run_implicit", side_effect=AssertionError):
                    sim.run(method)
                self.assertFalse(sim.modflow_convergence_failures)
                self.assertFalse(sim.sia_convergence_failures)
                end = np.array(
                    [
                        sim.modflow_api.get_value_ptr(get_gwt_model_name(c).upper() + "/X")
                        for c in sim.components
                    ]
                )
                return sim, init.reshape(end.shape), end

    def test_three_dimensional_closed_system(self):
        sim, c0, c = self.simulate()
        self.assertTrue(all(d["variant"] == "mass_action" for d in sim.sia_diagnostics))
        self.assertTrue(all(d["kinetic_integrations"] == 0 for d in sim.sia_diagnostics))
        rows = [sim.headings.index(name) for name in ("Calcite", "Gypsum")]
        dm = sim.results[-1, rows] - sim.results[0, rows]
        for ion, stoich in {"Ca": [1, 1], "C": [1, 0], "S": [0, 1], "Na": [0, 0]}.items():
            i = sim.components.index(ion)
            self.assertLess(abs((0.35 * (c[i] - c0[i]) + np.array(stoich) @ dm).sum()), 1e-10)
        native, _, native_c = self.simulate(mode="phreeqc")
        self.assertTrue(all(d["variant"] == "phreeqc" for d in native.sia_diagnostics))
        # Endpoint mineral kinetics and native time integration use different
        # time discretisations. Compare the same duration on a refined grid.
        coarse = abs(sim.results[-1, rows] - native.results[-1, rows]).max()
        fine, _, fc = self.simulate(steps=128, dt=0.04 / 128)
        reference, _, rc = self.simulate(mode="phreeqc", steps=128, dt=0.04 / 128)
        self.assertLess(abs(fine.results[-1, rows] - reference.results[-1, rows]).max(), coarse / 8)
        self.assertLess(abs(fc - rc).max(), abs(c - native_c).max() / 8)
        np.testing.assert_allclose(
            fine.results[-1, rows], reference.results[-1, rows], rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(fc, rc, rtol=0, atol=1e-7)

    def test_altered_basic_keeps_user_reaction(self):
        sim, _, _ = self.simulate(custom=True)
        self.assertTrue(all(d["kinetic_integrations"] > 0 for d in sim.sia_diagnostics))
        for name in ("Calcite", "Gypsum"):
            i = sim.headings.index(name)
            np.testing.assert_array_equal(sim.results[0, i], sim.results[-1, i])

    def test_different_operators_remain_accelerated(self):
        _, _, common = self.simulate(steps=2)
        for component in ("H", "O", "C", "Ca", "Na", "S", "Charge"):
            with self.subTest(component=component):
                sim, c0, c = self.simulate(alter_transport=component, steps=2)
                self.assertTrue(all(d["variant"] == "mass_action" for d in sim.sia_diagnostics))
                self.assertEqual(sim.coupling_diagnostics()["max_transport_groups"], 2)
                if component in ("C", "Ca", "S"):
                    self.assertGreater(np.max(abs(c - common)), 1.0e-10)
                rows = [sim.headings.index(name) for name in ("Calcite", "Gypsum")]
                dm = sim.results[-1, rows] - sim.results[0, rows]
                for ion, nu in {"Ca": [1, 1], "C": [1, 0], "S": [0, 1], "Na": [0, 0]}.items():
                    i = sim.components.index(ion)
                    self.assertLess(abs((0.35 * (c[i] - c0[i]) + np.array(nu) @ dm).sum()), 1.0e-10)

    def test_switch_methods_without_redefining_chemistry(self):
        for method in ("SNIA", "Strang", "SIA"):
            with self.subTest(method=method):
                halves = method == "Strang"
                sim, _, end = self.simulate(
                    method=method, steps=4 if halves else 2, dt=0.005 if halves else 0.01
                )
                self.assertEqual(sim.last_coupling_method, method)
                self.assertAlmostEqual(sim.result_times[-1], 0.02)
                self.assertTrue(np.isfinite(end).all())
                i = sim.headings.index("Calcite")
                self.assertGreater(abs(sim.results[-1, i] - sim.results[0, i]).max(), 0.0)

    def test_fixed_reservoir_and_native_integrator_retry(self):
        from examples.ex017_Xie2015_B4 import run as b4
        from mf6pqc import CouplingHooks

        class Complete(Exception):
            pass

        original = MF6PQC.run

        def native(sim, *args, **kwargs):
            sim.config.sia.kinetics = "phreeqc"
            sim.config.sia.maximum_iterations = 40
            return original(sim, *args, **kwargs)

        def accepted(sim, state):
            diag = sim.sia_diagnostics[-1]
            self.assertTrue(diag["converged"])
            self.assertEqual(diag["variant"], "phreeqc")
            self.assertGreater(diag["kinetic_integrations"], 0)
            self.assertEqual(sim.sia_atol, 1e-9)
            if diag["tightened_kinetic_tolerance"] is not None:
                self.assertLess(diag["tightened_kinetic_tolerance"], 1.0e-10)
            np.testing.assert_array_equal(sim.porosity[[0, -1]], b4.POROSITY)
            if state.logical_step == 3:
                raise Complete

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(MF6PQC, "run", native),
            self.assertRaises(Complete),
        ):
            b4.run_case(
                b4.MAXIMUM_STEP_YEARS,
                Path(tmp) / "model",
                Path(tmp) / "out",
                hooks=CouplingHooks(on_step=accepted),
                save_results=False,
            )

    def test_other_chemical_operators(self):
        for case, phase in [
            ("ex004_PHT3D_04", "exchange"),
            ("ex012_PHT3D_12", "surface"),
            ("ex003_PHT3D_03", "equilibrium_phases"),
        ]:
            with self.subTest(phase=phase):
                src = ROOT / "examples" / case / "input_data"
                sim, c0, c = self.simulate(src, phase=phase)
                plain, _, ref = self.simulate(src, phase=phase, accel=False)
                self.assertTrue(all(d["variant"] == "phreeqc" for d in sim.sia_diagnostics))
                self.assertGreater(np.max(abs(c0 - c)), 1e-9)
                np.testing.assert_allclose(c, ref, atol=5.0e-9, rtol=1.0e-6)
                self.assertLess(sum(sim.sia_iterations), sum(plain.sia_iterations))
