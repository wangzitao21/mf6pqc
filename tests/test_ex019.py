"""Checks for trial admissibility, the fixed-Courant solution and the salt column."""

import os
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from examples.ex019_Splitting_KineticDecay1D import run as ex
from mf6pqc.coupling.sia import _feasible_trial
from mf6pqc.exceptions import ConvergenceError


class MatchedAccuracyTests(unittest.TestCase):
    def test_flux_error_uses_whole_intervals_and_prevents_cancellation(self):
        t = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
        reference = {"reference_days": t, "reference_outflow_curve_m3": t}
        for m in ("SNIA", "Strang"):
            for grid in ("coarse", "fine"):
                reference[f"{m}_vol_{grid}"] = t
        trial = {"days": t[::2], "outflow_m3": np.array([0.0, 0.75, 2.0])}
        series, stats = ex.interval_flow(trial, reference)
        np.testing.assert_allclose(series["mean_q_bias_pct"], [-25.0, 25.0])
        np.testing.assert_allclose(series["flow_mid_days"], [0.5, 1.5])
        self.assertAlmostEqual(stats["mean_q_rmsre_pct"], 25.0)
        np.testing.assert_allclose(series["mean_q_m3_d"], [0.75, 1.25])

    def test_brine_cannot_switch_between_strang_half_steps(self):
        with self.assertRaisesRegex(ValueError, "complete coupling"):
            ex.run_salt("Strang", 0.5, duration=1.0, restore_at=0.25)

    def test_interpolation_and_discrete_budget_are_separate(self):
        # A tighter time step can be cheaper. Never assume monotone run time.
        rows = []
        for method in ex.SALT_METHODS:
            for dt, error, wall in ((0.125, 0.25, 2.0), (0.25, 1.0, 8.0), (0.5, 2.0, 4.0)):
                rows.append(
                    dict(
                        role="comparison",
                        method=method,
                        logical_dt_days=dt,
                        aqueous_nrmse_pct=error,
                        minerals_nrmse_pct=error,
                        wall_time_seconds=wall,
                        time_min_s=wall * 0.9,
                        time_max_s=wall * 1.1,
                        gwt_solves=100,
                    )
                )
        table = pd.DataFrame(rows)
        with (
            patch.object(ex, "SALT_DT", (0.5, 0.25, 0.125)),
            patch.object(ex, "ERROR_LEVELS", {"aqueous": (0.1, 0.5, 1.0, 2.0, 3.0)}),
        ):
            result = ex.equal_accuracy(table)
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                ex.equal_accuracy(table.iloc[1:])
        self.assertEqual(set(result.target_pct), {0.5, 1.0, 2.0})
        self.assertEqual(len(result), 12)
        np.testing.assert_allclose(
            result.loc[result.target_pct == 0.5, "interpolated_seconds"], 4.0
        )
        np.testing.assert_allclose(
            result.loc[result.target_pct == 1.0, "interpolated_seconds"], 8.0
        )
        np.testing.assert_allclose(result.best_measured_seconds, 2.0)
        np.testing.assert_allclose(result.measured_dt_days, 0.125)


class SourceBacktrackingTests(unittest.TestCase):
    def setUp(self):
        self.sim = SimpleNamespace(sia_rate_evaluator=lambda *args: None)
        # Three cells, two positive component totals, one signed charge.
        self.s = SimpleNamespace(
            source_rates=np.array([-2.0, -8.0, -1.0, 2.0, 8.0, 1.0, -2.0, -1.0, -3.0]),
            feasible_rates=np.zeros(9),
            nonnegative_slices=(slice(0, 6),),
            mobile_water_volume=np.ones(3),
            cutbacks=0,
        )

    def test_reject_local_sink_without_clipping_or_rescaling_upstream(self):
        s = self.s
        trial = np.ones(9)
        trial[1] = -0.001
        trial[8] = -2.0
        raw = trial.copy()
        original = s.source_rates.copy().reshape(3, 3)
        self.assertFalse(_feasible_trial(self.sim, s, trial))
        np.testing.assert_array_equal(s.source_rates.reshape(3, 3), original * [1.0, 0.5, 1.0])
        np.testing.assert_array_equal(trial, raw)
        np.testing.assert_array_equal(s.feasible_rates, np.zeros(9))
        trial[1] = 1.0e-11
        self.assertTrue(_feasible_trial(self.sim, s, trial))
        self.assertEqual(s.cutbacks, 1)
        np.testing.assert_array_equal(s.feasible_rates, s.source_rates)

    def test_infeasible_base_and_retry_limit_are_still_errors(self):
        trial = -np.ones(9)
        self.s.cutbacks = 40
        with self.assertRaises(ConvergenceError):
            _feasible_trial(self.sim, self.s, trial)
        self.s.cutbacks = 0
        self.s.source_rates.fill(0)
        with self.assertRaises(ConvergenceError):
            _feasible_trial(self.sim, self.s, trial)

    def test_nonlocal_deficit_retains_global_backtracking(self):
        trial = np.ones(9)
        trial[3] = -0.1  # positive source here
        before = self.s.source_rates.copy()
        self.assertFalse(_feasible_trial(self.sim, self.s, trial))
        np.testing.assert_array_equal(self.s.source_rates, 0.5 * before)


@unittest.skipUnless(
    os.getenv("MF6PQC_NATIVE_TESTS") == "1" and ex.MODFLOW_LIBRARY.exists(),
    "Requires the native MF6 and PhreeqcRM libraries",
)
class ColumnTests(unittest.TestCase):
    def test_switch_preserves_the_salt_budget(self):
        for label in ex.METHODS:
            with self.subTest(method=label):
                with patch.object(ex, "PULSE_DAYS", 0.5), patch.object(ex, "PULSE_END", 1.0):
                    result, stats = ex.run_pulse(label, 0.25)
                self.assertLess(stats["max_relative_element_error"], 1e-8)
                np.testing.assert_allclose(result["days"], np.arange(5) / 4)
                self.assertGreater(result["aqueous"][-1, 2, 0], result["aqueous"][2, 2, 0])

    def test_switch_only_anderson_mixing(self):
        with patch(
            "mf6pqc.coupling.sia_mass_action._Mixing.advance",
            side_effect=AssertionError("unaccelerated SIA called Anderson mixing"),
        ):
            baseline, plain = ex.run_salt(
                "SIA", 0.25, kinetics="mass_action", accelerate=False, duration=1.0
            )
        fast, mixed = ex.run_salt(
            "SIA", 0.25, kinetics="mass_action", accelerate=True, duration=1.0
        )
        for stats in (plain, mixed):
            self.assertEqual(stats["sia_variant"], "mass_action")
            self.assertEqual(stats["full_phreeqc_reaction_steps"], 0)
        self.assertEqual(plain["gwt_solves"], mixed["gwt_solves"])
        self.assertNotEqual(plain["total_sia_iterations"], mixed["total_sia_iterations"])
        for field in ("aqueous", "minerals", "discharge"):
            np.testing.assert_allclose(baseline[field], fast[field], rtol=1e-6, atol=1e-8)

    def test_courant_one_matches_discrete_solution(self):
        # At grid Peclet 2 the central scheme reduces to the upwind stencil.
        # The steady implicit decay solution at node i is (1 + k*dx/v)^(-i).
        counts = []
        for method in ("SIA", "SIA_accel"):
            profile, meta = ex.run_method(method, 1.0)
            self.assertEqual(meta["accelerate"], method == "SIA_accel")
            self.assertEqual(meta["sia_variant"], "instantaneous")
            self.assertEqual(meta["logical_steps"], 125)
            self.assertEqual(meta["gwf_solves"], 125)
            self.assertAlmostEqual(meta["logical_dt_years"], 0.004)
            self.assertGreater(meta["source_cutbacks"], 0)
            self.assertGreaterEqual(profile.min(), 0.0)
            np.testing.assert_allclose(profile, 1.4 ** -np.arange(1.0, 16.0), atol=3.0e-8, rtol=0.0)
            self.assertEqual(meta["gwt_solves"], 4 * meta["transport_solves"])
            self.assertEqual(
                meta["transport_solves"], meta["reaction_evaluations"] + meta["source_cutbacks"]
            )
            counts.append(meta["transport_solves"])
        self.assertLess(counts[1], counts[0])

    def test_full_salt_step_and_native_counter(self):
        for method, cost in (("SNIA", 6), ("Strang", 12), ("SIA", 9)):
            with self.subTest(method=method):
                h, row = ex.run_salt(method, 0.25, duration=1.0)
                self.assertEqual(row["gwt_solves"], 4 * cost)
                np.testing.assert_allclose(h["days"], np.arange(5) * 0.25)
                self.assertLess(row["max_relative_element_error"], 1e-8)
                self.assertGreater(h["discharge"][-1], h["discharge"][0])
                dm = h["minerals"][0] - h["minerals"]
                expected = ex.SALT_PHI + np.array(list(ex.VOLUMES.values())) @ dm
                np.testing.assert_allclose(h["porosity"], expected, atol=1e-12, rtol=0.0)
                if method == "SIA":
                    self.assertEqual(row["sia_variant"], "mass_action")
                    self.assertEqual(row["full_phreeqc_reaction_steps"], 0)

    def test_salt_export_includes_controls_and_independent_refinements(self):
        # Exercise the real orchestration on a short horizon, including the
        # keyword-only native integration switch, without touching the paper run.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ex, "OUTPUT_DIR", Path(tmp)),
            patch.object(ex, "REPEATS", 1),
            patch.object(ex, "SALT_DT", (0.25,)),
            patch.object(ex, "REFERENCE_DT", (0.25, 0.125, 0.0625)),
            patch.object(ex, "run_salt", partial(ex.run_salt, duration=0.5)),
        ):
            ex.run_benchmarks(decay=False)
            table = pd.read_csv(Path(tmp) / "salt_column_metrics.csv")
            self.assertEqual(
                table["role"].value_counts().to_dict(),
                {
                    "comparison": 4,
                    "native_kinetics": 1,
                    "fixed_properties": 1,
                    "reference_grid": 6,
                },
            )
            compared = table.loc[table.role == "comparison"].set_index("method")
            self.assertEqual(set(compared.index), set(ex.SALT_METHODS))
            self.assertFalse(compared.loc["SIA", "accelerate"])
            self.assertTrue(compared.loc["SIA_accel", "accelerate"])
            self.assertEqual(compared.loc["SIA", "sia_variant"], "mass_action")
            self.assertEqual(compared.loc["SIA_accel", "sia_variant"], "mass_action")
            np.testing.assert_allclose(compared.cfl, 0.75 * 0.25 / 0.4)
            for label in ex.SALT_METHODS:
                ratio = 0.5 if label == "Strang" else 1.0
                self.assertAlmostEqual(
                    compared.loc[label, "transport_cfl"], compared.loc[label, "cfl"] * ratio
                )
            for field in ("aqueous_nrmse_pct", "minerals_nrmse_pct", "discharge_error_pct"):
                self.assertAlmostEqual(
                    compared.loc["SIA", field], compared.loc["SIA_accel", field], delta=1e-4
                )
            check = ex.run_courant_check()
            self.assertEqual(len(check), 8)
            self.assertEqual(check.source.eq("additional_run").sum(), 1)
            for basis, block in check.groupby("matched_interval"):
                np.testing.assert_allclose(block.matched_cr0, block[basis + "_cr0"])
                strang = block.loc[block.method == "Strang"].iloc[0]
                self.assertEqual(strang.coupling_days, 2 * strang.transport_days)
                self.assertEqual(strang.coupling_days, 0.5 if basis == "transport" else 0.25)
            native = table.loc[table.role == "native_kinetics"].iloc[0]
            self.assertEqual(native.sia_variant, "phreeqc")
            self.assertGreater(native.full_phreeqc_reaction_steps, 0)
            with np.load(Path(tmp) / "salt_column_data.npz", allow_pickle=False) as data:
                np.testing.assert_allclose(data["reference_days"], [0.0, 0.25, 0.5])
                self.assertAlmostEqual(
                    data["reference_discharge_curve"][-1], float(data["reference_discharge"])
                )
                np.testing.assert_allclose(data["fixed_discharge"], 0.1875)
                self.assertAlmostEqual(
                    data["reference_outflow_curve_m3"][-1], float(data["reference_outflow_m3"])
                )
                for method in ex.SALT_METHODS:
                    prefix = method + "_0p25_"
                    vol = data[prefix + "outflow_m3"]
                    np.testing.assert_allclose(data[prefix + "mean_q_m3_d"], np.diff(vol) / 0.25)
                    relative = 100 * (
                        np.diff(vol) / np.diff(data["reference_outflow_curve_m3"]) - 1
                    )
                    self.assertAlmostEqual(
                        ex.rms(relative), compared.loc[method, "mean_q_rmsre_pct"]
                    )
                np.testing.assert_allclose(
                    data["reference_aqueous"],
                    (data["SNIA_extrap_1_aqueous"] + data["Strang_extrap_1_aqueous"]) / 2,
                )
