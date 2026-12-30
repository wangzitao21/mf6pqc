"""Storage laws and API contracts without loading any native libraries."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mf6pqc import BackendPaths, FeedbackOptions, PorosityStorageUpdater, SimulationConfig
from mf6pqc.exceptions import ConfigurationError, PropertyUpdateError
from mf6pqc.output_processing import save_results
from mf6pqc.results import ResultHistory
from mf6pqc.storage import StorageFeedback, apply_storage, prepare_storage, update_storage


class StorageApi:
    def __init__(self):
        self.values = {
            "FLOW/IDSOLN": np.array([3]),
            "TDIS/KPER": np.array([1]),
            "TDIS/KSTP": np.array([1]),
        }
        for key, a in {
            "INUNIT": [42],
            "INTVS": [0],
            "INTEGRATECHANGES": [0],
            "ISTOR_COEF": [0],
            "SS": [1e-5, 2e-5, 3e-5],
            "SY": [0.1, 0.2, 0.0],
            "OLDSS": [0.0, 0.0, 0.0],
            "OLDSY": [0.0, 0.0, 0.0],
            "ICONVERT": [1, 1, 0],
        }.items():
            self.values["FLOW/STO/" + key] = np.array(a)

    def get_var_address(self, item, model, package=None):
        return "/".join(x for x in (model, package, item) if x).upper()

    def get_input_var_names(self):
        return tuple(self.values)

    def get_value_ptr(self, name):
        return self.values[name]


def case():
    return SimpleNamespace(
        modflow_api=StorageApi(),
        flow_model_name="FLOW",
        nxyz=3,
        update_specific_storage=True,
        update_specific_yield=True,
        porosity=np.array([0.2, 0.4, 0.3]),
        porosity_update_mask=np.array([True, False, True]),
        cell_thick=np.array([2.0, 4.0, 8.0]),
        history=ResultHistory(),
        storage_updater=PorosityStorageUpdater(ss_slope=[4e-6, 5e-6, 6e-6]),
    )


class StorageTests(unittest.TestCase):
    def test_disabled_is_a_noop_without_a_storage_package(self):
        sim = SimpleNamespace(update_specific_storage=False, update_specific_yield=False)
        prepare_storage(sim)
        update_storage(sim, None)
        apply_storage(sim, 1)
        self.assertFalse(hasattr(sim, "storage_feedback"))
        self.assertEqual(dict(ResultHistory().storage_fields()), {})

    def test_options_and_legacy_round_trip(self):
        cfg = SimulationConfig("test", 3, BackendPaths(None, None, None, None, None))
        self.assertFalse(cfg.validated().feedback.update_specific_storage)
        self.assertFalse(cfg.validated().feedback.update_specific_yield)
        cfg.feedback = FeedbackOptions(update_specific_storage=True)
        with self.assertRaisesRegex(ConfigurationError, "update_porosity"):
            cfg.validated()
        cfg.feedback.update_porosity_and_k = True
        with self.assertRaisesRegex(ConfigurationError, "ss_slope"):
            cfg.validated()
        cfg.feedback.update_specific_storage = False
        cfg.feedback.update_specific_yield = True
        feedback = SimulationConfig.from_legacy(cfg.to_legacy_kwargs()).validated().feedback
        self.assertTrue(feedback.update_specific_yield)
        self.assertIsInstance(feedback.storage_updater, PorosityStorageUpdater)

    def test_no_drift_masks_and_old_values_across_repeated_solves(self):
        sim = case()
        v = sim.modflow_api.values
        prepare_storage(sim)
        self.assertEqual(v["FLOW/STO/INTEGRATECHANGES"][0], 1)
        apply_storage(sim, 3)
        update_storage(sim, np.array([0.25, 0.3, 0.2]))
        initial = np.array([1e-5, 2e-5, 3e-5])
        new = np.array([1.02e-5, 2e-5, 2.94e-5])
        np.testing.assert_array_equal(v["FLOW/STO/SS"], initial)
        v["TDIS/KSTP"][0] = 2
        apply_storage(sim, 1)
        np.testing.assert_array_equal(v["FLOW/STO/SS"], initial)
        apply_storage(sim, 3)
        np.testing.assert_allclose(v["FLOW/STO/SS"], new)
        np.testing.assert_allclose(v["FLOW/STO/SY"], [0.125, 0.2, 0.0])
        v["FLOW/STO/OLDSS"][:] = new
        apply_storage(sim, 3)
        np.testing.assert_allclose(v["FLOW/STO/OLDSS"], initial)
        self.assertEqual(v["FLOW/STO/OLDSY"][0], 0.1)
        update_storage(sim, sim.porosity)
        v["TDIS/KPER"][0] = 2
        v["TDIS/KSTP"][0] = 1
        apply_storage(sim, 3)
        np.testing.assert_allclose(v["FLOW/STO/OLDSS"], new)
        np.testing.assert_array_equal(v["FLOW/STO/SS"], initial)

    def test_a_custom_law_gets_specific_storage_even_in_coefficient_mode(self):
        sim = case()
        v = sim.modflow_api.values
        v["FLOW/STO/ISTOR_COEF"][0] = 1
        sim.storage_updater = lambda phi0, phi, ss, sy: (ss + 1.0e-6, sy)
        prepare_storage(sim)
        np.testing.assert_allclose(sim.history.results_ss[0], [5e-6, 5e-6, 3.75e-6])
        update_storage(sim, np.array([0.25, 0.4, 0.2]))
        apply_storage(sim, 3)
        np.testing.assert_allclose(v["FLOW/STO/SS"], [1.2e-5, 2e-5, 3.8e-5])

    def test_invalid_input_does_not_silently_disable_integration(self):
        for field, value in [("INTVS", 17), ("INUNIT", 0), ("ICONVERT", 0)]:
            sim = case()
            v = sim.modflow_api.values
            v["FLOW/STO/" + field][:] = value
            with self.assertRaises(ConfigurationError):
                prepare_storage(sim)
            self.assertEqual(v["FLOW/STO/INTEGRATECHANGES"][0], 0)
        sim = case()
        del sim.modflow_api.values["FLOW/STO/INTEGRATECHANGES"]
        with self.assertRaisesRegex(ConfigurationError, "INTEGRATECHANGES"):
            prepare_storage(sim)

    def test_bad_law_cannot_partially_commit_or_mutate_native_arrays(self):
        for bad in (-0.1, np.nan, 0.4, np.inf):
            sim = case()

            def law(phi0, phi, ss, sy, bad=bad):
                phi[:] = 0.9
                ss[:] = 0.2
                return ss, bad

            sim.storage_updater = law
            storage = StorageFeedback(sim)
            with self.assertRaises(PropertyUpdateError):
                storage.update(sim.porosity)
            np.testing.assert_array_equal(sim.porosity, [0.2, 0.4, 0.3])
            np.testing.assert_array_equal(storage.target["ss"], [1e-5, 2e-5, 3e-5])
            np.testing.assert_array_equal(sim.modflow_api.values["FLOW/STO/SS"], storage.ss0)

    def test_result_arrays_serialize_on_saved_time_axis(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("mf6pqc.output_processing._atomic_write_text"),
        ):
            series = np.array([[0.2, 0.1], [0.22, 0.11]])
            save_results(
                tmp,
                "test",
                ["Ca"],
                np.ones((2, 1, 2)),
                np.ones((2, 2)) * 0.4,
                np.ones((2, 2)),
                [],
                True,
                False,
                result_times=[0.0, 1.0],
                storage_results={"sy": series, "sy_used": series[[0, 0]]},
            )
            np.testing.assert_array_equal(np.load(Path(tmp) / "results_sy.npy"), series)
            np.testing.assert_array_equal(
                np.load(Path(tmp) / "results_sy_used.npy"), series[[0, 0]]
            )
            self.assertFalse((Path(tmp) / "results_ss.npy").exists())
