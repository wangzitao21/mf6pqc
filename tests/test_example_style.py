"""Shared executable-example contracts, independent of individual benchmarks."""

import ast
import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.example_utils import modflow_paths
from examples.plot_utils import saved_frame
from scripts.check_examples import (
    EXAMPLES,
    REQUIRED_FILES,
    check_imports,
    check_syntax,
    discover_cases,
)


class ExampleTests(unittest.TestCase):
    def test_all_cases_have_valid_sources_and_safe_imports(self):
        cases = discover_cases()
        self.assertEqual(
            {p.name for p in EXAMPLES.glob("*.py")}, {"example_utils.py", "plot_utils.py"}
        )
        for case in cases:
            with self.subTest(case=case.name):
                check_syntax(case)
                source = ast.parse((case / "run.py").read_text(encoding="utf-8"))
                main = next(
                    n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "main"
                )
                self.assertFalse(main.args.args or main.args.kwonlyargs)
                imports = {
                    a.name for n in ast.walk(source) if isinstance(n, ast.Import) for a in n.names
                }
                self.assertFalse(imports & {"argparse", "subprocess"})
                plot = ast.parse((case / "plot.py").read_text(encoding="utf-8"))
                self.assertTrue(
                    any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in plot.body)
                )
                for node in ast.walk(plot):
                    if isinstance(node, ast.ImportFrom):
                        self.assertNotEqual((node.module or "").split(".")[0], "IPython")
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        self.assertNotIn(node.func.attr, {"run_simulation", "run", "show"})
        check_imports(cases)

    def test_modflow_path_overrides(self):
        folder = EXAMPLES / "test-bin"
        explicit = EXAMPLES / "separate"
        with patch.dict(os.environ, {"MF6PQC_BIN": str(folder)}, clear=True):
            library, executable = modflow_paths()
            self.assertEqual(library.parent, folder)
            self.assertEqual(Path(executable).parent, folder)
            os.environ["MF6PQC_LIBMF6"] = str(explicit / library.name)
            os.environ["MF6PQC_MF6_EXE"] = str(explicit / Path(executable).name)
            self.assertEqual(
                modflow_paths(), (explicit / library.name, str(explicit / Path(executable).name))
            )

    def test_salt_column_inputs(self):
        from examples.ex019_Splitting_KineticDecay1D import run as columns
        from examples.ex020_Brine_Feedback2D import run as brine

        self.assertEqual(columns.PITZER_DB, brine.INPUT_DIR / "database.dat")
        self.assertTrue(columns.PITZER_DB.is_file())
        self.assertTrue((columns.INPUT_DIR / "salt_column.pqi").is_file())

    def test_plot_requires_saved_output(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "output"
            for case in discover_cases():
                with self.subTest(case=case.name):
                    plot = importlib.import_module(f"examples.{case.name}.plot")
                    with (
                        patch.object(plot, "OUTPUT_DIR", missing),
                        self.assertRaisesRegex(FileNotFoundError, "run.py"),
                    ):
                        plot.main()
            self.assertFalse(missing.exists())

    def test_plot_tracks_simulation_results_and_keeps_reference_independent(self):
        from examples.ex003_PHT3D_03 import plot

        # Synthetic output with the same fields and time axis as the PHT3D comparison.
        headings = [
            "pH",
            "pe",
            "Calcite",
            "Ca",
            "C(4)",
            "Siderite",
            "Fe(2)",
            "Fe(3)",
            "Gibbsite",
            "Al",
            "S(6)",
            "Gypsum",
        ]
        reference = np.load(plot.INPUT_DIR / "PHT3D_03_results.npy", allow_pickle=False)
        times = np.r_[0.0, reference["time_days"]]
        values = np.zeros((times.size, len(headings), reference["x_m"].size))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "results_headings.txt").write_text("\n".join(headings), encoding="utf-8")
            np.save(output / "results_times.npy", times)
            with (
                patch.object(plot, "OUTPUT_DIR", output),
                patch.object(plot, "save_paper_png") as save,
            ):
                for ph in (6.75, 7.25):
                    values[1:, headings.index("pH")] = ph
                    np.save(output / "results.npy", values)
                    plot.main()
                    filename, _, data = save.call_args.args
                    self.assertEqual(filename, output / "ex003.png")
                    np.testing.assert_allclose(data["pH_MF6PQC"], ph)
                    np.testing.assert_array_equal(data["pH_reference"], reference["ph"])
                self.assertEqual(save.call_count, 2)

    def test_saved_frame_rejects_missing_or_ambiguous_times(self):
        self.assertEqual(saved_frame([0, 5, 10.00000001], 10), 2)
        for times in ([0, 5, 11], [0, 10, 10]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                saved_frame(times, 10)

    def test_comparison_paths_do_not_redirect_the_base_case(self):
        from scripts.compare_power_law import case, comparison_paths

        defaults = case.CASE_DIR, case.WORKSPACE, case.OUTPUT_DIR
        label = "PL3_S11"
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            staged = comparison_paths(temp, label)
            self.assertEqual(
                staged.database.read_bytes(), (case.INPUT_DIR / "database.dat").read_bytes()
            )
            self.assertEqual(
                staged.chemistry_input.read_bytes(), (case.INPUT_DIR / "input.pqi").read_bytes()
            )
            self.assertEqual(staged.workspace, temp / "flow" / label)
            self.assertEqual(staged.output_directory, temp / "chem" / label)
            with patch.object(case.MF6PQC, "from_config") as factory:
                kwargs = dict(
                    nxyz=1, nthreads=1, scenario="S11", label=label, chemistry=case.CHEMISTRY
                )
                case.create_simulator(**kwargs, paths=staged)
                self.assertIs(factory.call_args.args[0].paths, staged)
                case.create_simulator(**kwargs)
                base = factory.call_args.args[0].paths
                self.assertEqual(base.workspace, case.WORKSPACE / label)
                self.assertEqual(base.output_directory, case.OUTPUT_DIR / label)
        self.assertEqual((case.CASE_DIR, case.WORKSPACE, case.OUTPUT_DIR), defaults)

    def test_missing_or_extra_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root / "ex001_Test"
            (case / "input_data").mkdir(parents=True)
            for name in REQUIRED_FILES:
                (case / name).touch()
            self.assertEqual(discover_cases(root), [case])
            (case / "helper.py").touch()
            with self.assertRaisesRegex(AssertionError, "unexpected"):
                discover_cases(root)
            (case / "helper.py").unlink()
            (case / "run.py").unlink()
            with self.assertRaisesRegex(AssertionError, "missing"):
                discover_cases(root)
