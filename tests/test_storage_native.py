"""Transient storage verification using real GWF/GWT + PhreeqcRM and a TVS replay."""

from __future__ import annotations

import os
import platform
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mf6pqc import (
    MF6PQC,
    BackendPaths,
    CellFields,
    CouplingHooks,
    FeedbackOptions,
    ImplicitOptions,
    KineticReaction,
    OutputOptions,
    PorosityStorageUpdater,
    SIAOptions,
    SimulationConfig,
)
from mf6pqc.utils import get_gwt_model_name

ROOT = Path(__file__).resolve().parents[1]
LIB = {"Windows": "libmf6.dll", "Darwin": "libmf6.dylib"}.get(platform.system(), "libmf6.so")
LIBRARY = Path(
    os.environ.get("MF6PQC_LIBMF6", Path(os.environ.get("MF6PQC_BIN", ROOT / "bin/mf6.8.0")) / LIB)
)
INPUT = ROOT / "examples/ex014_Xie2015_B1/input_data"
NC = 5
SS0 = 2e-5
SY0 = 0.2
PHI0 = 0.35
SLOPE = 4.4e-6
DT = 0.125
NSTEP = 6


def build(ws, convertible, *, components=(), initial=None, replay=None, dt=DT, steps=NSTEP):
    import flopy

    mf = flopy.mf6
    model = mf.MFSimulation(sim_name="storage", sim_ws=ws, verbosity_level=0)
    model.simulation_data.float_precision = 16
    model.simulation_data.float_characters = 24
    if replay is not None:
        periods = [(dt, 1, 1.0)] * steps
    else:
        periods = [(dt * 3, 3, 1.0), (dt * (steps - 3), steps - 3, 1.0)]
    mf.ModflowTdis(model, nper=len(periods), time_units="DAYS", perioddata=periods)
    m = mf.ModflowGwf(model, modelname="gwf_model", save_flows=True)
    grid = dict(nlay=1, nrow=1, ncol=NC, delr=1.0, delc=1.0, top=10.0, botm=0.0)

    def register(name):
        ims = mf.ModflowIms(
            model,
            filename=name + ".ims",
            outer_dvclose=1e-10,
            inner_dvclose=1e-12,
            outer_maximum=150,
            inner_maximum=100,
            rcloserecord=1e-9 if name == m.name else [1e-11, "relative_rclose"],
            linear_acceleration="CG" if name == m.name else "BICGSTAB",
        )
        model.register_ims_package(ims, [name])

    register(m.name)
    mf.ModflowGwfdis(m, **grid)
    h0 = 6.0 if convertible else 12.0
    mf.ModflowGwfic(m, strt=h0)
    npf = mf.ModflowGwfnpf(m, k=1.0, icelltype=int(convertible), save_flows=True)
    sto = mf.ModflowGwfsto(
        m,
        pname="STO",
        ss=SS0,
        sy=SY0 if convertible else 0.0,
        iconvert=int(convertible),
        transient={i: True for i in range(len(periods))},
        save_flows=True,
    )
    if replay is not None:
        tvs, tvk = {}, {}
        for k, (ss, sy, conductivity) in enumerate(replay):
            tvs[k] = [((0, 0, i), "SS", ss[i]) for i in range(NC)]
            if convertible:
                tvs[k] += [((0, 0, i), "SY", sy[i]) for i in range(NC)]
            tvk[k] = [((0, 0, i), "K", conductivity[i]) for i in range(NC)]
        mf.ModflowUtltvs(sto, perioddata=tvs, filename="flow.tvs")
        mf.ModflowUtltvk(npf, perioddata=tvk, filename="flow.tvk")
    chd = [
        ((0, 0, i), h0 + dh, *([] if not components else initial[:, i]))
        for i, dh in [(0, 0.1), (NC - 1, -0.1)]
    ]
    mf.ModflowGwfchd(
        m, pname="BOUNDARY", auxiliary=list(components) or None, stress_period_data={0: chd}
    )
    for i, component in enumerate(components):
        name = get_gwt_model_name(component)
        gwt = mf.ModflowGwt(model, modelname=name)
        register(name)
        mf.ModflowGwtdis(gwt, **grid)
        mf.ModflowGwtic(gwt, strt=initial[i].reshape(1, 1, NC))
        mf.ModflowGwtmst(gwt, porosity=PHI0)
        mf.ModflowGwtadv(gwt, scheme="UPSTREAM")
        mf.ModflowGwtssm(gwt, sources=[("BOUNDARY", "AUX", component)])
        mf.ModflowGwtsrc(
            gwt, pname="SRC", stress_period_data={0: [((0, 0, j), 0.0) for j in range(NC)]}
        )
        mf.ModflowGwfgwt(
            model,
            exgtype="GWF6-GWT6",
            exgmnamea=m.name,
            exgmnameb=gwt.name,
            filename=name + ".gwfgwt",
        )
    model.write_simulation(silent=True)


def sample(api):
    def field(name):
        return api.get_value("GWF_MODEL/STO/" + name).copy()

    return np.stack(
        [
            api.get_value("GWF_MODEL/X").copy(),
            field("STRGSS"),
            field("STRGSY"),
            field("SS"),
            field("SY"),
            api.get_value("GWF_MODEL/NPF/K11").copy(),
        ]
    )


def reactive(directory, method, convertible=True, *, ss=True, sy=True, save_steps=None):
    root = Path(directory)
    for f in ["database.dat", "input.pqi"]:
        shutil.copyfile(INPUT / f, root / f)
    config = SimulationConfig(
        "storage",
        NC,
        BackendPaths(
            root / "database.dat", root / "input.pqi", LIBRARY, root / "model", root / "output"
        ),
        nthreads=1,
        fields=CellFields(porosity=PHI0, saturation=0.6 if convertible else 1.0, pressure_atm=1.0),
        feedback=FeedbackOptions(
            update_porosity_and_k=True,
            update_specific_storage=ss,
            update_specific_yield=sy,
            storage_updater=PorosityStorageUpdater(ss_slope=SLOPE),
            porosity_update_mask=[0, 1, 1, 1, 0],
            vertical_to_horizontal_k_ratio=1.0,
        ),
        output=OutputOptions(save_steps=save_steps),
        sia=SIAOptions(
            maximum_iterations=120,
            relative_tolerance=1e-6,
            absolute_tolerance=1e-9,
            fail_on_nonconvergence=True,
        ),
        implicit=ImplicitOptions(
            predict_porosity=False,
            reactions=(
                KineticReaction(
                    "Calcite", {"Ca": 1, "C": 1, "O": 3}, 0.00432, surface_exponent=2 / 3
                ),
            ),
        ),
        fail_on_modflow_nonconvergence=True,
    )
    steps, dt = (2 * NSTEP, DT / 2) if method == "Strang" else (NSTEP, DT)
    trace = []
    with MF6PQC.from_config(config) as sim:
        init = sim.setup({"solution": 1, "kinetics": 1}).reshape(-1, NC)
        build(
            config.paths.workspace,
            convertible,
            components=sim.components,
            initial=init,
            steps=steps,
            dt=dt,
        )

        def observe(sim, state):
            trace.append(sample(sim.modflow_api))

        sim.run(method, hooks=CouplingHooks(on_step=observe))
    return sim, np.stack(trace)


def replay_native(directory, data, convertible, dt=DT):
    from modflowapi import ModflowApi

    build(directory, convertible, replay=data, steps=len(data), dt=dt)
    api = ModflowApi(str(LIBRARY), working_directory=str(directory))
    api.initialize()
    trace = []
    try:
        for _ in data:
            api.prepare_time_step(dt)
            api.prepare_solve(1)
            for _iteration in range(150):
                if api.solve(1):
                    break
            else:
                raise AssertionError("Native TVS did not converge")
            api.finalize_solve(1)
            api.finalize_time_step()
            trace.append(sample(api))
    finally:
        api.finalize()
    return np.stack(trace)


def reference_for(root, sim, method, ss, sy, convertible):
    # Replay the same mineral-driven coefficients in standalone Flow, using
    # native TVS/TVK files. No pointers are changed in the reference run.
    idx = np.arange(NSTEP)
    if method == "Strang":
        idx = np.column_stack([idx, idx + 1]).ravel()
    phi = sim.results_porosity[idx]
    ss_field = SS0 + SLOPE * (phi - PHI0) if ss else np.full_like(phi, SS0)
    sy_field = SY0 * phi / PHI0 if sy else np.full_like(phi, SY0)
    timeline = list(zip(ss_field, sy_field, sim.results_K[idx], strict=True))
    reference = replay_native(
        Path(root) / "reference", timeline, convertible, dt=DT / 2 if method == "Strang" else DT
    )
    return reference[1::2] if method == "Strang" else reference


@unittest.skipUnless(
    os.getenv("MF6PQC_NATIVE_TESTS") == "1" and LIBRARY.exists(),
    "Set MF6PQC_NATIVE_TESTS=1 for reactive storage tests",
)
class NativeStorageTests(unittest.TestCase):
    def test_reacting_column_matches_native_storage_budgets(self):
        # Method, convertible cells, update Ss, update Sy
        for method, convertible, ss, sy in [
            ("SNIA", True, True, True),
            ("SNIA", False, True, False),
            ("SNIA", True, False, True),
            ("SNIA", True, False, False),
            ("SIA", True, True, True),
            ("Strang", True, True, True),
            ("Implicit", False, True, False),
        ]:
            with (
                self.subTest(method=method, convertible=convertible, ss=ss, sy=sy),
                tempfile.TemporaryDirectory() as d,
            ):
                sim, trace = reactive(d, method, convertible, ss=ss, sy=sy)
                phi = sim.results_porosity
                self.assertGreater(np.ptp(phi[:, 2]), 1e-6)
                np.testing.assert_array_equal(phi[:, [0, -1]], PHI0)
                if method == "SIA":
                    self.assertGreater(min(sim.sia_iterations), 1)
                for key, enabled, col, expected in [
                    ("ss", ss, 3, SS0 + SLOPE * (phi - PHI0)),
                    ("sy", sy, 4, SY0 * phi / PHI0),
                ]:
                    target = getattr(sim, "results_" + key)
                    used = getattr(sim, "results_" + key + "_used")
                    if not enabled:
                        self.assertEqual(len(target), 0)
                        self.assertEqual(len(used), 0)
                        np.testing.assert_array_equal(
                            trace[:, col], trace[:, col][0] * np.ones_like(trace[:, col])
                        )
                        continue
                    np.testing.assert_allclose(target, expected, rtol=1e-13)
                    np.testing.assert_allclose(used[1:], trace[:, col], rtol=1e-13)
                    np.testing.assert_allclose(
                        used[1:], target[1:] if method == "Strang" else target[:-1], rtol=1e-13
                    )
                    self.assertGreater(np.max(abs(trace[:, col - 2])), 0)
                reference = reference_for(d, sim, method, ss, sy, convertible)
                # Hydraulic heads, both storage rates, both parameters and K.
                np.testing.assert_allclose(trace, reference, rtol=1e-10, atol=2e-12)

    def test_thinned_output_tracks_applied_values(self):
        with tempfile.TemporaryDirectory() as d:
            sim, trace = reactive(d, "SNIA", save_steps=[2, 6])
            np.testing.assert_allclose(sim.result_times, [0, 2 * DT, 6 * DT])
            np.testing.assert_allclose(sim.results_ss_used[1:], trace[[1, 5], 3], rtol=1e-13)
            np.testing.assert_allclose(sim.results_sy_used[1:], trace[[1, 5], 4], rtol=1e-13)
            np.testing.assert_allclose(sim.results_ss[1], trace[2, 3], rtol=1e-13)
            self.assertGreater(abs(sim.results_sy_used[1, 2] - sim.results_sy[1, 2]), 1e-7)
