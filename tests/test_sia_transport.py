"""Independent closed and open mass budgets for accelerated SIA transport."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mf6pqc import (
    MF6PQC,
    BackendPaths,
    CellFields,
    CouplingHooks,
    FeedbackOptions,
    SIAOptions,
    SimulationConfig,
)
from mf6pqc.exceptions import ConvergenceError, CouplingError
from mf6pqc.utils import get_gwt_model_name
from tests.test_implicit_native import LIBRARY, ROOT

# Synthetic neutral solutes: independent diffusivities are compatible with
# the full H/O/charge balances. Both solutes participate in the same mineral.
DB = (
    (ROOT / "examples/ex014_Xie2015_B1/input_data/database.dat")
    .read_text()
    .replace("SOLUTION_MASTER_SPECIES", "SOLUTION_MASTER_SPECIES\nXx Xx 0 Xx 24\nYy Yy 0 Yy 32")
    .replace(
        "SOLUTION_SPECIES", "SOLUTION_SPECIES\nXx = Xx\n    -gamma 0 0\nYy = Yy\n    -gamma 0 0"
    )
    .replace("PHASES", "PHASES\nPair\n    XxYy = Xx + Yy\n    -log_k -4")
)
CHEM = """SOLUTION 0
    units mol/kgw
    pH 7
    Xx 0.002
    Yy 0.018
END
SOLUTION 1
    units mol/kgw
    pH 7
    Xx 0.025
    Yy 0.006
END
KINETICS 1
Pair
    -m0 .1
    -parms 8e-9
    -tol 1e-13
END
RATES
Pair
    -start
10 rate = PARM(1)*(1-SR("Pair"))
20 SAVE rate * TIME
    -end
END
USER_PUNCH 1
    -headings Pair d_Pair SI_Pair
    -start
10 PUNCH KIN("Pair"), KIN_DELTA("Pair"), SI("Pair")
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


def column(
    *,
    scheme="TVD",
    diff=(0.0, 0.0),
    convertible=False,
    reverse=False,
    dt=0.125,
    duration=1.0,
    rate=8e-9,
    feedback=True,
    mode="auto",
    decline=0.1,
    trace=False,
    sy=0.19,
    hook=None,
    n=12,
    tvd_limit=60,
    max_splits=16,
    min_days=0.0,
    max_days=None,
    substep_observer=None,
    before_write=None,
    multiplier=1.0,
    evolve_diffusion=False,
    newton=False,
):
    import flopy.mf6 as mf

    width = np.linspace(0.28, 0.47, n)
    if reverse:
        width = width[::-1].copy()
    volume = width * 2.0
    with tempfile.TemporaryDirectory(prefix="sia_transport_") as temp:
        root = Path(temp)
        (root / "db.dat").write_text(DB)
        (root / "input.pqi").write_text(CHEM.replace("8e-9", str(rate)))
        cfg = SimulationConfig(
            "column",
            n,
            BackendPaths(
                root / "db.dat", root / "input.pqi", LIBRARY, root / "model", root / "output"
            ),
            fields=CellFields(porosity=0.35, pressure_atm=1.0),
            nthreads=1,
            feedback=FeedbackOptions(
                update_porosity_and_k=feedback,
                update_diffusion=evolve_diffusion,
                mineral_molar_volumes={"Pair": 0.04},
                fail_on_porosity_clipping=True,
                vertical_to_horizontal_k_ratio=1.0,
            ),
            sia=SIAOptions(
                kinetics=mode,
                tvd_max_iterations=tvd_limit,
                tvd_max_subdivisions=max_splits,
                tvd_min_step_days=min_days,
                tvd_max_step_days=max_days,
                absolute_tolerance=1e-10,
                relative_tolerance=1e-8,
                mineral_tolerance=1e-10,
            ),
            fail_on_modflow_nonconvergence=True,
        )
        with MF6PQC.from_config(cfg) as sim:
            zone = np.zeros(n, dtype=int)
            zone[: n // 3] = 1
            if reverse:
                zone = zone[::-1].copy()
            initial = sim.setup({"solution": zone, "kinetics": 1}).reshape(-1, n)
            reservoir = sim.get_initial_concentrations(1)
            ids = [sim.components.index(e) for e in ("Xx", "Yy")]
            model = mf.MFSimulation(sim_ws=root / "model", verbosity_level=0)
            model.simulation_data.float_precision = 16
            model.simulation_data.float_characters = 24
            count = round(duration / dt)
            nper = 2 if convertible else 1
            mf.ModflowTdis(
                model,
                nper=nper,
                time_units="DAYS",
                perioddata=[(duration / nper, count // nper, multiplier)] * nper,
            )

            def register(name):
                ims = mf.ModflowIms(
                    model,
                    filename=name + ".ims",
                    linear_acceleration="BICGSTAB",
                    outer_dvclose=1.0e-11,
                    inner_dvclose=1.0e-13,
                    rcloserecord=1e-11,
                    inner_maximum=300,
                    outer_maximum=300,
                )
                model.register_ims_package(ims, [name])

            gwf = mf.ModflowGwf(
                model,
                modelname="gwf_model",
                save_flows=True,
                newtonoptions="NEWTON" if newton else None,
            )
            register(gwf.name)
            grid = dict(nlay=1, nrow=1, ncol=n, delr=width, delc=1.0, top=2.0, botm=0.0)
            mf.ModflowGwfdis(gwf, **grid)
            mf.ModflowGwfnpf(gwf, k=1.0, save_specific_discharge=True, icelltype=int(convertible))
            h0 = 1.4 if convertible else 2.5
            start = np.full(n, h0) if convertible else np.linspace(h0 + 0.24, h0 - 0.24, n)
            if reverse:
                start = start[::-1].copy()
            mf.ModflowGwfic(gwf, strt=start.reshape(1, 1, n))
            if convertible:
                mf.ModflowGwfsto(gwf, pname="STO", iconvert=1, ss=1e-5, sy=sy, transient={0: True})
            ends = [n - 1, 0] if reverse else [0, n - 1]
            spd = {
                p: [
                    (
                        (0, 0, j),
                        h0
                        + (0.24 if k == 0 else -0.24)
                        + ((2 * p - 1) * decline if convertible else 0.0),
                        *reservoir,
                    )
                    for k, j in enumerate(ends)
                ]
                for p in range(nper)
            }
            mf.ModflowGwfchd(
                gwf,
                pname="HEADS",
                auxiliary=list(sim.components),
                stress_period_data=spd,
                save_flows=True,
            )
            for i, component in enumerate(sim.components):
                name = get_gwt_model_name(component)
                gwt = mf.ModflowGwt(model, modelname=name)
                register(name)
                mf.ModflowGwtdis(gwt, **grid)
                mf.ModflowGwtic(gwt, strt=initial[i].reshape(1, 1, n))
                mf.ModflowGwtadv(
                    gwt,
                    scheme=scheme if isinstance(scheme, str) else scheme.get(component, "UPSTREAM"),
                )
                mf.ModflowGwtmst(gwt, porosity=0.35)
                mf.ModflowGwtdsp(
                    gwt, diffc=diff[1] if component == "Yy" else diff[0], xt3d_off=True
                )
                mf.ModflowGwtssm(gwt, sources=[("HEADS", "AUX", component)])
                mf.ModflowGwtsrc(
                    gwt,
                    pname="SRC",
                    stress_period_data=[((0, 0, j), 0.0) for j in range(n - 1, -1, -1)],
                )
                mf.ModflowGwfgwt(
                    model,
                    exgtype="GWF6-GWT6",
                    exgmnamea=gwf.name,
                    exgmnameb=name,
                    filename=name + ".gwfgwt",
                )
            if before_write is not None:
                before_write(model, root / "model")
            model.write_simulation(silent=True)
            history = []
            api_live = {}

            def initialize(sim, state):
                ptr = sim.modflow_api.get_value_ptr
                omega = ptr("GWF_MODEL/NPF/SATOMEGA")[0] if newton else 0.0
                # All starting heads are in the linear segment of the
                # quadratic NPF smoothing function.
                api_live["initial_sat"] = (
                    (h0 / 2 - 0.5 * omega) / (1.0 - omega) if convertible else 1.0
                )
                api_live["chd"] = ptr("GWF_MODEL/HEADS/SIMVALS")
                api_live["head"] = ptr("GWF_MODEL/X")
                api_live["flows"] = ptr("GWF_MODEL/FLOWJA")
                api_live["ia"] = ptr("GWF_MODEL/CON/IA").astype(int) - 1
                api_live["ja"] = ptr("GWF_MODEL/CON/JA").astype(int) - 1
                api_live["index"] = [
                    next(
                        j
                        for j in range(api_live["ia"][r], api_live["ia"][r + 1])
                        if api_live["ja"][j] == r + 1
                    )
                    for r in range(n - 1)
                ]
                api_live["component_flow"] = [
                    ptr(get_gwt_model_name(c).upper() + "/FLOWJA") for c in sim.components
                ]
                if hook:
                    hook(sim, state)

            def record(sim, state):
                prev = (
                    history[-1]
                    if history
                    else dict(
                        phi=np.full(n, 0.35),
                        c=initial,
                        sat=np.full(n, api_live["initial_sat"]),
                        m=np.full(n, 0.1),
                    )
                )
                phi = sim.porosity.copy()
                c = np.array([v["ptr"] for v in state.concentration_variables.values()])
                before = c * (phi / prev["phi"])
                sat = sim.saturation.copy()
                q = api_live["chd"].copy()
                external = np.zeros_like(c)
                external[:, ends] = np.where(q >= 0, reservoir[:, None], before[:, ends]) * q
                m = sim.selected_output[sim.headings.index("Pair")].copy()
                delta = m - prev["m"]
                change = volume * (phi * sat * c - prev["phi"] * prev["sat"] * prev["c"])
                change[ids] += delta * volume
                defect = change - dt * external
                mass_error = defect.sum(axis=1)
                flow = -api_live["flows"][api_live["index"]]
                observed = -np.array([v[api_live["index"]] for v in api_live["component_flow"]])
                defect[:, 1:] -= dt * observed
                defect[:, :-1] += dt * observed
                d = sim.sia_diagnostics[-1]
                if trace:
                    print(
                        state.logical_step,
                        np.max(abs(mass_error[ids])),
                        np.max(abs(defect[ids])),
                        np.ptp(sat),
                        d,
                        flush=True,
                    )
                history.append(
                    dict(
                        c=c,
                        phi=phi,
                        sat=sat,
                        head=api_live["head"].copy(),
                        m=m,
                        flow=flow,
                        pre=before,
                        flux=observed,
                        defect=defect,
                        budget=mass_error,
                        diag=d,
                        external=external,
                        kinetic=delta
                        - dt
                        * 86400
                        * rate
                        * np.expm1(
                            np.log(10.0) * sim.selected_output[sim.headings.index("SI_Pair")]
                        ),
                        diffc=np.array(sim.diffc_ptrs) if evolve_diffusion else None,
                    )
                )

            t = time.perf_counter()
            sim.run(
                "SIA",
                hooks=CouplingHooks(
                    on_initialize=initialize, on_step=record, on_substep=substep_observer
                ),
            )
            if convertible:
                np.testing.assert_allclose(
                    sim.results_saturation[0], api_live["initial_sat"], atol=1.0e-12, rtol=0.0
                )
                np.testing.assert_allclose(
                    sim.results_saturation[1:], [row["sat"] for row in history]
                )
            if evolve_diffusion:
                np.testing.assert_allclose(sim.results_diffc, [row["diffc"] for row in history])
            return history, ids, width, time.perf_counter() - t


def check_faces(h, idx, w):
    flux_diff = []
    acc = []
    for r in h:
        q = r["flow"]
        y = r["pre"][idx]
        if np.all(q < 0):
            y = y[:, ::-1]
            q = -q[::-1]
            v = w[::-1]
            reported = -r["flux"][idx, ::-1]
        else:
            v = w
            reported = r["flux"][idx]
        np.testing.assert_array_less(0.0, q)
        x = np.cumsum(v) - v / 2
        g = np.diff(y) / np.diff(x)
        z = (g[:, 1:] * g[:, :-1]) > 0
        correction = (
            np.divide(
                g[:, 1:] * g[:, :-1], g[:, 1:] + g[:, :-1], where=z, out=np.zeros_like(g[:, 1:])
            )
            * np.diff(x)[1:]
        )
        u = y[:, :-1] * q
        u[:, 1:] += q[1:] * correction
        flux_diff.append(abs(u - reported).max())
        acc.append(abs(correction).max())
    return max(flux_diff), max(acc)


def drying(*, initially_dry=False, repeat_dry=False):
    import flopy.mf6 as mf

    n = 6
    with tempfile.TemporaryDirectory(prefix="drycheck_") as td:
        root = Path(td)
        (root / "db.dat").write_text(DB)
        (root / "chem.pqi").write_text(CHEM)
        cfg = SimulationConfig(
            "upland",
            n,
            BackendPaths(root / "db.dat", root / "chem.pqi", LIBRARY, root / "grid", root / "out"),
            fields=CellFields(porosity=0.35),
            nthreads=1,
            sia=SIAOptions(mineral_tolerance=1.0e-10),
        )
        with MF6PQC.from_config(cfg) as sim:
            initial = sim.setup({"solution": 0, "kinetics": 1}).reshape(-1, n)
            model = mf.MFSimulation(sim_ws=root / "grid", verbosity_level=0)
            model.simulation_data.float_precision = 16
            model.simulation_data.float_characters = 24
            levels = (
                (0.8, 1.45, 1.5)
                if initially_dry
                else ((1.4, 0.8, 0.7, 1.45) if repeat_dry else (1.4, 0.8, 1.45))
            )
            mf.ModflowTdis(
                model, nper=len(levels), time_units="DAYS", perioddata=[(0.1, 1, 1.0)] * len(levels)
            )
            gwf = mf.ModflowGwf(model, modelname="gwf_model", save_flows=True)

            def reg(name):
                ims = mf.ModflowIms(
                    model,
                    filename=name + ".ims",
                    linear_acceleration="BICGSTAB",
                    outer_maximum=120,
                    inner_maximum=120,
                    outer_dvclose=1e-10,
                    inner_dvclose=1e-12,
                    rcloserecord=1e-10,
                )
                model.register_ims_package(ims, [name])

            reg(gwf.name)
            shape = (2, 1, 3)
            grid = dict(nlay=2, ncol=3, nrow=1, delr=1.0, delc=1.0, top=2.0, botm=[1.0, 0.0])
            mf.ModflowGwfdis(gwf, **grid)
            mf.ModflowGwfnpf(
                gwf,
                icelltype=[1, 1],
                k=1.0,
                wetdry=-0.01,
                rewet_record=[("WETFCT", 0.5, "IWETIT", 1, "IHDWET", 0)],
                save_specific_discharge=True,
            )
            mf.ModflowGwfic(gwf, strt=levels[0])
            if initially_dry:
                mf.ModflowGwfsto(gwf, sy=0.35, ss=0.0, iconvert=1, transient={0: True})
                keys = [f"c{i}" for i in range(len(sim.components))]
                mf.ModflowGwfghb(
                    gwf,
                    pname="BOUNDARY",
                    auxiliary=keys,
                    stress_period_data={
                        j: [((1, 0, k), h, 20.0, *initial[:, k]) for k in range(3)]
                        for j, h in enumerate(levels)
                    },
                )
            else:
                mf.ModflowGwfghb(
                    gwf,
                    pname="BOUNDARY",
                    stress_period_data={
                        j: [((1, 0, k), h, 1.0) for k in range(3)] for j, h in enumerate(levels)
                    },
                )
            for i, component in enumerate(sim.components):
                name = get_gwt_model_name(component)
                gwt = mf.ModflowGwt(model, modelname=name)
                reg(name)
                mf.ModflowGwtdis(gwt, **grid)
                mf.ModflowGwtic(gwt, strt=initial[i].reshape(shape))
                mf.ModflowGwtadv(gwt, scheme="TVD")
                mf.ModflowGwtmst(gwt, porosity=0.35)
                mf.ModflowGwtssm(
                    gwt, sources=[("BOUNDARY", "AUX", keys[i])] if initially_dry else None
                )
                mf.ModflowGwtsrc(
                    gwt, pname="SRC", stress_period_data=[(cell, 0.0) for cell in np.ndindex(shape)]
                )
                mf.ModflowGwfgwt(
                    model,
                    exgtype="GWF6-GWT6",
                    exgmnamea=gwf.name,
                    exgmnameb=name,
                    filename=name + ".gwfgwt",
                )
            model.write_simulation(silent=True)
            rows = []

            def observe(sim, state):
                ids = [sim.components.index(x) for x in ("Xx", "Yy")]
                m = sim.selected_output[sim.headings.index("Pair")].copy()
                c = state.reacted.reshape(-1, n)[ids]
                held = state.dry_inventory[ids].copy()
                q = sim.modflow_api.get_value_ptr("GWF_MODEL/BOUNDARY/SIMVALS").copy()
                rows.append(
                    (
                        m,
                        c.copy(),
                        held,
                        sim.saturation.copy(),
                        dict(sim.sia_diagnostics[-1], inflow=q),
                    )
                )

            sim.run("SIA", hooks=CouplingHooks(on_step=observe))
            return rows, initial[[sim.components.index(x) for x in ("Xx", "Yy")]]


class TVDNumericsTests(unittest.TestCase):
    def test_branching_graph_propagates_only_from_donors(self):
        from scipy.sparse import csr_matrix

        from mf6pqc.coupling.tvd_picard import UpstreamSweep

        # A branching graph with non-topological node numbering.
        matrix = np.eye(5)
        matrix[[4, 1, 0, 3], [2, 4, 4, 0]] = [-0.9, -0.55, -0.6, -0.7]
        sweep = UpstreamSweep.make(csr_matrix(matrix))
        rng = np.random.default_rng(415)
        aq = rng.random((5, 3, 3))
        aq = aq @ aq.transpose(0, 2, 1)
        cap = aq + np.eye(3)
        rhs = rng.normal(size=(5, 3))
        expected = np.zeros_like(rhs)
        for i in (2, 4, 1, 0, 3):
            incoming = sum(-matrix[i, j] * (aq[j] @ expected[j]) for j in range(5) if j != i)
            expected[i] = np.linalg.solve(cap[i], incoming - rhs[i])
        np.testing.assert_allclose(sweep.correction(cap, aq, rhs), expected, rtol=0, atol=1.0e-14)
        matrix[2, 3] = -0.4
        self.assertIsNone(UpstreamSweep.make(csr_matrix(matrix)))

    def test_redox_check_includes_mineral_and_species_valence(self):
        from mf6pqc.coupling.tvd_picard import buffer_solvent

        names = ["H", "O", "Charge", "Fe"]
        b = np.array([[2, 1, 0, 0, 0], [1, 0, 2, 0, 0], [0, 1, 0, 2, 3], [0, 0, 0, 1, 1]])
        ferrous = np.array([[0], [1], [0], [1]])
        ferric = np.array([[3], [3], [0], [1]])
        self.assertTrue(buffer_solvent(names, b[:, :4], ferrous))
        self.assertFalse(buffer_solvent(names, b, ferrous))
        self.assertFalse(buffer_solvent(names, b[:, :4], ferric))

    def test_time_series_input_cannot_be_held_at_the_parent_endpoint(self):
        from mf6pqc.coupling.substeps import _check_inputs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "mfsim.nam").write_text("GWF6 model.nam flow\n")
            (root / "model.nam").write_text('CHD6 "flow heads.chd" heads\n')
            chd = root / "flow heads.chd"
            chd.write_text("BEGIN OPTIONS\n # TS6 FILEIN ignored\nEND OPTIONS\n")
            _check_inputs(root)
            chd.write_text("BEGIN OPTIONS\n TS6 FILEIN stage.ts\nEND OPTIONS\n")
            with self.assertRaisesRegex(ValueError, "TS6"):
                _check_inputs(root)


@unittest.skipUnless(
    os.getenv("MF6PQC_NATIVE_TESTS") == "1" and LIBRARY.exists(),
    "Set MF6PQC_NATIVE_TESTS=1 for MF6+PhreeqcRM transport tests",
)
class TransportTests(unittest.TestCase):
    def test_zero_rate_substeps_match_independent_mf6_executable(self):
        import subprocess

        import flopy.mf6 as mf
        from flopy.utils.binaryfile import HeadFile

        executable = LIBRARY.with_name("mf6.exe" if os.name == "nt" else "mf6")
        if not executable.is_file():
            self.skipTest("Standalone mf6 unavailable")
        reference = []
        observed = []

        def standalone(model, work):
            # The external solver reads eight fixed steps. MF6PQC receives
            # two original steps and independently chooses four substeps each.
            paths = []
            for component in ("Xx", "Yy"):
                name = get_gwt_model_name(component)
                paths.append(work / (name + ".ucn"))
                mf.ModflowGwtoc(
                    model.get_model(name),
                    concentration_filerecord=name + ".ucn",
                    saverecord=[("CONCENTRATION", "ALL")],
                )
            model.tdis.perioddata.set_data([(1.0, 8, 1.0)])
            model.write_simulation(silent=True)
            subprocess.run([str(executable.resolve())], cwd=work, check=True, capture_output=True)
            for path in paths:
                with HeadFile(path, text="CONCENTRATION", precision="double") as result:
                    np.testing.assert_array_equal(result.get_times(), np.arange(1, 9) / 8.0)
                    reference.append(result.get_alldata().reshape(8, -1))
            model.tdis.perioddata.set_data([(1.0, 2, 1.0)])

        def observe(sim, state, diag):
            ids = [sim.components.index(e) for e in ("Xx", "Yy")]
            observed.append(state.reacted.reshape(sim.ncomps, -1)[ids].copy())

        rows, _, _, _ = column(
            dt=0.5,
            max_days=0.125,
            rate=0.0,
            feedback=False,
            diff=(0.003, 0.007),
            before_write=standalone,
            substep_observer=observe,
        )
        self.assertEqual(len(rows), 2)
        np.testing.assert_allclose(observed, np.stack(reference, axis=1), atol=1.0e-10, rtol=0.0)

    def test_tvd_is_not_upwind_and_preserves_flux_in_both_directions(self):
        outputs = []
        for reverse in (False, True):
            rows, ids, width, _ = column(reverse=reverse)
            err, limited = check_faces(rows, ids, width)
            self.assertLess(err, 2e-12)
            self.assertGreater(limited, 1e-4)
            self.assertTrue(any(h["diag"]["tvd_predictions"] > 1 for h in rows))
            self.assertTrue(all(h["diag"]["tvd_native_checks"] >= 1 for h in rows))
            outputs.append(rows[-1]["c"][ids])
        np.testing.assert_allclose(outputs[0], outputs[1][:, ::-1], rtol=1e-8, atol=1e-10)
        up, _, _, _ = column(scheme="UPSTREAM")
        self.assertGreater(abs(outputs[0] - up[-1]["c"][ids]).max(), 1e-5)

    def test_large_courant_and_direct_native_limiter(self):
        rows, ids, w, _ = column(duration=12.0, dt=3.0)
        self.assertLess(check_faces(rows, ids, w)[0], 1e-12)
        self.assertGreater(np.max(abs(rows[0]["flow"])) * 3 / (0.35 * 2 * w.min()), 1.0)
        with patch("mf6pqc.coupling.tvd.TVDResponse.defect", lambda _, c: np.zeros_like(c)):
            control, _, _, _ = column(duration=12.0, dt=3.0)
        np.testing.assert_allclose(
            rows[-1]["c"][ids], control[-1]["c"][ids], rtol=0.0, atol=2.0e-10
        )
        np.testing.assert_allclose(rows[-1]["m"], control[-1]["m"], rtol=0.0, atol=2.0e-10)

    def test_no_stale_limiter_is_accepted(self):
        # Deliberately supply an incorrect constant limiter predictor. MF6
        # must reject it, including when only one outer trial is permitted.
        from mf6pqc.coupling.sia_mass_action import MineralPicard

        step = MineralPicard.step

        def check_rollback(solver, sim, state):
            before = np.array(solver.transport.ptrs)
            old_phi = sim.porosity.copy()
            old_sat = sim.saturation.copy()
            inventory = solver.amount.copy()
            with (
                patch.object(sim.modflow_api, "finalize_time_step", side_effect=AssertionError),
                self.assertRaisesRegex(ConvergenceError, "TVD"),
            ):
                step(solver, sim, state)
            self.assertEqual(state.logical_step, 0)
            np.testing.assert_array_equal(before, np.array(solver.transport.ptrs))
            np.testing.assert_array_equal(old_phi, sim.porosity)
            np.testing.assert_array_equal(old_sat, sim.saturation)
            np.testing.assert_array_equal(inventory, solver.amount)
            np.testing.assert_array_equal(state.dry_inventory, 0.0)
            raise ConvergenceError("verified TVD rollback")

        with (
            patch("mf6pqc.coupling.tvd.TVDResponse.defect", lambda _, c: np.zeros_like(c)),
            patch.object(MineralPicard, "step", check_rollback),
            self.assertRaisesRegex(ConvergenceError, "verified TVD rollback"),
        ):
            column(tvd_limit=1, convertible=True, max_splits=0)

    def test_retry_matches_explicit_substeps_with_storage_and_boundary_change(self):
        from mf6pqc.coupling.sia_mass_action import MineralPicard

        original = MineralPicard._trial
        seen = []

        def fail_after_solves(solver, sim, state, old, dt, *args, **kwargs):
            result = original(solver, sim, state, old, dt, *args, **kwargs)
            if dt > 0.125:
                raise ConvergenceError("forced rejection after GWF, GWT and chemistry")
            return result

        def observe(sim, state, diag):
            seen.append((state.current_time, state.current_dt, state.logical_step))

        options = dict(convertible=True, diff=(0.003, 0.007), evolve_diffusion=True)
        control, _, _, _ = column(**options, dt=0.125)
        with patch.object(MineralPicard, "_trial", fail_after_solves):
            rows, _, _, _ = column(**options, dt=0.25, substep_observer=observe)
        self.assertEqual(len(rows), 4)
        self.assertEqual(seen, [(i * 0.125, 0.125, (i - 1) // 2) for i in range(1, 9)])
        self.assertGreater(rows[0]["diag"]["rejected_chemistry_calls"], 0)
        for actual, ref in zip(rows, control[1::2], strict=True):
            self.assertEqual(actual["diag"]["substeps"], 2)
            for field in ("c", "phi", "m", "sat", "head", "diffc"):
                np.testing.assert_allclose(actual[field], ref[field], rtol=0.0, atol=1.0e-10)

    def test_retry_limits_and_invalid_bounds(self):
        from mf6pqc.coupling.sia_mass_action import MineralPicard

        with patch.object(
            MineralPicard, "_trial", side_effect=ConvergenceError("no solution")
        ) as trial:
            for kwargs, expected in (
                (dict(max_splits=2), 3),
                (dict(min_days=0.06), 2),
                (dict(max_splits=0), 1),
            ):
                trial.reset_mock()
                with self.assertRaisesRegex(ConvergenceError, "no solution"):
                    column(**kwargs)
                self.assertEqual(trial.call_count, expected)
        for kwargs in (
            dict(max_splits=-1),
            dict(min_days=-1.0),
            dict(min_days=np.nan),
            dict(max_days=0.0),
            dict(max_days=np.inf),
            dict(min_days=0.1, max_days=0.05),
            dict(max_days=0.01, max_splits=1),
        ):
            with self.assertRaises(ValueError):
                column(**kwargs)

    def test_optional_step_cap_preserves_frames_and_matches_fixed_grid(self):
        ref, _, _, _ = column(dt=0.125)
        split, _, _, _ = column(dt=0.5, max_days=0.125)
        self.assertEqual(len(split), 2)
        json.dumps([r["diag"] for r in split], allow_nan=False)
        for actual, expected in zip(split, ref[3::4], strict=True):
            self.assertEqual(actual["diag"]["retries"], 0)
            self.assertEqual(actual["diag"]["substeps"], 4)
            for field in ("m", "phi", "c", "head"):
                np.testing.assert_allclose(actual[field], expected[field], atol=1.0e-11, rtol=0)

    def test_exhausted_second_half_keeps_last_physical_endpoint(self):
        from mf6pqc.coupling.sia_mass_action import MineralPicard

        trial = MineralPicard._trial
        advance = MineralPicard.step
        accepted = []

        def observe(sim, state, diag):
            accepted.append((state.current_time, state.reacted.copy(), sim.porosity.copy()))

        def reject(solver, sim, state, old, dt, *args, **kwargs):
            result = trial(solver, sim, state, old, dt, *args, **kwargs)
            if dt > 0.0625 or accepted:
                raise ConvergenceError("reject second half")
            return result

        def verify(solver, sim, state):
            with self.assertRaisesRegex(ConvergenceError, "reject second half"):
                advance(solver, sim, state)
            self.assertEqual(len(accepted), 1)
            end, c, phi = accepted[0]
            self.assertEqual(end, 0.0625)
            self.assertEqual(end, state.current_time)
            self.assertEqual(end, sim.modflow_api.get_current_time())
            self.assertEqual(state.logical_step, 0)
            np.testing.assert_array_equal(state.reacted, c)
            np.testing.assert_array_equal(sim.porosity, phi)
            np.testing.assert_array_equal(np.array(solver.transport.ptrs).ravel(), c)
            self.assertEqual(len(sim.sia_iterations), 0)
            raise ConvergenceError("verified incomplete interval")

        with (
            patch.object(MineralPicard, "_trial", reject),
            patch.object(MineralPicard, "step", verify),
            self.assertRaisesRegex(ConvergenceError, "verified incomplete"),
        ):
            column(dt=0.125, max_splits=1, substep_observer=observe)

    def test_unavailable_time_series_replay_does_not_approximate_the_boundary(self):
        from mf6pqc.coupling.sia_mass_action import MineralPicard

        with patch(
            "mf6pqc.coupling.substeps._check_inputs", side_effect=ValueError("TS6 unavailable")
        ):
            rows, _, _, _ = column()
            self.assertEqual(len(rows), 8)
            with (
                patch.object(
                    MineralPicard, "_trial", side_effect=ConvergenceError("test failure")
                ) as trial,
                self.assertRaisesRegex(ConvergenceError, "TS6 unavailable"),
            ):
                column()
            self.assertEqual(trial.call_count, 1)

    def test_nested_retries_preserve_geometric_tdis_and_source_order(self):
        from mf6pqc.coupling.sia_mass_action import MineralPicard

        original = MineralPicard._trial
        clock = []
        attempts = 0

        def reject(solver, sim, state, old, dt, *args, **kwargs):
            nonlocal attempts
            attempts += 1
            result = original(solver, sim, state, old, dt, *args, **kwargs)
            # Reject the original interval, then the second half, after the
            # first half has already changed the aqueous and solid inventories.
            if attempts in (1, 3):
                raise ConvergenceError("forced nested cutback")
            return result

        def accepted(sim, state, d):
            ptr = sim.modflow_api.get_value_ptr
            clock.append(
                [
                    state.logical_step,
                    state.current_time,
                    state.current_dt,
                    ptr("TDIS/KSTP")[0],
                    ptr("TDIS/DELT")[0],
                    ptr("TDIS/TOTIM")[0],
                ]
            )

        with patch.object(MineralPicard, "_trial", reject):
            rows, _, _, _ = column(dt=0.25, duration=1.0, multiplier=2.0, substep_observer=accepted)
        self.assertEqual([r["diag"]["time_days"] for r in rows][-1], 1.0)
        self.assertEqual(rows[0]["diag"]["retries"], 2)
        self.assertEqual(rows[0]["diag"]["substeps"], 3)
        frames = np.array(clock)
        np.testing.assert_allclose(frames[:, 1], frames[:, 5], rtol=0.0, atol=1.0e-15)
        np.testing.assert_allclose(np.diff(frames[:, 1], prepend=0), frames[:, 4], atol=1.0e-15)
        np.testing.assert_array_equal(frames[:, 0] + 1, frames[:, 3])
        np.testing.assert_allclose(
            np.bincount(frames[:, 0].astype(int), weights=frames[:, 2]),
            np.array([1, 2, 4, 8]) / 15,
            rtol=0.0,
            atol=1.0e-15,
        )
        self.assertEqual(attempts, len(clock) + 2)

    def test_retry_of_density_trial_matches_twice_as_many_tdis_steps(self):
        from mf6pqc.coupling.sia_mass_action import MineralPicard
        from tests.test_sia_density import calculate

        original = MineralPicard._trial
        attempts = 0

        def reject(solver, sim, state, old, dt, *args, **kwargs):
            nonlocal attempts
            result = original(solver, sim, state, old, dt, *args, **kwargs)
            attempts += 1
            if attempts == 2:
                raise ConvergenceError("rejected after two density iterations")
            return result

        options = dict(
            scheme="TVD",
            convertible=True,
            chloride_diffusion=0.0016,
            charge_transport="stoichiometric",
        )
        reference, _ = calculate(**options, steps=2, dt=0.1)
        with patch.object(MineralPicard, "_trial", reject):
            result, _ = calculate(**options, steps=1, dt=0.2)
        self.assertEqual(result[0]["diag"]["retries"], 1)
        for field in ("m", "c", "k", "phi", "head", "sat", "rho_accepted"):
            np.testing.assert_allclose(
                result[0][field], reference[-1][field], rtol=1e-10, atol=1e-10
            )

    def test_missing_stencil_uses_the_native_tvd_map(self):
        rows, ids, w, _ = column()
        with patch("mf6pqc.coupling.tvd.TVDResponse.__init__", side_effect=KeyError("JAS")):
            native, _, _, _ = column()
        self.assertTrue(all(h["diag"]["tvd_native_only"] for h in native))
        self.assertLess(check_faces(native, ids, w)[0], 2e-12)
        np.testing.assert_allclose(rows[-1]["c"][ids], native[-1]["c"][ids], rtol=0.0, atol=2.0e-10)

    def test_different_matrices_transient_saturation_and_mixed_schemes(self):
        for newton in (False, True):
            rows, ids, _, _ = column(
                scheme={"Xx": "TVD"},
                diff=(0.003, 0.007),
                convertible=True,
                evolve_diffusion=True,
                newton=newton,
            )
            self.assertGreater(np.ptp([r["sat"][0] for r in rows]), 0.05)
            for h in rows:
                d = h["diag"]
                self.assertEqual(d["variant"], "mass_action")
                self.assertGreaterEqual(d["transport_groups"], 2)
                self.assertLess(abs(h["defect"][ids]).max(), 1.0e-11)
                self.assertLess(abs(h["kinetic"]).max(), 2.0e-10)
                self.assertLess(abs(h["budget"][ids]).max(), 1.0e-12)
                self.assertGreater(d["max_storage_correction_rate"], 0.0)
                np.testing.assert_allclose(
                    h["diffc"][ids],
                    np.array([0.003, 0.007])[:, None] * np.cbrt(h["phi"] / 0.35),
                    atol=1e-15,
                )
            self.assertLess(abs(np.sum([h["budget"][ids] for h in rows], axis=0)).max(), 1e-11)

    def test_native_comparison_at_fixed_physical_time(self):
        errors = []
        for dt in (0.25, 0.0625):
            opts = dict(dt=dt, convertible=True, diff=(0.003, 0.007))
            a, ids, _, _ = column(**opts)
            b, _, _, _ = column(mode="phreeqc", **opts)
            self.assertLess(max(abs(h["budget"][ids]).max() for h in b), 1e-10)
            errors.append(abs(a[-1]["m"] - b[-1]["m"]).max())
        self.assertLess(errors[1], 0.65 * errors[0])

    def test_dry_inventory_is_released_exactly_once(self):
        rows, initial = drying(repeat_dry=True)
        self.assertEqual([entry[-1]["dry_cells"] for entry in rows], [0, 3, 3, 0])
        self.assertEqual(rows[-1][-1]["rewetted_cells"], 3)
        np.testing.assert_array_equal(rows[1][0][:3], rows[0][0][:3])
        np.testing.assert_array_equal(rows[2][0][:3], rows[0][0][:3])
        np.testing.assert_array_equal(rows[2][2], rows[1][2])
        np.testing.assert_allclose(rows[1][2][:, :3], 0.35 * 0.4 * rows[0][1][:, :3], rtol=1e-12)
        np.testing.assert_array_equal(rows[-1][2], 0.0)
        for m, c, held, sat, _ in rows:
            np.testing.assert_allclose(
                (held + 0.35 * sat * c + m).sum(axis=1),
                (0.35 * np.r_[np.full(3, 0.4), np.ones(3)] * initial + 0.1).sum(axis=1),
                rtol=0,
                atol=1e-11,
            )

    def test_initially_dry_cells_receive_only_transported_mass(self):
        rows, initial = drying(initially_dry=True)
        self.assertEqual([entry[-1]["dry_cells"] for entry in rows], [3, 0, 0])
        self.assertEqual(rows[1][-1]["rewetted_cells"], 3)
        total = 0.35 * 0.8 * initial[:, 3:].sum(axis=1) + 0.6
        for m, c, held, sat, d in rows:
            q = d["inflow"]
            total += 0.1 * (np.where(q > 0, initial[:, 3:], c[:, 3:]) @ q)
            np.testing.assert_array_equal(held, 0.0)
            np.testing.assert_allclose((0.35 * sat * c + m).sum(axis=1), total, rtol=0, atol=1e-11)

    def test_saline_buy_tvd_unconfined_unequal_diffusion(self):
        from tests.test_sia_density import calculate

        opts = dict(scheme="TVD", convertible=True, chloride_diffusion=0.0016, steps=2, dt=0.1)
        with self.assertRaisesRegex(CouplingError, "charge|Charge"):
            calculate(**opts)
        rows, _ = calculate(**opts, charge_transport="stoichiometric")
        for row in rows:
            d = row["diag"]
            self.assertEqual(d["variant"], "mass_action")
            self.assertGreater(d["density_iterations"], 1)
            self.assertGreater(d["tvd_iterations"], 1)
            self.assertGreater(d["transport_groups"], 1)
            self.assertLess(d["density_residual"], 1.0e-6)
            self.assertLess(d["charge_identity_residual"], 1.0e-10)
            self.assertLess(row["sat"].min(), 0.6)
            self.assertLess(abs(row["budget"]).max(), 1.0e-10)
            # Here Na and Cl each have a unique valence.
            h, o, q, cl, na = row["c"]
            np.testing.assert_allclose(q, h - 2 * o + na - cl, rtol=0, atol=1.0e-11)
