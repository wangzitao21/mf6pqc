from __future__ import annotations

import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
import flopy
import numpy as np

from mf6pqc.utils import get_gwt_model_name


def build_model(
    *,
    workspace: str | Path,
    species: list[str],
    initial_concentrations: np.ndarray,
    inflow_concentrations: np.ndarray,
    ncol: int,
    length: float,
    perlen: float,
    nstp: int,
    porosity: float,
    alh: float,
    advection_scheme: str,
    boundary_node_species: str | None,
    pore_velocity: float,
    mf6_executable: str | Path | None = None,
    restore_at: float | None = None,
) -> flopy.mf6.MFSimulation:
    """Build and write the MODFLOW 6 inputs and return the unrun simulation."""
    workspace = Path(workspace).expanduser().resolve()
    species = list(species)
    if len(set(species)) != len(species):
        raise ValueError("Component names must be unique")
    nxyz = ncol
    initial_fields = dict(
        zip(species, np.asarray(initial_concentrations).reshape(len(species), nxyz), strict=True)
    )
    inflow_concentrations = np.asarray(inflow_concentrations).reshape(len(species))
    if mf6_executable is None:
        mf6_executable = "mf6"
    if ncol < 2:
        raise ValueError("Two fixed heads require at least two nodes")
    delr = length / (ncol - 1 if boundary_node_species is not None else ncol)
    # Unit head drop is imposed between end-cell centres, including in test B.
    hydraulic_conductivity = pore_velocity * porosity * (ncol - 1) * delr
    simulation = flopy.mf6.MFSimulation(
        sim_name="splitting_decay",
        sim_ws=str(workspace),
        exe_name=mf6_executable,
        verbosity_level=0,
    )
    # Keep the Pitzer solution totals consistent with the initial GWT fields.
    simulation.simulation_data.float_precision = 16
    simulation.simulation_data.float_characters = 24
    periods = [(perlen, nstp, 1.0)]
    inlet_data = {0: [((0, 0, 0), 1.0, *inflow_concentrations)]}
    if restore_at is not None:
        split = round(restore_at * nstp / perlen)
        if (
            boundary_node_species is not None
            or not 0 < split < nstp
            or not np.isclose(perlen * split / nstp, restore_at, rtol=0.0, atol=1e-11)
        ):
            raise ValueError("Brine restoration requires an internal salt-column step boundary")
        periods = [(restore_at, split, 1.0), (perlen - restore_at, nstp - split, 1.0)]
        brine = [initial_fields[name][0] for name in species]
        inlet_data[1] = [((0, 0, 0), 1.0, *brine)]
    flopy.mf6.ModflowTdis(simulation, time_units="DAYS", nper=len(periods), perioddata=periods)
    gwf = flopy.mf6.ModflowGwf(simulation, modelname="gwf_model", save_flows=True)
    flow_ims = flopy.mf6.ModflowIms(
        simulation,
        pname="flow_ims",
        complexity="SIMPLE",
        outer_maximum=100,
        outer_dvclose=1e-08,
        inner_maximum=200,
        inner_dvclose=1e-09,
        rcloserecord=1e-09,
        linear_acceleration="CG",
    )
    simulation.register_ims_package(flow_ims, [gwf.name])
    discretization = dict(nlay=1, nrow=1, ncol=ncol, delr=delr, delc=1.0, top=1.0, botm=0.0)
    flopy.mf6.ModflowGwfdis(gwf, **discretization)
    flopy.mf6.ModflowGwfic(gwf, strt=np.linspace(1.0, 0.0, ncol))
    flopy.mf6.ModflowGwfnpf(
        gwf, icelltype=0, k=hydraulic_conductivity, save_specific_discharge=True
    )
    flopy.mf6.ModflowGwfsto(gwf, iconvert=0, ss=0.0, sy=0.0)
    flopy.mf6.ModflowGwfchd(
        gwf,
        pname="inlet",
        auxiliary=species,
        stress_period_data=inlet_data,
    )
    flopy.mf6.ModflowGwfchd(gwf, pname="outlet", stress_period_data=[((0, 0, ncol - 1), 0.0)])
    src_data = [((0, 0, column), 0.0) for column in range(ncol)]
    for species_index, (species_name, concentration) in enumerate(initial_fields.items()):
        gwt_name = get_gwt_model_name(species_name)
        gwt = flopy.mf6.ModflowGwt(
            simulation, modelname=gwt_name, save_flows=True, model_nam_file=f"{gwt_name}.nam"
        )
        transport_ims = flopy.mf6.ModflowIms(
            simulation,
            pname=f"{gwt_name}_ims",
            filename=f"{gwt_name}.ims",
            outer_maximum=100,
            outer_dvclose=1e-08,
            inner_maximum=200,
            inner_dvclose=1e-09,
            rcloserecord=1e-09,
            linear_acceleration="BICGSTAB",
        )
        simulation.register_ims_package(transport_ims, [gwt.name])
        flopy.mf6.ModflowGwtdis(gwt, **discretization)
        flopy.mf6.ModflowGwtic(gwt, strt=concentration)
        flopy.mf6.ModflowGwtadv(gwt, scheme=advection_scheme)
        flopy.mf6.ModflowGwtdsp(gwt, xt3d_off=True, alh=alh, ath1=0.0, diffc=0.0)
        flopy.mf6.ModflowGwtmst(gwt, porosity=porosity)
        flopy.mf6.ModflowGwtsrc(gwt, pname="SRC", maxbound=ncol, stress_period_data=src_data)
        flopy.mf6.ModflowGwtssm(gwt, sources=[("inlet", "AUX", species_name)])
        if species_name == boundary_node_species:
            flopy.mf6.ModflowGwtcnc(
                gwt,
                pname="CNC",
                maxbound=1,
                stress_period_data=[((0, 0, 0), inflow_concentrations[species_index])],
            )
        flopy.mf6.ModflowGwfgwt(
            simulation,
            exgtype="GWF6-GWT6",
            exgmnamea=gwf.name,
            exgmnameb=gwt.name,
            filename=f"{gwt_name}.gwfgwt",
        )
    simulation.write_simulation(silent=True)
    return simulation
