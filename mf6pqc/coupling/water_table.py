"""Mobile pore-water accounting for convertible GWF cells in matrix SIA.

MF6 6.8 MST uses W_n* = W_(n+1) + dt (STRGSS + STRGSY) for its
old aqueous term. The old *mobile* inventory may differ, including at
moving CHD boundaries or when Sy differs from porosity. Supply exactly
that difference through SRC. No pre-existing solute is assumed in newly
flooded pores. On complete drying the local dissolved inventory is parked
until rewetting. This is a saturated-zone model, not vadose-zone transport.
"""

from __future__ import annotations

import numpy as np

from mf6pqc.exceptions import ConfigurationError, CouplingError


def initial_saturation(head, top, bottom, convertible, smoothing=0.0):
    """Fraction of cell thickness below the initial head (NPF starts SAT at 1)."""
    if not 0 <= smoothing < 0.5 or not np.all(np.isfinite(head)):
        raise ConfigurationError("Invalid NPF initial head or saturation smoothing")
    x = np.clip((head - bottom) / (top - bottom), 0.0, 1.0)
    if smoothing:
        # Same piecewise quadratic thickness smoothing as GWF Newton.
        a = 1.0 / (1.0 - smoothing)
        x = np.where(
            x < smoothing,
            0.5 * a * x * x / smoothing,
            np.where(
                x > 1.0 - smoothing,
                1.0 - 0.5 * a * (1.0 - x) ** 2 / smoothing,
                a * x + 0.5 * (1.0 - a),
            ),
        )
    return np.where(convertible, x, 1.0)


class WaterTable:
    """Persistent state changes only on acceptance of the entire coupling step."""

    def __init__(self, sim, state, volume, convertible, model):
        api = sim.modflow_api
        ptr = api.get_value_ptr
        gwf = sim.flow_model_name.upper()
        npf = gwf + "/" + sim.npf_package_name.upper() + "/"
        self.gwf_active = ptr(gwf + "/IBOUND")
        self.sat = ptr(model + "/FMI/GWFSAT")
        self.volume = volume
        self.flux = []
        variables = set(api.get_input_var_names())
        for key in ("STRGSS", "STRGSY"):
            flag = ptr(model + "/FMI/IGWF" + key)
            if flag[0]:
                address = gwf + "/STO/" + key
                if address not in variables or ptr(address).size != sim.nxyz:
                    raise ConfigurationError("Cannot reconcile GWT storage with " + address)
                self.flux.append(ptr(address))
        smooth = float(ptr(npf + "SATOMEGA")[0]) if ptr(npf + "INEWTON")[0] else 0.0
        self.initial = initial_saturation(
            ptr(gwf + "/X"), sim.top_arr, sim.botm_arr, convertible, smooth
        )
        self.start = self.initial.copy()
        self.current = self.start.copy()
        self.dry = np.zeros(sim.nxyz, dtype=bool)
        self.parked = np.zeros((sim.ncomps, sim.nxyz))
        self.correction = np.zeros_like(self.parked)
        self.trial_parked = np.zeros_like(self.parked)
        self.state = state
        self.sim = sim

    def initialize(self):
        self.sim.saturation[:] = self.start
        self.sim.phreeqc_rm.SetSaturation(self.start)
        initial = np.array([v["ptr"] for v in self.state.concentration_variables.values()])
        initial[:, self.start == 0] = 0.0
        self.sim.phreeqc_rm.SetConcentrations(initial.ravel())
        self.sim.results_saturation = [self.start.copy()]
        self.state.mobile_water_volume = self.volume * self.sim.porosity * self.start
        self.state.dry_inventory = self.parked
        self.state.storage_correction = self.correction

    def prepare(self, old, dt):
        sim = self.sim
        self.current[:] = self.sat
        self.current[self.gwf_active == 0] = 0.0
        if not np.all(np.isfinite(self.current)) or np.any(
            (self.current < 0.0) | (self.current > 1.0)
        ):
            raise CouplingError("Invalid GWF saturation after the flow solve")
        self.dry[:] = self.current == 0.0
        old_water = self.volume * sim.porosity * self.start
        effective = self.volume * sim.porosity * self.current
        for flux in self.flux:
            effective += dt * flux
        if not np.all(np.isfinite(effective)):
            raise CouplingError("Non-finite MST storage volume")
        self.trial_parked.fill(0.0)
        self.trial_parked[:, self.dry] = (
            self.parked[:, self.dry] + old[:, self.dry] * old_water[self.dry]
        )
        self.correction[:] = (old * (old_water - effective) + self.parked) / dt
        self.correction[:, self.dry] = 0.0
        sim.phreeqc_rm.SetSaturation(self.current)

    def check(self, ibound, imposed, nodes):
        if not np.array_equal(ibound == 0, self.dry):
            raise CouplingError(
                "GWT dry mask differs from saturated thickness; "
                "check dry-cell treatment and inactive flow cells"
            )
        if np.any(self.dry[nodes] & (imposed != 0)):
            raise CouplingError("Imposed mass source in a dry cell")
        if np.any((ibound < 0) & self.dry):
            raise CouplingError("Prescribed concentration in a dry cell")

    def accept(self, diag):
        diag.update(
            min_saturation=float(self.current.min()),
            max_saturation=float(self.current.max()),
            dry_cells=int(self.dry.sum()),
            rewetted_cells=int(np.sum((self.start == 0) & ~self.dry)),
            max_storage_correction_rate=float(np.max(abs(self.correction))),
            storage_correction_rate=self.correction.sum(axis=1).tolist(),
            dry_inventory=self.trial_parked.sum(axis=1).tolist(),
        )
        if self.dry.any():
            diag.update(
                dry_nodes=np.flatnonzero(self.dry).tolist(),
                dry_inventory_by_cell=self.trial_parked[:, self.dry].tolist(),
            )
        self.start[:] = self.current
        self.sim.saturation[:] = self.start
        self.parked[:] = self.trial_parked

    def restore(self):
        self.current[:] = self.start
        self.dry[:] = self.start == 0.0
        self.sim.phreeqc_rm.SetSaturation(self.start)
