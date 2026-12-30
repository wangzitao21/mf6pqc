"""Opt-in, reaction-driven specific storage and specific yield for GWF-STO.

The chemistry commit sets targets. The next flow solve applies them *after*
MODFLOW has saved the previous coefficients. This also applies to the second
transport half-step in Strang splitting. An SIA iterate is not a new time step.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mf6pqc.exceptions import ConfigurationError, PropertyUpdateError
from mf6pqc.types import ArrayLike
from mf6pqc.utils import ensure_array

StorageUpdater = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[ArrayLike, ArrayLike]
]


@dataclass(frozen=True, slots=True)
class PorosityStorageUpdater:
    """Linear Ss response and a constant drainable fraction Sy/porosity.

    ss_slope is dSs/dphi in inverse model length, scalar or per cell.
    For fixed skeleton compressibility, fluid density and compressibility,
    one possible slope is rho*g*beta_water in consistent units. Calibrate
    this coefficient for the application. Sy/phi is a modelling assumption.
    A custom callable with the same four inputs may replace both relations.
    """

    ss_slope: ArrayLike

    def __call__(self, phi0, phi, ss0, sy0):
        slope = ensure_array(phi.size, "ss_slope", self.ss_slope)
        return ss0 + slope * (phi - phi0), sy0 * (phi / phi0)


class StorageFeedback:
    """Maintain separate reference, reaction-end and flow-applied fields."""

    def __init__(self, sim):
        api = sim.modflow_api
        model = sim.flow_model_name
        available = set(api.get_input_var_names())

        def sto(name):
            address = api.get_var_address(name, model, "STO")
            if address not in available:
                raise ConfigurationError(
                    f"Storage feedback requires GWF-STO and an API exposing {address}"
                )
            return api.get_value_ptr(address)

        if not sto("INUNIT")[0]:
            raise ConfigurationError("Storage feedback requires an active GWF-STO package")
        if sto("INTVS")[0]:
            raise ConfigurationError(
                "Use either MF6PQC storage feedback or an external TVS6 schedule for this model"
            )
        csub = api.get_var_address("INUNIT", model, "CSUB")
        if sim.update_specific_storage and csub in available and api.get_value_ptr(csub)[0]:
            raise ConfigurationError("CSUB requires zero STO specific storage")
        self.solution = int(api.get_value_ptr(api.get_var_address("IDSOLN", model))[0])
        self.period = api.get_value_ptr(api.get_var_address("KPER", "TDIS"))
        self.step = api.get_value_ptr(api.get_var_address("KSTP", "TDIS"))
        self.last_step = None
        self.updater = sim.storage_updater
        self.phi0 = sim.porosity.copy()
        self.ss = sto("SS")
        self.sy = sto("SY")
        convertible = sto("ICONVERT") != 0
        if any(a.shape != (sim.nxyz,) for a in (self.ss, self.sy, convertible)):
            raise ConfigurationError("GWF-STO fields must match the reaction grid")
        # STORAGECOEFFICIENT inputs are dimensionless. The user law and all
        # exported Ss fields consistently use specific storage (1/length).
        self.factor = sim.cell_thick.copy() if sto("ISTOR_COEF")[0] else 1.0
        self.ss0 = self.ss / self.factor
        self.sy0 = self.sy.copy()
        self.masks = {}
        if sim.update_specific_storage:
            self.masks["ss"] = sim.porosity_update_mask.copy()
        if sim.update_specific_yield:
            if not np.any(convertible & sim.porosity_update_mask):
                raise ConfigurationError(
                    "Sy feedback requires a reactive STO cell with ICONVERT > 0"
                )
            self.masks["sy"] = convertible & sim.porosity_update_mask
        self.target = {key: getattr(self, key + "0").copy() for key in self.masks}
        self.used = self.target.copy()
        self.previous = {}
        for key, values in self.target.items():
            self._validate(key, values, self.phi0)
        # STO allocates OLDSS/OLDSY at the first stress period. Enabling
        # integration before that call includes the capacity-change terms in
        # both the matrix and the native STO-SS / STO-SY budgets.
        sto("INTEGRATECHANGES")[0] = 1

    def _validate(self, key, values, phi):
        mask = self.masks[key]
        if not np.all(np.isfinite(values[mask])) or np.any(values[mask] < 0):
            raise PropertyUpdateError(f"{key} must be finite and nonnegative")
        if key == "sy" and np.any(values[mask] > phi[mask] + 1e-14):
            raise PropertyUpdateError("Specific yield cannot exceed porosity in an updated cell")

    def update(self, phi):
        """Evaluate once per chemistry commit, against the original STO data."""
        ss, sy = self.updater(self.phi0.copy(), phi.copy(), self.ss0.copy(), self.sy0.copy())
        proposed = {}
        for key, mask in self.masks.items():
            values = ensure_array(phi.size, key, ss if key == "ss" else sy)
            values[~mask] = getattr(self, key + "0")[~mask]
            self._validate(key, values, phi)
            proposed[key] = values
        self.target = proposed

    def apply(self, sim, solution):
        """Called immediately after prepare_solve, before the first solve call."""
        if solution != self.solution:
            return
        step = (int(self.period[0]), int(self.step[0]))
        if step != self.last_step:
            self.previous, self.used = self.used, self.target.copy()
            self.last_step = step
        api = sim.modflow_api
        for key, mask in self.masks.items():
            # A repeated prepare_solve in a Picard loop may have recopied
            # today's parameters into OLDSS/OLDSY. Keep the true step start.
            address = api.get_var_address("OLD" + key.upper(), sim.flow_model_name, "STO")
            old = api.get_value_ptr(address)
            factor = self.factor if key == "ss" else 1.0
            old[mask] = (self.previous[key] * factor)[mask]
            getattr(self, key)[mask] = (self.used[key] * factor)[mask]

    def fields(self):
        for key in self.masks:
            yield key, self.target[key]
            yield key + "_used", self.used[key]


def prepare_storage(sim):
    if getattr(sim, "update_specific_storage", False) or getattr(
        sim, "update_specific_yield", False
    ):
        sim.storage_feedback = StorageFeedback(sim)
        for key, values in sim.storage_feedback.fields():
            setattr(sim.history, "results_" + key, [values.copy()])


def update_storage(sim, porosity):
    if (binding := getattr(sim, "storage_feedback", None)) is not None:
        binding.update(porosity)


def apply_storage(sim, solution_id):
    if (binding := getattr(sim, "storage_feedback", None)) is not None:
        binding.apply(sim, solution_id)
