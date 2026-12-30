"""Step-local BUY iteration for accelerated sequential reactive transport.

Each trial starts at the same hydraulic and chemical time level. A trial
may solve GWF/GWT, but may never advance TDIS, update K or consume minerals.
The caller commits the returned endpoint once. Densities are in kg/m³.
"""

from __future__ import annotations

import numpy as np

from mf6pqc.constants import DENSITY_SCALE
from mf6pqc.exceptions import ConvergenceError
from mf6pqc.properties import get_calculated_density


def mix_native_density(sim, state, mixer):
    """Predict the next native Picard trial from the last feasible (q, rho)."""
    # Fit in concentration increments and kg/L. In the raw units, a large
    # cell or the kg/m3 density block would dominate the least-squares fit.
    scale = np.tile(state.current_dt / state.mobile_water_volume, sim.ncomps)
    source = state.feasible_rates * scale
    increment = sim.sia_source_relaxation * state.source_difference * scale
    if state.hold_density:
        trial = mixer.advance(source, increment, restart_on_rejection=True)
        state.source_rates[:] = trial / scale
        return
    point = np.r_[source, state.previous_density / DENSITY_SCALE]
    change = np.r_[
        increment,
        sim.sia_density_relaxation * state.density_difference / DENSITY_SCALE,
    ]
    trial = mixer.advance(point, change, restart_on_rejection=True)
    rho = trial[scale.size :] * DENSITY_SCALE
    if not np.all(np.isfinite(trial)) or np.any(rho <= 0.0):
        # Leave the ordinary relaxed source and density updates in force.
        mixer.history.clear()
        return
    state.source_rates[:] = trial[: scale.size] / scale
    state.density_predictor = rho


def refresh_initial_density(sim, state):
    """Use the same native density evaluator for the first and subsequent steps."""
    rm = sim.phreeqc_rm
    rm.StateSave(4)
    try:
        rm.SetTimeStep(0.0)
        rm.RunCells()
        dry = sim.saturation == 0
        state.previous_density[:] = get_calculated_density(
            sim, dry=dry, previous=state.previous_density
        )
        state.candidate_density[:] = state.previous_density
        if sim.if_update_porosity_K:
            sim.k_update_density_prev = state.previous_density / 1000.0
    finally:
        try:
            rm.StateApply(4)
        finally:
            rm.StateDelete(4)


def _trial_density(sim, water=None, previous=None):
    # Read the private trial, without publishing any of its selected output.
    selected = None
    if not sim.use_phreeqc_calculated_density:
        selected = np.asarray(sim.phreeqc_rm.GetSelectedOutput()).reshape(-1, sim.nxyz)
    if water is not None and water.dry.any():
        return get_calculated_density(sim, selected=selected, dry=water.dry, previous=previous)
    return get_calculated_density(sim, selected=selected)


def solve_density(sim, state, transport, trial):
    """Iterate rho -> GWF -> inner reactive transport -> PHREEQC rho."""
    opts = sim.config.sia
    rho = state.previous_density.copy()
    previous = None
    omega = opts.density_relaxation
    sweeps = []
    residuals = []
    limiter_counts = {}
    guess = None
    with transport.trial_state() as restore:
        for k in range(opts.density_max_iterations):
            if k:
                restore()
            endpoint = trial(rho, guess)
            diag = endpoint.diagnostics
            for name in ("tvd_iterations", "tvd_predictions", "tvd_native_checks"):
                if name in diag:
                    limiter_counts[name] = limiter_counts.get(name, 0) + diag[name]
            sweeps.append(diag["iterations"])
            new = _trial_density(sim, transport.water, rho)
            diff = new - rho
            residuals.append(float(np.max(abs(diff))))
            scale = opts.absolute_tolerance + opts.relative_tolerance * np.maximum(
                abs(rho), abs(new)
            )
            if residuals[-1] <= opts.density_tolerance and np.all(abs(diff) <= scale):
                diag.update(limiter_counts)
                diag.update(
                    density_iterations=k + 1,
                    density_residual=residuals[-1],
                    initial_density_residual=residuals[0],
                    iterations=sum(sweeps),
                    max_inner_iterations=max(sweeps),
                    density_relaxation=float(omega),
                    min_density=float(new.min()),
                    max_density=float(new.max()),
                )
                np.copyto(state.density_difference, diff)
                np.copyto(state.candidate_density, new)
                np.copyto(state.previous_density, new)
                return endpoint
            # Damped vector Aitken acceleration. Reassemble transport on the
            # next trial even when this update is small: convergence is always
            # measured with the unrelaxed density discrepancy above.
            if previous is not None:
                change = diff - previous
                denom = change @ change
                if denom > 0:
                    estimate = -omega * (previous @ change) / denom
                    if np.isfinite(estimate):
                        omega = float(np.clip(estimate, 0.1 * opts.density_relaxation, 1.0))
            previous = diff
            # Predictor only: both storage and reaction inventories still
            # refer to the original step, not the preceding density trial.
            guess = endpoint.concentrations.T
            rho = rho + omega * diff
        raise ConvergenceError(
            f"BUY density Picard iteration failed after {len(sweeps)} flow solves "
            f"at step {state.logical_step + 1}: {residuals[-1]:g} kg/m3 "
            f"(tolerance {opts.density_tolerance:g})"
        )
