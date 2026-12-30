"""Source-based sequential iterative (SIA) coupling."""

from __future__ import annotations

import logging
import time

import numpy as np

from mf6pqc.backends import initialize_modflow6, solve_prepared_modflow
from mf6pqc.constants import MIN_TIME_STEP
from mf6pqc.coupling.common import (
    SIACouplingState,
    _record_solver_failure,
    advance_to_end,
    allocate_concentration_buffers,
    build_nonnegative_slices,
    build_species_slices,
    build_time_step_schedule,
    cache_basic_geometry,
    cache_concentration_variables,
    cache_solution_iterations,
    cache_source_variables,
    commit_reaction_concentrations,
    finalize_results,
    get_calculated_density,
    get_coupling_time_step,
    read_concentrations_from_modflow,
    run_reaction_step,
    save_time_step_results,
    synchronize_phreeqcrm_solution,
    update_selected_output,
    validate_setup,
    write_concentrations_to_modflow,
)
from mf6pqc.exceptions import BackendError, ConfigurationError, ConvergenceError, CouplingError
from mf6pqc.feedback import (
    prepare_feedback,
    update_medium_properties,
    write_conductivity_for_step,
)
from mf6pqc.storage import apply_storage
from mf6pqc.utils import get_gwt_model_name

_logger = logging.getLogger(__name__)


def cache_cell_volume(sim, gwt_model_name: str) -> np.ndarray:
    """Return bulk cell volumes from one GWT discretization."""
    api = sim.modflow_api
    area = np.asarray(
        api.get_value_ptr(api.get_var_address("AREA", gwt_model_name, "DIS")),
        dtype=float,
    ).ravel()
    top = np.asarray(
        api.get_value_ptr(api.get_var_address("TOP", gwt_model_name, "DIS")),
        dtype=float,
    ).ravel()
    bottom = np.asarray(
        api.get_value_ptr(api.get_var_address("BOT", gwt_model_name, "DIS")),
        dtype=float,
    ).ravel()
    if not (area.size == top.size == bottom.size == sim.nxyz):
        raise BackendError("GWT cell geometry does not match nxyz")
    volume = area * (top - bottom)
    if not np.all(np.isfinite(volume)) or np.any(volume <= 0.0):
        raise BackendError("GWT contains non-positive or non-finite cell volumes")
    return volume


def build_sia_state(sim) -> SIACouplingState:
    """Create all runtime buffers and live pointers for SIA."""
    concentration_variables = cache_concentration_variables(
        sim.modflow_api, sim.components, sim.nxyz
    )
    current_k11 = prepare_feedback(sim)
    solution_iterations = cache_solution_iterations(sim.modflow_api)
    transported, reacted = allocate_concentration_buffers(sim.nxyz, sim.ncomps)
    reaction_input = np.empty_like(transported)
    previous_time = np.zeros_like(transported)
    previous_iteration = np.zeros_like(transported)
    source_rates = np.zeros_like(transported)
    candidate_source_rates = np.zeros_like(transported)
    species_slices = build_species_slices(sim.nxyz, sim.ncomps)
    source_variables = cache_source_variables(sim.modflow_api, sim.components, sim.nxyz)
    api = sim.modflow_api
    for component, info in source_variables.items():
        model = get_gwt_model_name(component)
        for name in ("NODELIST", "NBOUND"):
            info[name] = api.get_value_ptr(api.get_var_address(name, model, "SRC"))
        info["IBOUND"] = api.get_value_ptr(api.get_var_address("IBOUND", model))
    flow_id = int(api.get_value_ptr(api.get_var_address("IDSOLN", sim.flow_model_name))[0])
    assignments = [
        int(api.get_value_ptr(api.get_var_address("IDSOLN", get_gwt_model_name(c)))[0])
        for c in sim.components
    ]
    reuse_flow = not sim.if_update_density and flow_id not in assignments
    predictors = {
        sid: info["address"]
        for sid, info in zip(assignments, concentration_variables.values(), strict=True)
        if sid != flow_id and assignments.count(sid) == 1
    }
    if sim.if_update_density and flow_id not in assignments:
        predictors[flow_id] = sim.head_addr
    bulk_volume = cache_cell_volume(sim, get_gwt_model_name(sim.components[0]))
    previous_density = get_calculated_density(sim) if sim.if_update_density else None
    candidate_density = previous_density.copy() if previous_density is not None else None
    return SIACouplingState(
        concentration_variables=concentration_variables,
        species_slices=species_slices,
        nonnegative_slices=build_nonnegative_slices(
            sim.components, species_slices, sim.signed_components
        ),
        transported=transported,
        reaction_input=reaction_input,
        reacted=reacted,
        previous_time_concentrations=previous_time,
        previous_iteration_concentrations=previous_iteration,
        source_rates=source_rates,
        candidate_source_rates=candidate_source_rates,
        concentration_difference=np.empty_like(transported),
        coupling_difference=np.empty_like(transported),
        source_difference=np.empty_like(transported),
        solution_iterations=solution_iterations,
        source_variables=source_variables,
        flow_id=flow_id,
        predictor_addresses=predictors,
        reuse_flow=reuse_flow,
        accelerate=sim.config.sia.accelerate,
        feasible_rates=np.zeros_like(transported),
        bulk_cell_volume=bulk_volume,
        mobile_water_volume=bulk_volume * sim.porosity * sim.saturation,
        current_time=float(sim.modflow_api.get_current_time()),
        end_time=float(sim.modflow_api.get_end_time()),
        logical_step=0,
        current_k11=current_k11,
        previous_density=previous_density,
        candidate_density=candidate_density,
        density_difference=(
            np.zeros_like(previous_density) if previous_density is not None else None
        ),
        picard_iteration=0,
        time_step_schedule=build_time_step_schedule(sim.modflow_api),
    )


def _map_sources(state):
    """SRC input order is a package property, not necessarily GWT cell order."""
    n = state.bulk_cell_volume.size
    masks = []
    for component, info in state.source_variables.items():
        if "NODELIST" not in info:
            continue
        nodes = np.asarray(info["NODELIST"], dtype=int).ravel() - 1
        if info["NBOUND"][0] != n or not np.array_equal(np.sort(nodes), np.arange(n)):
            raise ConfigurationError(f"SIA SRC for {component} must cover each cell exactly once")
        info["order"] = None if np.array_equal(nodes, np.arange(n)) else nodes
        # Retain the imposed solute load separately from the Picard unknown.
        info["imposed"] = info["ptr"].copy()
        masks.append(np.asarray(info["IBOUND"]).ravel() < 0)
    if masks:
        fixed = np.concatenate(masks)
        state.fixed = fixed if fixed.any() else None
        state.reservoir_transfer = np.zeros_like(state.transported) if fixed.any() else None


def restore_concentrations(state: SIACouplingState) -> None:
    """Restore GWT concentrations to the previous time level."""
    for index, info in enumerate(state.concentration_variables.values()):
        pointer = info["ptr"]
        block = state.species_slices[index]
        fixed = getattr(state, "fixed", None)
        np.copyto(
            pointer.ravel(),
            state.previous_time_concentrations[block],
            where=True if fixed is None else ~fixed[block],
        )


def apply_sia_sources(sim, state: SIACouplingState) -> None:
    """Write reaction and optional pure-water-sink source rates to GWT."""
    has_water_only_sinks = getattr(sim, "has_water_only_sinks", None)
    if has_water_only_sinks is None:
        has_water_only_sinks = bool(np.any(sim.water_only_sink_rates > 0.0))
    for index, component in enumerate(sim.components):
        species_slice = state.species_slices[index]
        info = state.source_variables[component]
        pointer = info["ptr"]
        rates = state.source_rates[species_slice]
        water = getattr(state, "water_table", None)
        if water is not None:
            rates = rates + water.correction[index] * (info["IBOUND"] > 0)
        if component != "H2O" and has_water_only_sinks:
            concentration = np.asarray(state.concentration_variables[component]["ptr"]).ravel()
            rates = rates + sim.water_only_sink_rates * concentration
        order = info.get("order")
        pointer[:] = rates if order is None else rates[order]
        if "imposed" in info:
            pointer += info["imposed"]


def solve_modflow_picard(sim, state: SIACouplingState) -> None:
    """Solve every MODFLOW solution for one SIA Picard iterate."""
    verified = getattr(state, "verified_transport", None)
    for solution_id, iteration_pointer in state.solution_iterations.items():
        if (
            state.picard_iteration
            and (getattr(state, "reuse_flow", False) or getattr(state, "hold_density", False))
            and solution_id == state.flow_id
        ):
            # At fixed density the hydraulic state is unchanged. Only the
            # component sources need another solve.
            continue
        sim.modflow_api.prepare_solve(solution_id)
        apply_storage(sim, solution_id)
        apply_sia_sources(sim, state)
        if (
            sim.if_update_density
            and solution_id == getattr(state, "flow_id", 1)
            and state.candidate_density is not None
        ):
            if getattr(state, "density_predictor", None) is not None:
                state.previous_density[:] = state.density_predictor
                state.density_predictor = None
            else:
                state.previous_density = (
                    1.0 - sim.sia_density_relaxation
                ) * state.previous_density + sim.sia_density_relaxation * state.candidate_density
            sim.density_ptr[:] = state.previous_density
        if verified is not None and solution_id in verified.ids:
            if state.picard_iteration:
                # prepare_solve has already copied the step-start field to
                # XOLD. Only use the last GWT solution as an IMS initial guess.
                i = verified.ids.index(solution_id)
                np.copyto(
                    verified.ptrs[i],
                    state.previous_iteration_concentrations[state.species_slices[i]],
                    where=verified.ibounds[i] > 0,
                )
            verified.solve(solution_id)
        else:
            maximum = int(iteration_pointer[0])
            predictors = getattr(state, "predictor_addresses", None) or {}
            converged, iterations = solve_prepared_modflow(
                sim.modflow_api, solution_id, maximum, predictor_address=predictors.get(solution_id)
            )
            if not converged:
                _record_solver_failure(sim, solution_id, iterations, picard=True)
                raise ConvergenceError(f"SIA requires converged MODFLOW solution {solution_id}")
        if (
            verified is not None
            and solution_id == state.flow_id
            and not np.array_equal(sim.density_ptr, state.previous_density)
        ):
            raise ConvergenceError("BUY overwrote the native SIA trial density")
        water = getattr(state, "water_table", None)
        if water is not None and solution_id == state.flow_id:
            water.prepare(
                state.previous_time_concentrations.reshape(sim.ncomps, sim.nxyz), state.current_dt
            )
            if water.dry.any():
                raise CouplingError(
                    "Full native chemistry requires wet cells; "
                    "dry-cell inventory tracking requires accelerated TST"
                )
            state.mobile_water_volume = state.bulk_cell_volume * sim.porosity * water.current


def build_reaction_input(state: SIACouplingState, dt: float) -> None:
    """Remove the preceding Picard source: C_base = C_transport - q * dt / V_water."""
    if dt <= MIN_TIME_STEP:
        raise CouplingError(f"SIA received a non-positive reaction step: {dt}")
    if not np.all(np.isfinite(state.mobile_water_volume)) or np.any(
        state.mobile_water_volume <= 0.0
    ):
        raise CouplingError("SIA mobile-water volumes must be finite and positive")
    np.multiply(state.source_rates, dt, out=state.source_difference)
    correction = state.source_difference.reshape(-1, state.mobile_water_volume.size)
    correction /= state.mobile_water_volume
    np.subtract(state.transported, state.source_difference, out=state.reaction_input)


def update_sources(sim, state: SIACouplingState, dt: float) -> None:
    """Relax the source update while retaining the unrelaxed convergence residual."""
    relaxation = sim.sia_source_relaxation
    if dt <= MIN_TIME_STEP:
        state.source_rates.fill(0.0)
        state.candidate_source_rates.fill(0.0)
        state.source_difference.fill(0.0)
        np.subtract(
            state.reacted,
            state.transported,
            out=state.coupling_difference,
        )
        apply_sia_sources(sim, state)
        return
    np.subtract(state.reacted, state.reaction_input, out=state.candidate_source_rates)
    calculated = state.candidate_source_rates.reshape(-1, state.mobile_water_volume.size)
    calculated *= state.mobile_water_volume / dt
    np.subtract(state.candidate_source_rates, state.source_rates, out=state.source_difference)
    np.subtract(
        state.reacted,
        state.transported,
        out=state.coupling_difference,
    )
    state.source_rates += relaxation * state.source_difference
    apply_sia_sources(sim, state)


def update_sources_from_instantaneous_rates(
    sim, state: SIACouplingState, target_time: float
) -> None:
    """Evaluate rate(components, C, time) -> dC/dt at the transport endpoint.

    C is a read-only (component, cell) array; rates use model-time units.
    The callback must be stateless and return instantaneous, not integrated, rates."""
    evaluator = sim.sia_rate_evaluator
    concentrations = state.transported.reshape(sim.ncomps, sim.nxyz).copy()
    concentrations.setflags(write=False)
    try:
        evaluated = evaluator(tuple(sim.components), concentrations, float(target_time))
    except Exception as exc:
        raise CouplingError("sia_rate_evaluator failed") from exc
    rates = np.asarray(evaluated, dtype=float)
    expected_shape = (sim.ncomps, sim.nxyz)
    if rates.shape != expected_shape:
        raise CouplingError(
            f"sia_rate_evaluator returned shape {rates.shape}; expected {expected_shape}"
        )
    if not np.all(np.isfinite(rates)):
        raise CouplingError("sia_rate_evaluator returned non-finite rates")

    candidate = state.candidate_source_rates.reshape(expected_shape)
    np.multiply(rates, state.mobile_water_volume, out=candidate)
    if getattr(state, "fixed", None) is not None:
        fixed = state.fixed
        state.reservoir_transfer[fixed] = -state.candidate_source_rates[fixed] * state.current_dt
        state.candidate_source_rates[fixed] = 0.0
    np.subtract(
        state.candidate_source_rates,
        state.source_rates,
        out=state.source_difference,
    )
    np.copyto(state.reacted, state.transported)
    state.coupling_difference.fill(0.0)
    state.source_rates += sim.sia_source_relaxation * state.source_difference
    apply_sia_sources(sim, state)


def _density_converged(sim, state):
    """Compare the actual PHREEQC density with the density used by BUY."""
    scale = np.maximum(np.abs(state.candidate_density), np.abs(state.previous_density))
    limit = np.minimum(
        getattr(sim, "sia_density_tolerance", np.inf), sim.sia_atol + sim.sia_rtol * scale
    )
    return bool(np.all(np.abs(state.density_difference) <= limit))


def check_picard_convergence(sim, state: SIACouplingState) -> bool:
    """Check iterate change, transport-reaction closure, and source residual."""
    np.subtract(
        state.transported,
        state.previous_iteration_concentrations,
        out=state.concentration_difference,
    )
    np.abs(state.concentration_difference, out=state.concentration_difference)
    if state.picard_iteration == 0:
        return False
    iteration_ok = np.all(
        state.concentration_difference <= sim.sia_atol + sim.sia_rtol * np.abs(state.transported)
    )
    if not iteration_ok:
        return False

    coupling_scale = np.maximum(np.abs(state.transported), np.abs(state.reacted))
    coupling_ok = np.all(
        np.abs(state.coupling_difference) <= sim.sia_atol + sim.sia_rtol * coupling_scale
    )
    if not coupling_ok:
        return False

    if state.density_difference is not None and not _density_converged(sim, state):
        return False

    absolute_rate_tolerance = sim.sia_atol * state.mobile_water_volume / state.current_dt
    difference = state.source_difference.reshape(-1, state.mobile_water_volume.size)
    candidate = state.candidate_source_rates.reshape(difference.shape)
    scale = np.maximum(np.abs(candidate), np.abs(candidate - difference))
    return bool(np.all(np.abs(difference) <= absolute_rate_tolerance + sim.sia_rtol * scale))


def picard_residual_summary(state: SIACouplingState) -> dict[str, float]:
    """Return compact absolute residual diagnostics for the current iterate."""
    summary = {
        "max_iteration_concentration": float(np.max(np.abs(state.concentration_difference))),
        "max_transport_reaction_closure": float(np.max(np.abs(state.coupling_difference))),
        "max_source_rate": float(np.max(np.abs(state.source_difference))),
    }
    if state.density_difference is not None:
        summary["max_density"] = float(np.max(np.abs(state.density_difference)))
    return summary


def _feasible_trial(sim, state, values):
    """Backtrack the *source*, never overwrite the concentration or residual."""
    if not np.all(np.isfinite(values)):
        raise ConvergenceError("Non-finite SIA trial concentrations")
    blocks = getattr(state, "nonnegative_slices", None)
    if blocks is None:
        blocks = build_nonnegative_slices(
            sim.components, state.species_slices, sim.signed_components
        )
    if not any(np.any(values[b] < 0) for b in blocks):
        if getattr(state, "feasible_rates", None) is not None:
            np.copyto(state.feasible_rates, state.source_rates)
        return True
    prior = getattr(state, "feasible_rates", None)
    if prior is None or np.array_equal(prior, state.source_rates):
        raise ConvergenceError("Negative SIA reaction input even at the base source; refine TDIS")
    # In an instantaneous-rate solve a downstream sink can be too large
    # after upstream cells consume solute. A global line search can stall
    # on that cell's zero-concentration boundary. Back off its entire local
    # rate vector together, retaining the upstream correction and local
    # stoichiometry. GWT must solve again before the next rate evaluation.
    sinks = None
    if getattr(sim, "sia_rate_evaluator", None) is not None:
        sinks = np.zeros_like(values, dtype=bool)
        for block in blocks:
            sinks[block] = (values[block] < 0) & (state.source_rates[block] < 0)
    if sinks is not None and sinks.any():
        rates = state.source_rates.reshape(-1, state.mobile_water_volume.size)
        rates[:, sinks.reshape(rates.shape).any(axis=0)] *= 0.5
    else:
        state.source_rates[:] = (state.source_rates + prior) * 0.5
    state.cutbacks += 1
    if state.cutbacks > 40:
        raise ConvergenceError("SIA could not find admissible sources; refine TDIS")
    return False


def run_picard_iteration(
    sim, state: SIACouplingState, reaction_start_time: float, dt: float
) -> bool:
    """Execute one source-correction Picard iteration."""
    restore_concentrations(state)
    solve_modflow_picard(sim, state)
    read_concentrations_from_modflow(
        state.concentration_variables, state.species_slices, state.transported
    )
    # Keep CT exactly as solved by GWT, even for a negative trial iterate.
    if sim.sia_rate_evaluator is not None:
        if not _feasible_trial(sim, state, state.transported):
            return False
        update_sources_from_instantaneous_rates(sim, state, reaction_start_time + dt)
    else:
        build_reaction_input(state, dt)
        if not _feasible_trial(sim, state, state.reaction_input):
            return False
        sim.phreeqc_rm.StateApply(1)
        if getattr(state, "water_table", None) is not None:
            sim.phreeqc_rm.SetSaturation(state.water_table.current)
        if getattr(state, "tighter_kinetics", None):
            sim.phreeqc_rm.RunString(True, False, False, state.tighter_kinetics)
        run_reaction_step(sim, state.reaction_input, state.reacted, reaction_start_time, dt)
        fixed = getattr(state, "fixed", None)
        if fixed is not None:
            # A prescribed reservoir supplies/removes the reaction transfer.
            # Retain the actual reacted solid state and account for the exchange.
            volume = np.tile(state.mobile_water_volume, sim.ncomps)
            state.reservoir_transfer[fixed] = (
                state.transported[fixed] - state.reacted[fixed]
            ) * volume[fixed]
            state.reacted[fixed] = state.transported[fixed]
        if sim.if_update_density:
            if not sim.use_phreeqc_calculated_density:
                update_selected_output(sim)
            state.candidate_density = get_calculated_density(sim)
            np.subtract(
                state.candidate_density,
                state.previous_density,
                out=state.density_difference,
            )
        update_sources(sim, state, dt)
    if check_picard_convergence(sim, state):
        # CT is a trial field. Compare it unmodified, including tiny negative
        # iterates near depletion. Only the admissible chemistry endpoint is
        # committed, and only when its discrepancy from raw CT passes.
        if any(
            np.any(state.reacted[b] < 0) for b in getattr(state, "nonnegative_slices", ()) or ()
        ):
            raise ConvergenceError("The SIA reaction endpoint contains a negative total")
        # The two endpoints agree to tolerance.  Commit the chemistry endpoint
        # so GWT and PhreeqcRM start the next logical step from one state.
        write_concentrations_to_modflow(
            state.concentration_variables,
            state.species_slices,
            state.reacted,
        )
        return True
    np.copyto(state.previous_iteration_concentrations, state.transported)
    return False


def run_picard_loop(sim, state: SIACouplingState, reaction_start_time: float, dt: float) -> int:
    """Iterate transport/reaction source correction to configured tolerances."""
    # Each prepare_solve copies X to XOLD. Transient flow must start from
    # the same hydraulic state on every Picard trial, just as GWT does.
    storage = getattr(sim, "storage_feedback", None)
    restore_head = (
        storage is not None or getattr(sim, "head_addr", None) is not None
    ) and not getattr(state, "reuse_flow", False)
    if restore_head:
        head = sim.modflow_api.get_value_ptr(sim.head_addr)
        initial_head = head.copy()
    accelerate = getattr(state, "accelerate", False)
    mixer = None
    held = 0
    if getattr(state, "verified_transport", None) is not None:
        state.hold_density = False
    if accelerate and getattr(state, "verified_transport", None) is not None:
        from mf6pqc.coupling.density_picard import mix_native_density
        from mf6pqc.coupling.sia_mass_action import _Mixing

        if sim.config.sia.native_density_depth:
            mixer = _Mixing(depth=sim.config.sia.native_density_depth)
    last_residual = previous_update = None
    for iteration in range(sim.sia_max_iterations):
        state.picard_iteration = iteration
        cutbacks = state.cutbacks
        if mixer is not None and state.hold_density:
            held += 1
        elif iteration and restore_head:
            head[:] = initial_head
        if run_picard_iteration(sim, state, reaction_start_time, dt):
            count = iteration + 1
            sim.sia_diagnostics.append(
                {
                    "time_days": float(reaction_start_time + dt),
                    "iterations": count,
                    "converged": True,
                    **picard_residual_summary(state),
                }
            )
            if getattr(state, "verified_transport", None) is not None:
                sim.sia_diagnostics[-1].update(
                    density_iterations=count - held,
                    density_reuses=held,
                    density_residual=sim.sia_diagnostics[-1]["max_density"],
                    native_density_depth=mixer.depth if mixer is not None else 0,
                )
            return count
        if accelerate and cutbacks == state.cutbacks:
            # When source corrections hover near the numerical accuracy of
            # the kinetics integrator, improve inner accuracy, never relax
            # the outer acceptance criteria. Each retry restores state 1.
            if (
                iteration == 11
                and sim.sia_rate_evaluator is None
                and "kinetics" in sim.initial_condition_modules
                and state.kinetic_atol is None
            ):
                from mf6pqc.coupling.mineral_input import tighter_kinetics

                correction = abs(state.source_difference.reshape(-1, sim.nxyz)) * dt
                scale = (
                    sim.sia_atol * state.mobile_water_volume
                    + sim.sia_rtol * abs(state.candidate_source_rates.reshape(-1, sim.nxyz)) * dt
                )
                if np.all(correction <= 32 * scale):
                    try:
                        retry = tighter_kinetics(sim)
                    except (ValueError, OSError):
                        retry = None
                    if retry:
                        state.kinetic_atol, state.tighter_kinetics = retry
                        _logger.info(
                            "Retrying native SIA with tighter kinetic integration tolerance %g",
                            state.kinetic_atol,
                        )
                        last_residual = previous_update = None
                        if mixer is not None:
                            mixer.history.clear()
                        continue
            if mixer is not None:
                # A nearly tied pair of TVD inflows can switch upstream
                # donors on tiny density updates. Allow the sources to settle
                # at fixed flow, checking raw density again on every trial.
                hold = _density_converged(sim, state)
                if hold != state.hold_density:
                    mixer.history.clear()
                    state.hold_density = hold
                mix_native_density(sim, state, mixer)
                continue
            # Dynamic Aitken relaxation on the source fixed point. Work in
            # concentration increments so nonuniform cell volumes do not bias
            # the fit. Residual tests above always use the unrelaxed map.
            vol = state.mobile_water_volume
            residual = (state.source_difference.reshape(-1, len(vol)) / vol).ravel()
            omega = sim.sia_source_relaxation
            if last_residual is not None:
                diff = residual - last_residual
                denom = diff @ diff
                if denom > 0:
                    estimate = -(previous_update @ diff) / denom
                    if np.isfinite(estimate) and estimate > 0:
                        omega = np.clip(estimate, 0.1 * omega, 1.0)
                state.source_rates[:] = state.feasible_rates + omega * state.source_difference
            previous_update = omega * residual
            last_residual = residual
        else:
            last_residual = previous_update = None
            if mixer is not None:
                mixer.history.clear()
    residuals = picard_residual_summary(state)
    closure_by_component = {
        component: float(np.max(np.abs(state.coupling_difference[species_slice])))
        for component, species_slice in zip(sim.components, state.species_slices, strict=False)
    }
    worst_component = max(closure_by_component, key=closure_by_component.get)
    failure = {
        "time_days": float(reaction_start_time + dt),
        "iterations": int(sim.sia_max_iterations),
        **residuals,
        "closure_by_component": closure_by_component,
    }
    sim.sia_convergence_failures.append(failure)
    sim.sia_diagnostics.append({**failure, "converged": False})
    message = (
        "SIA failed to converge: "
        f"time={reaction_start_time + dt:.6g} days, "
        f"iterations={sim.sia_max_iterations}, "
        f"max_dC_iter={residuals['max_iteration_concentration']:.3e}, "
        f"max_closure={residuals['max_transport_reaction_closure']:.3e}, "
        f"closure_component={worst_component}, "
        f"max_dsource={residuals['max_source_rate']:.3e}"
    )
    if "max_density" in residuals:
        message += f", max_drho={residuals['max_density']:.3e} kg/m3"
    raise ConvergenceError(message)


def update_sia_after_step(sim, state: SIACouplingState, picard_iterations: int) -> None:
    """Commit diagnostics and medium feedback after a converged SIA step."""
    if getattr(state, "water_table", None) is not None:
        state.water_table.accept(sim.sia_diagnostics[-1])
    update_selected_output(sim)
    state.current_k11 = update_medium_properties(sim, state.current_k11, state.logical_step)
    if sim.if_update_porosity_K:
        commit_reaction_concentrations(sim, state)
    volume = state.bulk_cell_volume * sim.porosity * sim.saturation
    fixed = getattr(state, "fixed", None)
    if fixed is not None:
        change = np.tile(volume - state.mobile_water_volume, sim.ncomps)
        state.reservoir_transfer[fixed] += state.transported[fixed] * change[fixed]
        state.reacted[fixed] = state.transported[fixed]
        write_concentrations_to_modflow(
            state.concentration_variables, state.species_slices, state.reacted
        )
        sim.phreeqc_rm.SetConcentrations(state.reacted)
        sim.sia_diagnostics[-1]["reservoir_transfer"] = (
            state.reservoir_transfer.reshape(sim.ncomps, sim.nxyz).sum(axis=1).tolist()
        )
    state.mobile_water_volume = volume
    save_time_step_results(
        sim, state.logical_step, state.current_time, current_k11=state.current_k11
    )
    sim.sia_iterations.append(picard_iterations)
    state.logical_step += 1


def sia_time_step(sim, state: SIACouplingState, *, prepared=False) -> None:
    """Advance one source-iterated SIA coupling step."""
    dt = get_coupling_time_step(state)
    if dt <= MIN_TIME_STEP:
        raise CouplingError(f"SIA received a non-positive coupling step: {dt}")
    if not prepared:
        sim.modflow_api.prepare_time_step(dt)
        write_conductivity_for_step(sim, state.current_k11, state.logical_step)
    _map_sources(state)
    state.cutbacks = 0
    calls = getattr(sim.phreeqc_rm, "run_cells_calls", 0)
    full = getattr(sim.phreeqc_rm, "positive_time_calls", 0)
    if sim.if_update_density:
        head = sim.modflow_api.get_value_ptr(sim.head_addr)
        start_head = head.copy()
        start_buy = sim.density_ptr.copy()
        start_output = sim.selected_output.copy()
        start_density = state.previous_density.copy(), state.candidate_density.copy()
    sim.phreeqc_rm.StateSave(1)
    state_saved = True
    try:
        read_concentrations_from_modflow(
            state.concentration_variables,
            state.species_slices,
            state.previous_time_concentrations,
        )
        np.copyto(
            state.previous_iteration_concentrations,
            state.previous_time_concentrations,
        )
        if state.logical_step and state.current_dt > 0 and getattr(state, "accelerate", False):
            # Predict from the last actual transfer. Bound the initial dose
            # across a step-size jump. A rejected trial backs off towards zero.
            state.source_rates[:] = state.candidate_source_rates * min(1.0, state.current_dt / dt)
            if getattr(state, "fixed", None) is not None:
                state.source_rates[state.fixed] = 0.0
        else:
            state.source_rates.fill(0.0)
        if getattr(state, "feasible_rates", None) is not None:
            state.feasible_rates.fill(0.0)
        apply_sia_sources(sim, state)
        state.current_dt = dt
        iterations = run_picard_loop(sim, state, state.current_time, dt)
        # Keep the verified raw GWT trial for the step hook. Live GWT
        # pointers already hold the committed chemistry endpoint.
        if getattr(state, "verified_transport", None) is None:
            read_concentrations_from_modflow(
                state.concentration_variables,
                state.species_slices,
                state.transported,
            )
        if sim.sia_rate_evaluator is not None:
            synchronize_phreeqcrm_solution(
                sim,
                state.transported,
                state.current_time + dt,
                preserve_transport_endpoint=True,
            )
        sim.sia_diagnostics[-1].update(
            variant="phreeqc" if sim.sia_rate_evaluator is None else "instantaneous",
            chemistry_calls=getattr(sim.phreeqc_rm, "run_cells_calls", 0) - calls,
            kinetic_integrations=(
                getattr(sim.phreeqc_rm, "positive_time_calls", 0) - full
                if "kinetics" in getattr(sim, "initial_condition_modules", ())
                else 0
            ),
            source_cutbacks=state.cutbacks,
            tightened_kinetic_tolerance=getattr(state, "kinetic_atol", None),
        )
        state.tighter_kinetics = None
        sim.phreeqc_rm.StateDelete(1)
        state_saved = False
        sim.modflow_api.finalize_time_step()
        state.current_time = float(sim.modflow_api.get_current_time())
        update_sia_after_step(sim, state, iterations)
    finally:
        for info in state.source_variables.values():
            if "imposed" in info:
                info["ptr"][:] = info["imposed"]
        if state_saved:
            if sim.if_update_density:
                head[:] = start_head
                sim.density_ptr[:] = start_buy
                sim.selected_output = start_output
                state.previous_density, state.candidate_density = start_density
                state.density_predictor = None
                state.hold_density = False
            restore_concentrations(state)
            # A failed process exchange terminates all workers immediately.
            # A subsequent remote rollback would mask the original exception.
            backend = getattr(sim.phreeqc_rm, "backend", None)
            if not getattr(backend, "closed", False):
                try:
                    sim.phreeqc_rm.StateApply(1)
                    if getattr(state, "water_table", None) is not None:
                        state.water_table.restore()
                finally:
                    sim.phreeqc_rm.StateDelete(1)


def run_sia(sim) -> None:
    """Run source-based sequential iterative coupling to the TDIS end time."""
    validate_setup(sim)
    initialize_modflow6(sim)
    _logger.info("\n--- Starting reactive transport simulation (SIA) ---")
    start = time.perf_counter()
    if sim.update_specific_storage or sim.update_specific_yield or sim.if_update_density:
        cache_basic_geometry(sim)
    state = build_sia_state(sim)
    types = sim.modflow_api.get_value_ptr(
        sim.modflow_api.get_var_address("ICELLTYPE", sim.flow_model_name, sim.npf_package_name)
    )
    if np.any(types != 0):
        from mf6pqc.coupling.water_table import WaterTable

        cache_basic_geometry(sim)
        model = get_gwt_model_name(sim.components[0]).upper()
        state.water_table = WaterTable(sim, state, state.bulk_cell_volume, types != 0, model)
        state.water_table.initialize()
    solver = None
    reason = "native chemistry requested"
    require_mass_action = sim.config.sia.kinetics == "mass_action"
    if sim.config.sia.native_density_depth is not None:
        from mf6pqc.coupling.matrix_transport import MatrixTransport

        state.verified_transport = MatrixTransport(
            sim, state, {}, verify_rows=True, sequential=True
        )
    elif sim.sia_rate_evaluator is None and (
        require_mass_action or (sim.config.sia.kinetics == "auto" and sim.config.sia.accelerate)
    ):
        from xmipy.errors import XMIError

        from mf6pqc.coupling.mineral_input import mineral_reactions
        from mf6pqc.coupling.sia_mass_action import MineralPicard, UnsupportedTransport

        try:
            reactions = mineral_reactions(sim)
            cache_basic_geometry(sim)
            solver = MineralPicard(sim, state, reactions, sim.config.sia.mineral_tolerance)
        except (ValueError, KeyError, OSError, ZeroDivisionError, XMIError, BackendError) as error:
            reason = str(error)
            if require_mass_action:
                raise ConfigurationError(f"Cannot use mass_action kinetics: {reason}") from error
            _logger.info("SIA using native PHREEQC integration (%s)", error)
        else:
            _logger.info(
                "SIA: local mass-action integration of %s with PHREEQC speciation", solver.names
            )

    if solver is None and sim.config.sia.charge_transport == "stoichiometric":
        raise ConfigurationError(f"Stoichiometric Charge requires compatible mineral SIA: {reason}")
    if sim.config.sia.tvd_max_step_days is not None and (
        solver is None or not solver.transport.tvd
    ):
        raise ConfigurationError("tvd_max_step_days requires accelerated SIA with GWT TVD")
    if sim.if_update_density and sim.use_phreeqc_calculated_density:
        from mf6pqc.backends import NativeBackendFactory
        from mf6pqc.coupling.density_picard import refresh_initial_density

        if isinstance(sim.backend_factory, NativeBackendFactory):
            if solver is None:
                revision = sim.phreeqc_rm.definition_revision
                sim.phreeqc_rm.add_diagnostics({"density": "RHO"})
                if revision == sim.chemistry.input_revision:
                    sim.chemistry.input_revision = sim.phreeqc_rm.definition_revision
            refresh_initial_density(sim, state)

    def step(model, current):
        nonlocal solver, reason
        prepared = False
        if solver is not None:
            if solver.input_revision != model.phreeqc_rm.definition_revision:
                reason = "PHREEQC definitions changed during simulation"
            else:
                head = model.modflow_api.get_value_ptr(model.head_addr)
                previous = head.copy()
                start_time = current.current_time
                try:
                    solver.step(model, current)
                    return
                except UnsupportedTransport as error:
                    if current.current_time != start_time:
                        raise CouplingError(
                            "Transport changed within a subdivided TVD interval. "
                            "Cannot replay already committed substeps with a different solver."
                        ) from error
                    # Nothing was committed. Reuse the prepared TDIS step, not
                    # its zero-source predictor, for the native Picard loop.
                    reason = str(error)
                    prepared = True
                    head[:] = previous
                    if solver.water is not None:
                        solver.water.restore()
                    solver.transport.restore_sources()
                    _map_sources(current)
                    restore_concentrations(current)
            if require_mass_action:
                raise ConfigurationError(f"Cannot continue mass_action kinetics: {reason}")
            _logger.info("SIA switching to PHREEQC integration (%s)", reason)
            if model.config.sia.charge_transport == "stoichiometric":
                raise ConfigurationError("Cannot switch to independent Charge transport: " + reason)
            if model.config.sia.tvd_max_step_days is not None:
                raise ConfigurationError(
                    "Cannot preserve tvd_max_step_days after fallback: " + reason
                )
            solver.rm.SetRebalanceFraction(solver.rebalance)
            solver.rm.SetSpeciesSaveOn(solver.save_species)
            solver = None
        sia_time_step(model, current, prepared=prepared)
        if model.sia_rate_evaluator is None:
            model.sia_diagnostics[-1]["native_reason"] = reason

    try:
        advance_to_end(sim, state, step)
    except ConvergenceError as error:
        if not sim.sia_convergence_failures:
            failure = dict(
                time_days=state.current_time,
                logical_step=state.logical_step + 1,
                converged=False,
                error=str(error),
            )
            sim.sia_convergence_failures.append(failure)
            sim.sia_diagnostics.append(failure)
        raise
    finalize_results(sim, state.logical_step, start)
