"""Sequential iteration with a cell-local mass-action chemistry corrector.

A sweep evaluates the transport flux with *lagged* neighbour concentrations.
Only a cell's own accumulation, outflow and reactions enter its local solve.
There is no Jacobian between cells. Anderson mixing accelerates these block
Jacobi sweeps. PhreeqcRM refreshes the activities and checks the actual rate
law, including depletion, before GWT verifies the converged sources.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from mf6pqc.constants import SECONDS_PER_DAY
from mf6pqc.coupling.common import (
    get_coupling_time_step,
    read_concentrations_from_modflow,
    save_time_step_results,
    should_save_time_step,
    update_selected_output,
    write_concentrations_to_modflow,
)
from mf6pqc.coupling.component_transport import ComponentTransport, StoichiometricCharge
from mf6pqc.coupling.matrix_transport import MatrixTransport, row_norm
from mf6pqc.exceptions import ConfigurationError, ConvergenceError, CouplingError
from mf6pqc.feedback import update_medium_properties, write_conductivity_for_step


class UnsupportedTransport(ConfigurationError):
    """Only the assembled GWT operator can reveal this incompatibility."""


def _capacity_step(capacity, residual):
    """Solve independent cell systems, including linearly dependent species.

    Very small redox pools can leave a redundant potential direction. A
    minimum-norm update removes that direction only from the *predictor*.
    All component equations are still tested in the original basis.
    """
    try:
        solution = np.linalg.solve(capacity, -residual[..., None])[..., 0]
        if np.all(np.isfinite(solution)):
            return solution
    except np.linalg.LinAlgError:
        pass
    return (np.linalg.pinv(capacity, rcond=1.0e-13) @ -residual[..., None])[..., 0]


class _Mixing:
    """Short-memory Anderson extrapolation with restart for large updates."""

    def __init__(self, depth=14, *, redox=False):
        self.depth = depth
        self.restart = 6.0 if redox else 0.3
        self.trust = 4.0 if redox else 0.5
        self.history = []

    def advance(self, y, step, *, restart_on_rejection=False):
        trial = y + step
        if not self.depth or np.max(np.abs(step)) > self.restart:
            self.history.clear()
            return trial
        if len(self.history) > self.depth:
            self.history.pop(0)
        self.history.append((step.ravel(), trial.ravel()))
        if len(self.history) == 1:
            return trial
        residual = np.array([v[0] for v in self.history])
        diff = residual[:-1] - residual[-1]
        gram = diff @ diff.T
        gram.flat[:: len(gram) + 1] += max(1e-22, gram.max() * 1e-12)
        weights = np.linalg.solve(gram, -(diff @ residual[-1]))
        if np.max(abs(weights)) <= 10:
            values = np.array([v[1] for v in self.history])
            mixed = (np.r_[weights, 1 - weights.sum()] @ values).reshape(y.shape)
            if np.max(abs(mixed - trial)) <= self.trust:
                return mixed
        if restart_on_rejection:
            self.history[:] = self.history[-1:]
        return trial


@dataclass(slots=True)
class _Trial:
    concentrations: np.ndarray
    minerals: np.ndarray
    delta: np.ndarray
    active: np.ndarray
    diagnostics: dict


class MineralPicard:
    """Cell-major work arrays. Concentrations are mol/L water, amounts mol/L bulk."""

    def __init__(self, sim, state, reactions, tolerance):
        self.rm = rm = sim.phreeqc_rm
        self.anderson = sim.config.sia.accelerate
        self.counters = {}
        self.time_control = None
        self.upstream = None
        self.buffer_h = False
        self.limiter = None
        self.transport = MatrixTransport(
            sim, state, self.counters, verify_rows=True, sequential=True
        )
        self.water = self.transport.water
        self.names = [r.name for r in reactions]
        self.rows = [sim.headings.index(r.name) for r in reactions]
        self.delta = [sim.headings.index("d_" + r.name) for r in reactions]
        self.si = [
            sim.headings.index(r.saturation_index_heading)
            if r.saturation_index_heading in sim.headings
            else -1
            for r in reactions
        ]
        self.amount = sim.selected_output[self.rows].T.copy()
        self.nu = np.array(
            [[r.stoichiometry.get(c, 0.0) for r in reactions] for c in sim.components]
        )
        self.power = 1 - np.array([r.surface_exponent for r in reactions])
        self.log_columns = np.flatnonzero(self.power == 0)
        self.transform_scale = np.where(self.power == 0, 1.0, self.power)
        ref = np.column_stack([np.broadcast_to(r.reference_amount, (sim.nxyz,)) for r in reactions])
        self.minimum = np.column_stack(
            [np.broadcast_to(r.minimum_amount, (sim.nxyz,)) for r in reactions]
        )
        rates = np.column_stack([np.broadcast_to(r.rate_constant, (sim.nxyz,)) for r in reactions])
        self.a = self.transform_scale * rates / ref ** (1 - self.power)
        self.enabled = rates > 0.0
        self.dynamic = {i: r.prefactor for i, r in enumerate(reactions) if r.prefactor is not None}
        if self.dynamic:
            self.unit_rate = self.a.copy()
        eta = np.array([r.affinity_power for r in reactions])
        self.eta = eta if np.any(eta != 1.0) else None
        self.tolerance = tolerance
        self.tol = sim.sia_atol
        self.rtol = sim.sia_rtol
        self.input_revision = rm.definition_revision
        self.rebalance = rm.GetRebalanceFraction()
        self.save_species = rm.GetSpeciesSaveOn()
        self.maxiter = sim.sia_max_iterations
        self.nonnegative = np.array(
            [c.casefold() not in sim.signed_components for c in sim.components]
        )
        rm.SetRebalanceFraction(0.0)
        rm.SetSpeciesSaveOn(True)
        rm.FindComponents()
        rm.SetTimeStep(0.0)
        names = rm.GetSpeciesNames()
        composition = rm.GetSpeciesStoichiometry()
        self.b = np.array([[composition[s].get(c, 0.0) for s in names] for c in sim.components])
        # Subtract the water contribution from H for better conditioning.
        self.h = sim.components.index("H")
        self.transform = np.eye(sim.ncomps)
        self.transform[self.h, sim.components.index("O")] = -2.0
        self.species = self.transform @ self.b
        self.solid = self.transform @ self.nu
        if self.transport.tvd:
            from mf6pqc.coupling.tvd_picard import buffer_solvent

            self.buffer_h = buffer_solvent(sim.components, self.b, self.nu)
        self.inert = ~np.any(self.nu, axis=1)
        self.charge = None
        if sim.config.sia.charge_transport == "stoichiometric":
            self.buffer_h = False
            self.charge = StoichiometricCharge(sim.components, self.b, self.nu)
            if np.max(abs(self.charge.defect(np.array(self.transport.ptrs).T))) > sim.sia_atol:
                raise ConfigurationError(
                    "Initial totals violate the stoichiometric Charge identity"
                )
        # Mixed valence can require large changes of chemical potential
        # even for a small, conservative shift in the transported totals.
        self.redox_tvd = bool(self.transport.tvd) and not self.buffer_h and self.charge is None
        self.private_output = None
        refresh_density = sim.if_update_density and sim.use_phreeqc_calculated_density
        if -1 in self.si or refresh_density or self.dynamic:
            self._add_outputs(refresh_density)
        self.input_revision = rm.definition_revision

    def _add_outputs(self, density):
        """Ask PHREEQC to evaluate equilibrium and rate terms in the same cell."""
        fields = {f"si{i}": f'SI("{name}")' for i, name in enumerate(self.names)}
        if density:
            # Force evaluation for the current cell before PhreeqcRM stores
            # its density, particularly with Pitzer activity coefficients.
            fields["density"] = "RHO"
        self.rate_offset = len(fields)
        for index, expression in self.dynamic.items():
            fields[f"prefactor{index}"] = expression
        self.private_output = self.rm.add_diagnostics(fields)

    def _read_si(self, n):
        if self.private_output is None:
            output = np.asarray(self.rm.GetSelectedOutput()).reshape(-1, n)
            return output[self.si].T * np.log(10.0)
        output = self.rm.diagnostics(self.private_output, n)
        for row, index in enumerate(self.dynamic, self.rate_offset):
            coefficient = output[row]
            if self.water is not None:
                coefficient = np.where(self.water.dry, 0.0, coefficient)
            if not np.all(np.isfinite(coefficient)) or np.any(coefficient < 0):
                raise CouplingError(f"Invalid TST prefactor for {self.names[index]}")
            self.a[:, index] = self.unit_rate[:, index] * coefficient
        return output[: len(self.names)].T * np.log(10.0)

    def speciate(self, c):
        self.rm.SetConcentrations(c.T.ravel())
        self.rm.RunCells()
        native = np.asarray(self.rm.GetConcentrations()).reshape(c.T.shape)
        if self.water is not None and self.water.dry.any():
            wet = ~self.water.dry
            native = native[:, wet]
            check = c[wet].T
        else:
            check = c.T
        drift = np.max(abs(native - check), initial=0.0)
        if (
            not np.isfinite(drift)
            or drift > 1.0e-7
            or np.any(abs(native - check) > self.tol + self.rtol * abs(check))
        ):
            raise CouplingError(
                f"SIA speciation changed transported totals by {drift:g}; "
                "check charge, H/O and ion-specific transport compatibility"
            )
        log_sr = self._read_si(len(c))
        if self.water is not None:
            log_sr[self.water.dry] = 0.0
        if not np.all(np.isfinite(log_sr)):
            raise CouplingError("Non-finite PHREEQC saturation index")
        return log_sr if self.eta is None else self.eta * log_sr

    def _inventory(self, amount, *, floor=False):
        """Power transformation, with its logarithmic limit at p=1.

        The zero-inventory state has no reactive surface at p=1. A zero
        dissolution bound, in contrast, means no finite lower log bound.
        """
        u = amount**self.power
        if self.log_columns.size:
            m = amount[:, self.log_columns]
            values = np.full_like(m, -np.inf if floor else 0.0)
            np.log(m, out=values, where=m > 0)
            u[:, self.log_columns] = values
        return u

    def _factor(self, dt, active):
        factor = dt * self.a * active[:, None]
        factor[(self.amount == 0) & (self.power < 1)] = 0
        return factor

    def sweep(
        self, c, base, matrix, inverse, old_u, floor, factor, active, log_sr, max_sweeps, target
    ):
        # With frozen activity coefficients, log activities change by B.T dy.
        # The derivative of aqueous totals is B diag(species) B.T. The mineral
        # term uses the same local chemical potentials, in the basis of nu.
        species = np.asarray(self.rm.GetSpeciesConcentrations()).reshape(-1, len(c)).T.copy()
        if self.water is not None and self.water.dry.any():
            wet = ~self.water.dry
            species[self.water.dry] = 0.0
            species[wet] *= c[wet, self.h, None] / (species[wet] @ self.b[self.h])[:, None]
        else:
            species *= c[:, self.h, None] / (species @ self.b[self.h])[:, None]
        y = np.zeros_like(c)
        source = (matrix @ (c - base)) @ self.transform.T
        b, nu = self.species, self.solid
        separate = isinstance(matrix, ComponentTransport)
        inv_power = 1.0 / self.transform_scale
        slope = inv_power - 1.0
        diagonal = np.arange(c.shape[1])
        rate_weight = factor if separate else inverse * factor
        left = matrix.left if separate else nu
        inactive = ~active
        mixer = _Mixing(redox=self.redox_tvd) if self.anderson else None
        log_limit = 4.0 if self.redox_tvd else 2.0
        best = np.inf
        for j in range(max_sweeps):
            ds = species * np.expm1(y @ b)
            increments = None
            if self.buffer_h:
                increments = ds @ self.b.T
                increments[:, self.h] += y[:, self.h]
            affinity = y @ nu
            if self.eta is not None:
                affinity *= self.eta
            sr = np.exp(log_sr + affinity)
            trial = old_u + factor * (sr - 1.0)
            u = np.maximum(trial, floor)
            amount = np.where(active[:, None], u**inv_power, self.amount)
            if self.log_columns.size:
                idx = self.log_columns
                amount[:, idx] = np.where(self.amount[:, idx] > 0, np.exp(u[:, idx]), 0.0)
            # Off-diagonal entries only read the previous sweep.
            if separate:
                # P does not in general commute with component transport.
                residual = matrix @ (ds @ self.b.T if increments is None else increments)
                residual += inverse * ((amount - self.amount) @ self.nu.T)
                residual = residual @ self.transform.T + source
            else:
                totals = ds @ b.T
                if self.buffer_h:
                    totals[:, self.h] += y[:, self.h]
                residual = matrix @ totals + source
                residual += inverse * ((amount - self.amount) @ nu.T)
            if self.limiter is not None:
                # The low-order matrices already include the correction at
                # base. Apply only the difference at this chemical iterate.
                change_c = ds @ self.b.T if increments is None else increments
                residual -= self.limiter.defect(c + change_c) @ self.transform.T
            residual[inactive] = 0.0
            if self.charge is not None:
                # After elimination the redundant potential is a free gauge.
                residual[:, self.charge.index] = 0.0
            error = np.max(abs(residual))
            if not np.isfinite(error):
                raise ConvergenceError("Non-finite SIA chemistry sweep")
            if error < best:
                best = error
                best_ds, best_amount, best_y = ds, amount, y
            if error < target or j + 1 == max_sweeps or (j > 12 and best < 2e-13):
                break
            weight = rate_weight * sr * (trial > floor)
            if self.eta is not None:
                weight *= self.eta
            weight *= u**slope / self.transform_scale
            if self.log_columns.size:
                weight[:, self.log_columns] *= amount[:, self.log_columns]
            capacity = (b * (species + ds)[:, None, :]) @ b.T
            if self.buffer_h:
                capacity[:, self.h, self.h] += 1.0
            if self.upstream is not None:
                aqueous = capacity.copy()
            capacity += (left * weight[:, None, :]) @ nu.T
            capacity[:, diagonal, diagonal] += 1e-16
            if self.charge is not None:
                jcharge = self.charge.index
                capacity[:, jcharge, :] = 0.0
                capacity[:, jcharge, jcharge] = 1.0
            if self.upstream is not None:
                try:
                    change = self.upstream.correction(capacity, aqueous, residual)
                    if not np.all(np.isfinite(change)):
                        raise np.linalg.LinAlgError
                except np.linalg.LinAlgError:
                    change = _capacity_step(capacity, residual)
            else:
                change = _capacity_step(capacity, residual)
            growth = np.maximum(abs(change @ b).max(axis=1), abs(change @ nu).max(axis=1))
            change *= np.minimum(1.0, log_limit / np.maximum(growth, 1e-30))[:, None]
            if self.limiter is not None:
                change *= 0.7 if self.redox_tvd else (0.55 if self.upstream is not None else 0.85)
            y = mixer.advance(y, change) if mixer is not None and j > 6 else y + change
        result = c + best_ds @ self.b.T
        if self.buffer_h:
            result[:, self.h] += best_y[:, self.h]
        # Keep trial species together until projection. Replacing just one
        # spectator at an intermediate sweep can destroy the redox balance.
        result[~active] = base[~active]
        if self.charge is not None:
            self.charge.reconstruct(result, active)
        if np.any(result[:, self.nonnegative] < 0):
            # c + ds can lose every significant digit as a pool depletes.
            # Re-evaluate the predictor as a sum of positive species instead
            # of a difference. Never modify a native or final residual.
            cancel = (result < 0) & self.nonnegative
            if self.buffer_h and np.any(cancel[:, self.h]):
                raise ConvergenceError("Negative hydrogen in the buffered TVD predictor")
            before = species @ self.b.T
            after = (species * np.exp(best_y @ b)) @ self.b.T
            if np.any(before[cancel] <= 0) or np.any(after[cancel] < 0):
                raise ConvergenceError("Negative total after SIA chemistry sweep")
            result[cancel] = c[cancel] * (after[cancel] / before[cancel])
        return result, best_amount, j + 1, best

    def project(self, c, amount, base, matrix, inverse, lu, active):
        """Enforce linear transport using its factorization, retaining trace totals.

        The tiny remaining balance defect would cause a large relative change
        in a depleted species. First redistribute it within the span of the
        unbounded reactions by weighted least squares. The resulting sources
        are then transported exactly and the *new* state is tested by PHREEQC.
        """
        dm = amount - self.amount
        available = (amount > self.minimum) & (self.a > 0) & active[:, None]
        weight = 1 / np.maximum(abs(c), 1.0e-14)
        basis = self.nu * available[:, None, :] * weight[:, :, None]
        defect = matrix @ (c - base) + inverse * (dm @ self.nu.T)
        if isinstance(matrix, ComponentTransport):
            # Put each component defect back in bulk inventory units first.
            bulk = np.divide(defect, inverse, out=np.zeros_like(defect), where=inverse != 0)
            shift = (np.linalg.pinv(basis, rcond=1e-12) @ (weight * bulk)[..., None])[..., 0]
        else:
            fit = np.linalg.pinv(basis, rcond=1e-12) @ (weight * defect)[..., None]
            shift = np.divide(fit[..., 0], inverse, out=np.zeros_like(dm), where=inverse != 0)
        # Near exhaustion, computing m_new as m_old + delta loses the last
        # grains. A tiny mass shift can be a large change in m**(1-p).
        # Leave that direction to the linear transport correction instead.
        trial_dm = np.maximum(dm - shift, self.minimum - self.amount)
        shifted = np.maximum(self.amount + trial_dm, self.minimum)
        eligible = available & (
            abs(self._inventory(shifted) - self._inventory(amount)) < 0.1 * self.tolerance
        )
        dm = np.where(eligible, trial_dm, dm)
        amount = np.where(eligible, shifted, amount)
        defect = matrix @ (c - base) + inverse * (dm @ self.nu.T)
        corrected = c - lu.solve(defect)
        corrected[:, self.inert] = base[:, self.inert]
        corrected[~active] = base[~active]
        if self.charge is not None:
            self.charge.reconstruct(corrected, active)
        return corrected, amount, dm

    def _operators(self, matrices, dt, active):
        ref = matrices[np.flatnonzero(~self.inert)[0]]
        if any(
            not (
                np.array_equal(matrix.indptr, ref.indptr)
                and np.array_equal(matrix.indices, ref.indices)
                and np.array_equal(matrix.data, ref.data)
            )
            for matrix in matrices
            if matrix is not ref
        ):
            group = ComponentTransport(
                matrices, self.transport.volume, dt, active, self.transform, self.nu
            )
            return group, group.inverse, group
        matrix = diags(1.0 / ref.diagonal()) @ ref
        lu = splu(matrix.tocsc())
        inverse = (-self.transport.volume / (dt * ref.diagonal()))[:, None]
        inverse[~active] = 0
        return matrix, inverse, lu

    def solve(self, old, base, operators, dt, active, diag, guess=None):
        # A depleted surface with p>0 cannot regrow. This bypass is exact
        # only if every other reaction is disabled. For p=0 even a zero
        # inventory may precipitate, so its chemistry must still be solved.
        if not np.any(self.enabled & active[:, None] & ((self.amount > 0) | (self.power == 1.0))):
            solution = base.copy()
            if self.charge is not None:
                self.charge.reconstruct(solution, active)
            if self.transport.sim.if_update_density:
                self.speciate(solution)
            diag.update(
                iterations=1,
                max_kinetic_residual=0.0,
                max_transport_residual=0.0,
                no_reactive_surface=True,
            )
            return solution, self.amount.copy(), np.zeros_like(self.amount)
        matrix, inverse, lu = operators
        old_u = self._inventory(self.amount)
        floor = self._inventory(self.minimum, floor=True)
        # A change of water volume can move even the solvent totals by
        # more than an entire kinetic increment. Start from transported
        # water when it is admissible.
        if (
            guess is None
            and (self.water is not None or self.transport.tvd)
            and np.all(base[:, self.nonnegative] >= 0)
        ):
            guess = base
        c = old.copy() if guess is None else guess.copy()
        if self.water is not None:
            rewet = (self.water.start == 0) & active
            c[rewet] = base[rewet]
        c[~active] = base[~active]
        if self.charge is not None:
            self.charge.reconstruct(c, active)
        log_sr = self.speciate(c)
        factor = self._factor(dt, active)
        sweeps = 0
        target = 1.0e-7
        separate = isinstance(matrix, ComponentTransport)
        for k in range(1, self.maxiter + 1):
            # With distinct operators the frozen-species update can stall
            # along an almost redundant chemical potential. Reproject early
            # in component space, then refresh activities and test all rows.
            block = 72 if k < 5 else 240
            if separate and k == 1:
                block = 16
            c, m, count, error = self.sweep(
                c,
                base,
                matrix,
                inverse,
                old_u,
                floor,
                factor,
                active,
                log_sr,
                min(block, self.maxiter - sweeps),
                target,
            )
            sweeps += count
            if self.transport.tvd:
                self.counters["sweeps"] = self.counters.get("sweeps", 0) + count
            dm = m - self.amount
            projected = False
            # A lagged TVD flux may temporarily move the solvent and ion
            # totals outside the span of the frozen-species predictor.
            # Project back with the exact transport solve; the full kinetic
            # and mass residuals below remain the acceptance conditions.
            if error <= 2e-12 or separate or (self.transport.tvd and k > 1):
                projected_base = base if self.limiter is None else self.limiter.linear_base(c)
                corrected, moved, change = self.project(
                    c, m, projected_base, matrix, inverse, lu, active
                )
                if np.all(corrected[:, self.nonnegative] >= 0):
                    c, m, dm = corrected, moved, change
                    projected = True
            log_sr = self.speciate(c)
            if self.dynamic:
                # Test the true endpoint coefficient, not the lagged predictor.
                factor = self._factor(dt, active)
            expected = np.maximum(floor, old_u + factor * np.expm1(log_sr))
            kinetic = np.max(abs(expected - self._inventory(m))[active], initial=0.0)
            balance = matrix @ (c - base) + inverse * (dm @ self.nu.T)
            if self.limiter is not None:
                balance -= self.limiter.defect(c)
            if self.charge is not None:
                balance[:, self.charge.index] = self.charge.defect(c)
            mass = np.max(abs(balance))
            diag.update(
                iterations=sweeps,
                chemistry_calls=k + 1,
                max_kinetic_residual=float(kinetic),
                max_transport_residual=float(mass),
            )
            if (
                projected
                and kinetic <= self.tolerance
                and mass <= 2e-12
                and np.all(abs(balance) <= self.tol + self.rtol * abs(c))
            ):
                return c, m, dm
            target = (
                min(1.0e-7, kinetic * 1.0e-4) if k < 4 and kinetic > 20 * self.tolerance else 2e-13
            )
            if sweeps >= self.maxiter or (
                self.redox_tvd and self.time_control.can_split and sweeps >= 560
            ):
                break
        raise ConvergenceError(f"SIA did not converge: {diag}")

    def _kinetic_check(self, actual, m, active, dt):
        # A sub-tolerance change in a trace component can strongly
        # affect chemical affinity. Test the true GWT endpoint.
        log_sr = self.speciate(actual.T)
        expected = np.maximum(
            self._inventory(self.minimum, floor=True),
            self._inventory(self.amount) + self._factor(dt, active) * np.expm1(log_sr),
        )
        return float(np.max(abs(expected - self._inventory(m))[active], initial=0.0))

    def _couple(self, sim, old, base, matrices, operators, dt, active, diag, guess):
        """Use native GWT as a nonlinear transport map when TVD is active.

        With flow and the upwind part of the operator fixed, MF6 applies
        concentration-dependent limiter fluxes on the RHS. For fixed dm
        the difference between the native and frozen solutions is exactly
        the transport response to the change of these fluxes. Iterate this
        correction; neither the fluxes nor the chemical inventory accumulate.
        """
        tvd = self.transport.tvd
        limit = sim.config.sia.tvd_max_iterations if tvd else 1
        previous = None
        omega = 1.0
        total = 0
        self.limiter = None
        if tvd:
            from mf6pqc.coupling.tvd import TVDResponse

            self.limiter = TVDResponse.optional(
                self.transport, matrices, operators[2], active, base.T
            )
            if self.limiter is None:
                diag["tvd_native_only"] = True
            if (
                guess is None
                and self.water is None
                and (self.redox_tvd or np.any(base[self.nonnegative] < 0))
            ):
                guess = old.T
            diag["tvd_predictions"] = 0
            diag["tvd_native_checks"] = 0
        for iteration in range(limit):
            try:
                c, m, dm = self.solve(old.T, base.T, operators, dt, active, diag, guess)
            except ConvergenceError:
                if (
                    self.limiter is None
                    or iteration + 1 == limit
                    or (self.redox_tvd and self.time_control.can_split)
                ):
                    raise
                # Try a different splitting of exactly the same problem.
                # No failed trial is accepted or advances chemistry or time.
                total += diag.get("iterations", 0)
                base = self.limiter.linear_base(old.T if guess is None else guess).T
                self.limiter = None
                diag["tvd_restart"] = True
                continue
            total += diag["iterations"]
            rates = -(self.nu @ dm.T) / dt
            if self.limiter is not None:
                diag["tvd_predictions"] += diag["iterations"]
                base = self.limiter.linear_base(c).T
            if self.charge is not None:
                j = self.charge.index
                rates[j] = self.charge.source(matrices[j], base, c, self.transport.volume, active)
                diag["charge_transport"] = "stoichiometric"
                diag["charge_flux_divergence"] = float(rates[j] @ self.transport.volume)
            # MF6 independently recomputes the actual TVD flows. If its
            # endpoint differs, update the lagged RHS from the native map.
            actual = self.transport.commit(old, c.T, rates, repeat=iteration > 0)
            diff = actual - c.T
            if tvd:
                diag["tvd_native_checks"] += 1
                self.limiter = None
            closure = float(np.max(abs(diff)))
            if not np.isfinite(closure):
                raise ConvergenceError("Non-finite GWT closure error")
            if tvd:
                if "initial_tvd_closure" not in diag:
                    diag["initial_tvd_closure"] = closure
                diag["tvd_iterations"] = iteration + 1
            valid = np.all(abs(diff) <= sim.sia_atol + sim.sia_rtol * abs(c.T))
            if tvd:
                valid = valid and closure <= 2.0e-12
            positive = np.all(actual[self.nonnegative] >= 0.0)
            if self.charge is not None:
                diag["charge_identity_residual"] = float(np.max(abs(self.charge.defect(actual.T))))
                valid = valid and diag["charge_identity_residual"] <= sim.sia_atol
            if valid and positive:
                final = self._kinetic_check(actual, m, active, dt) if closure else 0.0
                if not np.isfinite(final):
                    raise ConvergenceError("Non-finite kinetic residual at GWT endpoint")
                if final <= self.tolerance:
                    diag["iterations"] = total
                    diag["max_kinetic_residual"] = max(final, diag["max_kinetic_residual"])
                    diag["max_transport_reaction_closure"] = closure
                    return actual, m, dm
                if not tvd:
                    raise ConvergenceError(f"SIA GWT kinetic residual {final:g}")
            if not tvd:
                if not positive:
                    raise ConvergenceError("Negative total in the accepted GWT solution")
                raise ConvergenceError(f"SIA GWT closure error {closure:g}")
            if (
                diag.get("tvd_restart")
                and self.time_control.can_split
                and iteration >= 1
                and closure > 1.0e-8
            ):
                raise ConvergenceError(
                    f"TVD fixed-source restart stalled, concentration mismatch {closure:g} mol/L"
                )
            if previous is not None:
                step = diff - previous
                norm = np.sum(step * step)
                if norm > 0:
                    omega = float(np.clip(-omega * np.sum(previous * step) / norm, 0.1, 1.0))
            previous = diff
            base = base + omega * diff
            guess = c
        raise ConvergenceError(
            f"SIA TVD failed at {diag['time_days']:g} days after {limit} limiter updates, "
            f"concentration mismatch {closure:g} mol/L. Refine the TDIS step (dt={dt:g} days)."
        )

    def _trial(self, sim, state, old, dt, density=None, guess=None):
        """One flow solve and a full inner Picard iteration; no state commit."""
        base, matrices = self.transport.unreacted(old, density=density)
        active = self.transport.ibounds[0] > 0
        if (
            any(not np.array_equal(v > 0, active) for v in self.transport.ibounds)
            or np.any((sim.kinetics_ids >= 0) & (self.transport.ibounds[0] < 0))
            or any(np.any(a.diagonal()[active] >= 0) for a in matrices)
        ):
            raise UnsupportedTransport(
                "Incompatible GWT boundary masks, active reservoirs or non-negative diagonals"
            )
        self.rm.SetTime((state.current_time + dt) * SECONDS_PER_DAY)
        diag = dict(time_days=state.current_time + dt, variant="mass_action", converged=False)
        operators = self._operators(matrices, dt, active)
        if self.transport.tvd and self.charge is None:
            from mf6pqc.coupling.tvd_picard import UpstreamSweep

            self.upstream = UpstreamSweep.make(operators[0])
            diag.update(upstream_sweep=self.upstream is not None, buffered_predictor=self.buffer_h)
        diag["transport_groups"] = (
            len(operators[0].groups) if isinstance(operators[0], ComponentTransport) else 1
        )
        actual, m, dm = self._couple(sim, old, base, matrices, operators, dt, active, diag, guess)
        row_error = 0.0
        for i, matrix in enumerate(self.transport.matrices()):
            rhs = self.transport.ptr(f"SLN_{self.transport.ids[i]}/RHS")
            # MF6 stores DHDRY in an inactive identity row. Check that row
            # using the *native* unknown, not our zero mobile concentration.
            defect = abs(matrix @ self.transport.ptrs[i] - rhs) / row_norm(matrix)
            if not np.all(defect <= sim.sia_atol + sim.sia_rtol * abs(actual[i])):
                raise ConvergenceError(f"SIA GWT mass balance failed for {sim.components[i]}")
            row_error = max(row_error, float(defect.max()))
        diag["max_gwt_defect"] = row_error
        if self.transport.tvd and sim.if_update_porosity_K:
            # Check the proposed *physical* update while the trial is still
            # reversible. Do not use property clipping to pass a TVD step.
            from mf6pqc.constants import MAX_POROSITY, MIN_POROSITY
            from mf6pqc.properties import calculate_porosity

            selected = sim.selected_output.copy()
            selected[self.delta] = dm.T
            phi = calculate_porosity(
                selected, sim.output_indices, sim.mineral_volumes, sim.porosity
            )
            invalid = (phi < MIN_POROSITY) | (phi > MAX_POROSITY) | ~np.isfinite(phi)
            if np.any(invalid & sim.porosity_update_mask):
                raise ConvergenceError("TVD trial would exceed the porosity bounds")
        return _Trial(actual, m, dm, active, diag)

    def step(self, sim, state):
        dt = get_coupling_time_step(state)
        state.current_dt = dt
        old = self._previous(sim, state)
        sim.modflow_api.prepare_time_step(dt)
        write_conductivity_for_step(sim, state.current_k11, state.logical_step)
        self.transport.retain_sources()
        if self.transport.tvd:
            if self.time_control is None:
                from mf6pqc.coupling.substeps import TVDTimeControl

                self.time_control = TVDTimeControl(sim)
            try:
                diag = self.time_control.advance(self, sim, state, old)
            finally:
                self.transport.restore_sources()
        else:
            result = self._attempt(sim, state, old, dt)
            diag = self._accept(sim, state, result, final=True)
            self.transport.restore_sources()
        sim.sia_iterations.append(diag["iterations"])
        sim.sia_diagnostics.append(diag)
        save_time_step_results(
            sim, state.logical_step, state.current_time, current_k11=state.current_k11
        )
        state.logical_step += 1

    def _previous(self, sim, state):
        read_concentrations_from_modflow(
            state.concentration_variables, state.species_slices, state.previous_time_concentrations
        )
        old = state.previous_time_concentrations.reshape(sim.ncomps, sim.nxyz)
        if self.water is not None:
            old[:, self.water.start == 0] = 0.0
        return old

    def _attempt(self, sim, state, old, dt):
        calls = self.rm.run_cells_calls
        predictors = self.counters.get("transport_direct_predictors", 0)
        if sim.if_update_density:
            from mf6pqc.coupling.density_picard import solve_density

            result = solve_density(
                sim,
                state,
                self.transport,
                lambda rho, guess: self._trial(sim, state, old, dt, density=rho, guess=guess),
            )
        elif self.transport.tvd or self.water is not None:
            with self.transport.trial_state():
                result = self._trial(sim, state, old, dt)
        else:
            result = self._trial(sim, state, old, dt)
        result.diagnostics["linear_refinements"] = (
            self.counters.get("transport_direct_predictors", 0) - predictors
        )
        result.diagnostics["chemistry_calls"] = self.rm.run_cells_calls - calls
        return result

    def _accept(self, sim, state, result, *, final):
        api = sim.modflow_api
        old_phi = sim.porosity.copy()
        calls = self.rm.run_cells_calls - result.diagnostics["chemistry_calls"]
        actual, m, dm, active, diag = (
            result.concentrations,
            result.minerals,
            result.delta,
            result.active,
            result.diagnostics,
        )
        if sim.if_update_density and not sim.use_phreeqc_calculated_density:
            sim.selected_output[sim.chemistry.density_row] = state.candidate_density / 1000.0
        diag["converged"] = True
        # MF6 integrates its own budget rates with the live DELT here.
        # Every accepted physical step contributes, including interior
        # substeps. Only the last one publishes a logical MF6PQC frame.
        api.finalize_time_step()
        if self.water is not None:
            self.water.accept(diag)
        self.amount = m
        sim.selected_output[self.rows] = m.T
        sim.selected_output[self.delta] = dm.T
        state.picard_iteration = diag["iterations"]
        state.transported[:] = actual.ravel()
        state.current_k11 = update_medium_properties(sim, state.current_k11, state.logical_step)
        actual[:, active] *= old_phi[active] / sim.porosity[active]
        state.reacted[:] = actual.ravel()
        state.mobile_water_volume = state.bulk_cell_volume * sim.porosity * sim.saturation
        if self.water is not None and self.water.dry.any():
            # Keep MF6's dry sentinel intact for the next native rewet step.
            for i, ptr in enumerate(self.transport.ptrs):
                ptr[~self.water.dry] = actual[i, ~self.water.dry]
        else:
            write_concentrations_to_modflow(
                state.concentration_variables, state.species_slices, state.reacted
            )
        lines = []
        for i in np.flatnonzero(np.any(dm != 0, axis=1)):
            lines.append(f"KINETICS_MODIFY {i}")
            for j, name in enumerate(self.names):
                lines.append(f"-component {name}\n-m {m[i, j]:.17g}")
        if lines:
            self.rm.RunString(True, False, False, "\n".join(lines) + "\nEND\n")
            self.input_revision = self.rm.definition_revision
        self.rm.SetConcentrations(state.reacted)
        save = final and should_save_time_step(sim, state.logical_step)
        if save:
            self.rm.RunCells()
            update_selected_output(sim)
            if self.water is not None and self.water.dry.any():
                sim.selected_output[np.ix_(self.rows, self.water.dry)] = m[self.water.dry].T
            if not np.allclose(sim.selected_output[self.rows], m.T, rtol=0.0, atol=1.0e-10):
                raise CouplingError("SIA committed mineral amounts differ from PHREEQC")
            sim.selected_output[self.delta] = dm.T
        diag["chemistry_calls"] = self.rm.run_cells_calls - calls
        diag["kinetic_integrations"] = 0
        diag["activity_updates"] = diag["chemistry_calls"] - int(save)
        state.current_time = float(api.get_current_time())
        return diag
