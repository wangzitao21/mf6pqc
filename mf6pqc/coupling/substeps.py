"""Local TVD retries inside a prepared MODFLOW 6 TDIS interval.

MF6 consumes stress-period input and increments KSTP during prepare_time_step.
Only call it once. Stage DELT and the physical clocks for the inner solves,
then restore DELT before MF6 computes the next geometrically spaced step.
Time series and packages that independently advance hidden inventories need
a native restart mechanism and must not be sampled at the parent endpoint.
"""

from __future__ import annotations

import shlex
from pathlib import Path

import numpy as np

from mf6pqc.exceptions import BackendError, ConfigurationError, ConvergenceError, CouplingError
from mf6pqc.feedback import write_conductivity_for_step


def _records(path):
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            text = line.split("#", 1)[0].strip()
            if text:
                yield [w.strip("'\"") for w in shlex.split(text, posix=False)]


def _check_inputs(root):
    # Only inspect actual package inputs, never unrelated workspace files.
    root = Path(root)
    for item in _records(root / "mfsim.nam"):
        if item[0].upper() not in {"GWF6", "GWT6"}:
            continue
        for row in _records(root / item[1]):
            kind = row[0].upper()
            if not kind.endswith("6") or len(row) < 2:
                continue
            if kind in {
                "SFR6",
                "LAK6",
                "MAW6",
                "UZF6",
                "CSUB6",
                "SFT6",
                "LKT6",
                "MWT6",
                "UZT6",
                "IST6",
                "API6",
                "PRT6",
            }:
                raise ConfigurationError(f"Cannot safely replay {kind} in TVD substeps")
            with (root / row[1]).open(encoding="utf-8-sig", errors="replace") as stream:
                for line in stream:
                    words = line.split("#", 1)[0].upper().split()
                    if words[:2] == ["END", "OPTIONS"]:
                        break
                    if words and words[0] in {"TS6", "TAS6", "TVK6", "TVS6", "OBSERVATIONS6"}:
                        raise ConfigurationError(
                            f"TVD subdivision cannot resample {words[0]} in {row[1]}"
                        )


class TVDTimeControl:
    """Bisect failed solves, retaining all scheduled physical endpoints."""

    def __init__(self, sim):
        api = sim.modflow_api
        self.t = {
            name: api.get_value_ptr("TDIS/" + name)
            for name in ("DELT", "TOTIM", "TOTIMC", "TOTIMSAV", "PERTIM", "PERTIMSAV", "INATS")
        }
        self.replay_error = None
        if sim.config.sia.tvd_max_subdivisions:
            try:
                if self.t["INATS"][0]:
                    raise ConfigurationError("TVD substeps cannot be combined with native ATS")
                _check_inputs(sim.config.paths.workspace)
            except (OSError, ValueError) as error:
                # The ordinary, unsplit native step remains available. Do
                # not use the early restart criterion without a safe retry.
                self.replay_error = str(error)
        self.target = np.inf
        self.streak = 0
        self.can_split = False

    def _stage(self, saved, start, end):
        dt = end - start
        t = self.t
        t["DELT"][0] = dt
        t["TOTIM"][0] = end
        t["TOTIMC"][0] = start
        t["TOTIMSAV"][0] = start
        t["PERTIMSAV"][0] = saved["PERTIMSAV"] + (start - saved["TOTIMSAV"])
        t["PERTIM"][0] = saved["PERTIM"] if end == saved["TOTIM"] else t["PERTIMSAV"][0] + dt
        return dt

    def advance(self, solver, sim, state, old):
        opts = sim.config.sia
        saved = {k: float(v[0]) for k, v in self.t.items() if k != "INATS"}
        start = state.current_time
        stop = saved["TOTIM"]
        parent = saved["DELT"]
        if (
            start != saved["TOTIMSAV"]
            or not stop > start
            or not np.isclose(
                parent, state.current_dt, rtol=1.0e-8, atol=32 * np.spacing(max(1.0, abs(stop)))
            )
        ):
            raise CouplingError("The prepared MF6 step does not match the SIA schedule")
        max_depth = opts.tvd_max_subdivisions if self.replay_error is None else 0
        max_days = opts.tvd_max_step_days
        rounding = 4 * np.spacing(max(1.0, abs(stop)))
        depth = 0
        while (
            depth < max_depth
            and parent / (2**depth) > 1.25 * self.target
            and parent / (2 ** (depth + 1)) >= opts.tvd_min_step_days
        ):
            depth += 1
        calls = solver.rm.run_cells_calls
        before_sweeps = solver.counters.get("sweeps", 0)
        steps = []
        failures = []
        intervals = [(stop, 0)]
        m0 = solver.amount
        initial = None
        callback = getattr(getattr(sim, "_coupling_hooks", None), "on_substep", None)
        try:
            while intervals:
                end, level = intervals.pop()
                here = state.current_time
                mid = here + 0.5 * (end - here)
                divisible = (
                    level < max_depth
                    and here < mid < end
                    and min(mid - here, end - mid) >= opts.tvd_min_step_days
                )
                limit_step = max_days is not None and end - here > max_days + rounding
                if limit_step and not divisible:
                    detail = self.replay_error or "check tvd_min_step_days and tvd_max_subdivisions"
                    raise ConfigurationError(f"Cannot enforce tvd_max_step_days. {detail}")
                if (level < depth or limit_step) and divisible:
                    intervals.extend([(end, level + 1), (mid, level + 1)])
                    continue
                dt = parent if level == 0 else self._stage(saved, here, end)
                if not dt > 0 or not end > here:
                    raise ConvergenceError("TVD substep is below the time resolution")
                state.current_dt = dt
                if level and initial is None:
                    initial = old.copy()
                if steps:
                    old = solver._previous(sim, state)
                    write_conductivity_for_step(
                        sim, state.current_k11, state.logical_step, force=True
                    )
                nfail = len(sim.modflow_convergence_failures)
                self.can_split = divisible
                try:
                    result = solver._attempt(sim, state, old, dt)
                except (ConvergenceError, np.linalg.LinAlgError, BackendError) as error:
                    if isinstance(error, BackendError) and not any(
                        term in str(error).casefold()
                        for term in (
                            "has not converged",
                            "numerical method failed",
                            "failed to converge",
                        )
                    ):
                        raise
                    if not self.can_split:
                        detail = (
                            f" Subdivision unavailable. {self.replay_error}"
                            if self.replay_error
                            else ""
                        )
                        raise ConvergenceError(
                            f"TVD failed at t={here:.16g} d, step {state.logical_step + 1}, "
                            f"dt={dt:g} d, depth={level}: {error}{detail}"
                        ) from error
                    failures.append((here, dt, str(error)[:400]))
                    del sim.modflow_convergence_failures[nfail:]
                    intervals.extend([(end, level + 1), (mid, level + 1)])
                    self.target = dt * 0.5
                    depth = level + 1
                    self.streak = 0
                    continue
                final = end == stop
                diag = solver._accept(sim, state, result, final=final)
                if state.current_time != end:
                    raise CouplingError("MF6 clock changed during TVD substep")
                diag.update(dt_days=dt, substep_depth=level)
                steps.append(diag)
                if callback is not None:
                    callback(sim, state, diag)
                if np.isfinite(self.target):
                    self.streak += 1
                    if self.streak >= 6:
                        self.target *= 2
                        self.streak = 0
                        depth = max(0, depth - 1)
        finally:
            for name, value in saved.items():
                self.t[name][0] = value
            state.current_dt = parent
            if start < state.current_time < stop:
                # A fatal error after an accepted prefix must neither
                # advertise the parent end time nor undo that prefix.
                last = steps[-1]["dt_days"]
                state.current_dt = self._stage(saved, state.current_time - last, state.current_time)
        if len(steps) > 1:
            state.previous_time_concentrations[:] = initial.ravel()
            sim.selected_output[solver.delta] = (solver.amount - m0).T
        combined = dict(steps[-1])
        for key in (
            "iterations",
            "linear_refinements",
            "tvd_iterations",
            "tvd_native_checks",
            "tvd_predictions",
            "density_iterations",
            "rewetted_cells",
        ):
            if key in combined:
                combined[key] = sum(d[key] for d in steps)
        for key in (
            "max_gwt_defect",
            "max_transport_residual",
            "max_transport_reaction_closure",
            "max_kinetic_residual",
            "density_residual",
            "max_inner_iterations",
            "transport_groups",
            "charge_identity_residual",
        ):
            if key in combined:
                combined[key] = max(d[key] for d in steps)
        if "min_saturation" in combined:
            combined["min_saturation"] = min(d["min_saturation"] for d in steps)
            combined["max_dry_cells"] = max(d["dry_cells"] for d in steps)
            combined["max_storage_correction_rate"] = max(
                d["max_storage_correction_rate"] for d in steps
            )
            combined["storage_correction_rate"] = (
                sum(np.asarray(d["storage_correction_rate"]) * d["dt_days"] for d in steps) / parent
            ).tolist()
        total = solver.rm.run_cells_calls - calls
        extra = total - sum(d["chemistry_calls"] for d in steps)
        combined.update(
            dt_days=parent,
            substeps=len(steps),
            retries=len(failures),
            min_dt_days=min(d["dt_days"] for d in steps),
            max_substep_iterations=max(d["iterations"] for d in steps),
            attempted_sweeps=solver.counters.get("sweeps", 0) - before_sweeps,
            chemistry_calls=total,
            rejected_chemistry_calls=extra,
            activity_updates=sum(d["activity_updates"] for d in steps) + extra,
        )
        if failures:
            combined["retry_history"] = failures
        combined["max_substep_depth"] = max(d["substep_depth"] for d in steps)
        return combined
