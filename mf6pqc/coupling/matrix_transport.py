"""MODFLOW 6 matrix and mass-source interface shared by iterative couplers."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from mf6pqc.exceptions import ConfigurationError, ConvergenceError
from mf6pqc.storage import apply_storage
from mf6pqc.utils import get_gwt_model_name


def row_norm(matrix):
    """Absolute row sums for MF6 CSR (every row has a diagonal entry)."""
    return np.add.reduceat(np.abs(matrix.data), matrix.indptr[:-1])


def predict_linear_solution(api, sid, address):
    """Give stalled single-model systems a predictor; IMS still tests convergence."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve

    prefix = f"SLN_{sid}/"
    ptr = api.get_value_ptr
    solution = ptr(address)
    ia = ptr(prefix + "IA").astype(int) - 1
    if len(ia) != solution.size + 1:
        return False
    ja = ptr(prefix + "JA").astype(int) - 1
    matrix = csr_matrix((ptr(prefix + "AMAT").copy(), ja, ia), shape=(solution.size, solution.size))
    predicted = spsolve(matrix, ptr(prefix + "RHS").copy())
    if not np.all(np.isfinite(predicted)):
        return False
    solution[:] = predicted
    return True


class MatrixTransport:
    def __init__(self, sim, state, diagnostics, *, verify_rows=False, sequential=False):
        self.diagnostics = diagnostics
        self.verify_rows = verify_rows
        self.imposed = None
        self.api, self.sim, self.state = sim.modflow_api, sim, state
        self._fixed_ptrs = {}
        self.n = sim.nxyz
        self.flow = self.scalar(sim.flow_model_name + "/IDSOLN")
        self.tvd = set()
        self._tvd_matrix = self._tvd_factor = None
        convertible = self.ptr(sim.flow_model_name + "/" + sim.npf_package_name + "/ICELLTYPE") != 0
        self.water = None
        if not sequential and np.any(convertible):
            raise ConfigurationError(
                "Matrix transport requires confined (ICELLTYPE=0), fully saturated flow cells"
            )
        self.ids, self.old, self.sources, self.nodes, self.counts, self.csr = [], [], [], [], [], []
        self.ptrs = [v["ptr"] for v in state.concentration_variables.values()]
        self.ibounds = []
        for component in sim.components:
            model = get_gwt_model_name(component).upper()
            sid = self.scalar(model + "/IDSOLN")
            self.ids.append(sid)
            if not np.allclose(
                self.ptr(model + "/DIS/TOP"), sim.top_arr, rtol=0, atol=1e-12
            ) or not np.allclose(self.ptr(model + "/DIS/BOT"), sim.botm_arr, rtol=0, atol=1e-12):
                raise ConfigurationError("Matrix transport GWT geometry must match the GWF grid")
            if not np.allclose(self.ptr(model + "/MST/THETAM"), sim.porosity, rtol=0, atol=1e-12):
                raise ConfigurationError(
                    "Matrix transport chemistry and GWT initial porosities must match"
                )
            self.old.append(self.ptr(model + "/XOLD"))
            self.ibounds.append(self.ptr(model + "/IBOUND"))
            self.sources.append(self.ptr(model + "/SRC/SMASSRATE"))
            self.nodes.append(self.ptr(model + "/SRC/NODELIST"))
            self.counts.append(self.ptr(model + "/SRC/NBOUND"))
            if self.sources[-1].size != self.n:
                raise ConfigurationError(
                    "Matrix transport requires SRC with one entry per active cell"
                )
            scheme = self.scalar(model + "/ADV/IADVWT")
            if scheme == 2 and sequential:
                self.tvd.add(sid)
            elif scheme != 0:
                raise ConfigurationError(
                    "Unsupported ADV scheme for this matrix solver. SIA supports UPSTREAM and TVD."
                )
            for variable in ("MST/ISRB", "MST/IDCY"):
                if self.scalar(model + "/" + variable) != 0:
                    raise ConfigurationError(
                        "Matrix transport requires GWT MST without sorption/decay; "
                        f"{model}/{variable} is enabled"
                    )
            prefix = f"SLN_{sid}"
            ia = self.ptr(prefix + "/IA").astype(int) - 1
            ja = self.ptr(prefix + "/JA").astype(int) - 1
            if len(ia) != self.n + 1 or len(ja) != ia[-1] or np.any(np.diff(ia) <= 0):
                raise ConfigurationError(
                    "Matrix transport requires a separate IMS solution for each GWT"
                )
            self.csr.append((self.ptr(prefix + "/AMAT"), ja, ia))
        if len(set([self.flow, *self.ids])) != len(self.ids) + 1:
            raise ConfigurationError(
                "Matrix transport requires separate GWF and component IMS solutions"
            )
        model = get_gwt_model_name(sim.components[0]).upper()
        self.volume = self.ptr(model + "/DIS/AREA").copy() * sim.cell_thick
        if self.volume.shape != (self.n,) or np.any(self.volume <= 0):
            raise ConfigurationError(
                "Matrix transport requires positive cell volumes on a fully active grid"
            )
        if np.any(convertible):
            self.water = state.water_table
        elif not np.all(sim.saturation == 1):
            raise ConfigurationError("Confined GWT cells require full chemical saturation")

    def ptr(self, name):
        name = name.upper()
        # These arrays are allocated once per model/IMS and updated in
        # place by MF6. Never retain values or cache period-sized lists.
        if name.endswith(
            ("/RHS", "/CON/IA", "/CON/JA", "/CON/JAS", "/CON/CL1", "/CON/CL2", "/FMI/GWFFLOWJA")
        ):
            if name not in self._fixed_ptrs:
                self._fixed_ptrs[name] = self.api.get_value_ptr(name)
            return self._fixed_ptrs[name]
        return self.api.get_value_ptr(name)

    def scalar(self, name):
        return int(self.ptr(name).ravel()[0])

    @contextmanager
    def trial_state(self):
        """Restore physical fields after a rejected trial of the prepared step."""
        sim = self.sim
        rm = sim.phreeqc_rm
        flow = sim.flow_model_name
        arrays = [
            self.ptr(flow + "/X"),
            self.ptr(flow + "/XOLD"),
            *self.ptrs,
            *self.old,
            *self.sources,
        ]
        if sim.if_update_density:
            arrays.append(sim.density_ptr)
        if self.water is not None:
            arrays.extend(
                [self.water.gwf_active, self.water.sat, self.water.correction, *self.ibounds]
            )
        initial = [p.copy() for p in arrays]
        saved_time = rm.GetTime()
        key = 3
        rm.StateSave(key)

        def restore():
            for ptr, values in zip(arrays, initial, strict=True):
                ptr[:] = values
            rm.StateApply(key)
            if self.water is not None:
                self.water.restore()
            rm.SetTime(saved_time)
            rm.SetTimeStep(0.0)

        try:
            yield restore
        except BaseException:
            restore()
            raise
        finally:
            rm.StateDelete(key)

    def _tvd_predictor(self, matrix, rhs):
        """Reuse one factorization only for identical assembled GWT matrices."""
        from scipy.sparse.linalg import splu

        prior = self._tvd_matrix
        if not (
            prior is not None
            and np.array_equal(matrix.data, prior.data)
            and np.array_equal(matrix.indices, prior.indices)
            and np.array_equal(matrix.indptr, prior.indptr)
        ):
            self._tvd_factor = splu(matrix.tocsc())
            # solve() constructs this matrix from a copy of MF6's live AMAT.
            self._tvd_matrix = matrix
        return self._tvd_factor.solve(rhs)

    def solve(self, sid):
        # A sparse direct predictor also handles IMS stagnation for almost
        # neutral signed Charge. MF6 must still confirm convergence afterward.
        maximum = int(self.state.solution_iterations[sid][0])
        nonlinear = sid in self.tvd
        history = [] if nonlinear else None
        matrix = None
        converged = False
        try:
            for count in range(1, maximum + 1):
                if nonlinear:
                    linearization = self.ptrs[self.ids.index(sid)].copy()
                converged = bool(self.api.solve(sid))
                if (
                    not converged
                    and sid == self.flow
                    and count == 2
                    and self.sim.if_update_density
                    and self.verify_rows
                    and predict_linear_solution(self.api, sid, self.sim.head_addr)
                ):
                    self.diagnostics["head_predictors"] = (
                        self.diagnostics.get("head_predictors", 0) + 1
                    )
                if sid in self.ids and (
                    (not converged and (count == 2 or (nonlinear and count > 2)))
                    or (converged and self.verify_rows)
                ):
                    from scipy.sparse import csr_matrix
                    from scipy.sparse.linalg import spsolve

                    i = self.ids.index(sid)
                    values, ja, ia = self.csr[i]
                    if not nonlinear or matrix is None or not np.array_equal(values, matrix.data):
                        matrix = csr_matrix((values.copy(), ja, ia), shape=(self.n, self.n))
                    rhs = self.ptr(f"SLN_{sid}/RHS").copy()
                    if converged:
                        # IMS termination alone can miss unbalanced rows with
                        # a trace total. Re-solve the *same* linear equation,
                        # then require MF6 to accept the improved predictor.
                        defect = abs(matrix @ self.ptrs[i] - rhs)
                        limit = 2.0e-12 * row_norm(matrix)
                        if np.all(defect <= limit):
                            if nonlinear and np.any(abs(matrix @ linearization - rhs) > limit):
                                # The stored RHS contains the limiter evaluated
                                # at the previous iterate. Test that iterate
                                # against its own equation and reassemble.
                                converged = False
                                continue
                            break
                        converged = False
                    if nonlinear:
                        if (
                            count in (5, 13, 25)
                            and np.max(abs(self.ptrs[i] - linearization)) > 1.0e-11
                        ):
                            from mf6pqc.coupling.tvd import FaceStencil

                            stencil = FaceStencil.optional(self, i)
                            candidate = (
                                None
                                if stencil is None
                                else stencil.predict_scalar(matrix, rhs, linearization)
                            )
                            if candidate is not None:
                                self.ptrs[i][:] = candidate
                                history.clear()
                                converged = False
                                continue
                        predictor = self._tvd_predictor(matrix, rhs)
                    else:
                        predictor = spsolve(matrix, rhs)
                    if not np.all(np.isfinite(predictor)):
                        raise ConvergenceError("Non-finite MODFLOW direct predictor")
                    self.ptrs[i][:] = predictor
                    d = self.diagnostics
                    d["transport_direct_predictors"] = d.get("transport_direct_predictors", 0) + 1
                if nonlinear and not converged:
                    # Damp/accelerate the native limiter fixed point when a
                    # sharp front crosses multiple cells during one step.
                    x = self.ptrs[self.ids.index(sid)]
                    change = x - linearization
                    if len(history) > 5:
                        history.pop(0)
                    if history and np.max(abs(change)) > 1.0e-9:
                        diff = np.asarray([r - change for r, _ in history]).T
                        weights = np.linalg.lstsq(diff, -change, rcond=1.0e-10)[0]
                        if abs(weights).sum() <= 4.0:
                            trial = x + weights @ np.asarray([y - x for _, y in history])
                            history.append((change, x.copy()))
                            x[:] = trial
                        else:
                            history.clear()
                            x[:] = linearization + 0.5 * change
                    else:
                        history.clear()
                        history.append((change, x.copy()))
                if converged:
                    break
        finally:
            self.api.finalize_solve(sid)
        if not converged:
            self.sim.modflow_convergence_failures.append(
                dict(solution_id=sid, iterations=count, time_days=self.state.current_time)
            )
            msg = f"Matrix transport MODFLOW solution {sid} did not converge"
            if nonlinear:
                component = self.sim.components[self.ids.index(sid)]
                msg += (
                    f" for TVD component {component} at step {self.state.logical_step + 1}. "
                    f"Refine the TDIS step (dt={self.state.current_dt:g} days)."
                )
            raise ConvergenceError(msg)

    def source(self, i, value):
        nodes = self.nodes[i].astype(int) - 1
        if self.counts[i][0] != self.n or not np.array_equal(np.sort(nodes), np.arange(self.n)):
            raise ConfigurationError(
                "Matrix transport SRC must cover every active cell exactly once"
            )
        self.sources[i][:] = value[nodes]
        if self.water is not None:
            self.water.check(self.ibounds[i], self.imposed[i], nodes)
            self.sources[i][:] += self.water.correction[i, nodes] * (self.ibounds[i][nodes] > 0)
        if self.imposed is not None:
            self.sources[i][:] += self.imposed[i]

    def retain_sources(self):
        """Preserve the user's SRC input in package order across Picard solves."""
        self.imposed = [ptr.copy() for ptr in self.sources]

    def restore_sources(self):
        if self.imposed is not None:
            for ptr, values in zip(self.sources, self.imposed, strict=True):
                ptr[:] = values
            self.imposed = None

    def unreacted(self, old, *, density=None):
        self.api.prepare_solve(self.flow)
        apply_storage(self.sim, self.flow)
        if density is not None:
            self.sim.density_ptr[:] = density
        self.solve(self.flow)
        if density is not None and not np.array_equal(self.sim.density_ptr, density):
            raise ConvergenceError("BUY overwrote the interpolated PHREEQC density")
        if self.water is not None:
            self.water.prepare(old, self.state.current_dt)
        for i, sid in enumerate(self.ids):
            free = self.ibounds[i] > 0
            self.ptrs[i][free] = old[i, free]
            self.api.prepare_solve(sid)
            if self.water is not None:
                free = self.ibounds[i] > 0
                self.old[i][free] = old[i, free]
            if self.imposed is None and self.state.logical_step == 0 and np.any(self.sources[i]):
                raise ConfigurationError(
                    "Matrix transport reserves SRC for reactions; initialize its mass rates to zero"
                )
            self.source(i, np.zeros(self.n))
            # Near-zero signed charge is often charge-balance roundoff. Keep
            # its old field as the IMS initial guess to avoid BCGS breakdown.
            self.ptrs[i][free] = old[i, free] if np.max(abs(old[i])) < 1e-10 else 0.0
            self.solve(sid)
        base = np.array(self.ptrs)
        if self.water is not None:
            base[:, self.water.dry] = 0.0
        return base, self.matrices()

    def matrices(self):
        from scipy.sparse import csr_matrix

        return [csr_matrix((v.copy(), ja, ia), shape=(self.n, self.n)) for v, ja, ia in self.csr]

    def commit(self, old, concentrations, rates, *, repeat=False):
        for i, sid in enumerate(self.ids):
            if not np.any(rates[i]) and not repeat:
                continue
            free = self.ibounds[i] > 0
            self.ptrs[i][free] = old[i, free]
            self.api.prepare_solve(sid)
            self.old[i][free] = old[i, free]
            self.source(i, rates[i] * self.volume)
            self.ptrs[i][free] = concentrations[i, free]
            self.solve(sid)
        result = np.array(self.ptrs)
        if self.water is not None:
            result[:, self.water.dry] = 0.0
        return result
