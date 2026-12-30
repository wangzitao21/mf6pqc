"""Conservative TVD predictor for the MF6 GWT-ADV deferred correction.

The limiter uses the largest inflow to the donor, as in TVDScheme.f90.
The predictor only proposes a new RHS. A converged *native* TVD solve and
a fresh evaluation of its equation are mandatory before accepting a step.
"""

from __future__ import annotations

import numpy as np

from mf6pqc.utils import get_gwt_model_name


class FaceStencil:
    """Directed connected faces for one fixed flow solution."""

    @classmethod
    def optional(cls, *args):
        """A missing internal stencil disables only the optional predictor."""
        from xmipy.errors import XMIError

        try:
            return cls(*args)
        except (XMIError, KeyError):
            return None

    def __init__(self, transport, i):
        model = get_gwt_model_name(transport.sim.components[i]).upper()
        ptr = transport.ptr
        ia = ptr(model + "/CON/IA").astype(int) - 1
        ja = ptr(model + "/CON/JA").astype(int) - 1
        jas = ptr(model + "/CON/JAS").astype(int) - 1
        distances = ptr(model + "/CON/CL1") + ptr(model + "/CON/CL2")
        q = ptr(model + "/FMI/GWFFLOWJA")
        # Use one orientation of each pair. A positive q is inflow to row i.
        cell = np.repeat(np.arange(transport.n), np.diff(ia))
        present = transport.ibounds[i] != 0
        keep = (q > 0) & (cell != ja) & present[cell] & present[ja] & (jas >= 0)
        edges = np.flatnonzero(keep)
        recipient = cell[edges]
        donor = ja[edges]
        best = np.zeros(transport.n)
        np.maximum.at(best, recipient, q[edges])
        # Resolve equal fluxes by the first position in the native JA row.
        first = np.full(transport.n, len(ja))
        maximum = edges[q[edges] == best[recipient]]
        np.minimum.at(first, cell[maximum], maximum)
        upstream = first[donor]
        has = upstream < len(ja)
        self.up = donor[has]
        self.down = recipient[has]
        self.far = ja[upstream[has]]
        self.q = q[edges[has], None]
        self.ratio = (distances[jas[edges[has]]] / distances[jas[upstream[has]]])[:, None]
        self.active = transport.ibounds[i] > 0
        self.columns = slice(None)

    def predict_scalar(self, matrix, rhs, linearization):
        """Safeguarded semismooth solve for *one* fixed-source GWT predictor.

        Differentiate the limited face flux only. Never include kinetic
        derivatives or inter-component blocks. MF6 reassembles and judges
        convergence after this optional predictor.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve

        def correction(x):
            return self.correction(x[:, None])[:, 0] * self.active

        linear_rhs = rhs - correction(linearization)

        def defect(x):
            return matrix @ x - linear_rhs - correction(x)

        f = linearization
        residual = defect(f)
        start = norm = np.linalg.norm(residual)
        for _ in range(10):
            delta = f[self.down] - f[self.up]
            rise = (f[self.up] - f[self.far]) * self.ratio[:, 0]
            positive = (rise * delta > 0.0) & (abs(delta) > np.finfo(float).eps)
            u = self.up[positive]
            d = self.down[positive]
            uu = self.far[positive]
            q = self.q[positive, 0]
            coeff = rise[positive] / (delta[positive] + rise[positive])
            a = q * (1.0 - coeff) ** 2 * self.ratio[positive, 0]
            b = q * coeff**2
            v = np.r_[-a, a - b, b]
            r = np.r_[np.tile(u, 3), np.tile(d, 3)]
            cols = np.tile(np.r_[uu, u, d], 2)
            jac = coo_matrix((np.r_[v, -v] * self.active[r], (r, cols)), shape=matrix.shape).tocsr()
            step = spsolve(matrix - jac, -residual)
            if not np.all(np.isfinite(step)):
                break
            for j in range(8):
                trial = f + step * (0.5**j)
                value = defect(trial)
                size = np.linalg.norm(value)
                if size < norm:
                    f, residual, norm = trial, value, size
                    break
            else:
                break
            if norm < max(1.0e-14, 1.0e-9 * start):
                break
        return f if norm < start else None

    def correction(self, c):
        """Add the same limited face mass to the two rows with opposite signs."""
        col = c[:, self.columns]
        dc = col[self.down] - col[self.up]
        rise = (col[self.up] - col[self.far]) * self.ratio
        same = (np.signbit(dc) == np.signbit(rise)) & (abs(dc) > np.finfo(float).eps)
        face = self.q * np.divide(rise * dc, rise + dc, out=np.zeros_like(dc), where=same)
        flux = np.zeros_like(col)
        np.add.at(flux, self.up, face)
        np.add.at(flux, self.down, -face)
        if isinstance(self.columns, slice):
            return flux
        out = np.zeros_like(c)
        out[:, self.columns] = flux
        return out


class TVDResponse(FaceStencil):
    def __init__(self, transport, matrices, factors, active, base):
        ids = [i for i, sid in enumerate(transport.ids) if sid in transport.tvd]
        super().__init__(transport, ids[0])
        self.columns = slice(None) if len(ids) == len(transport.ids) else np.asarray(ids)
        self.scale = np.zeros_like(base)
        for i in ids:
            self.scale[active, i] = 1.0 / matrices[i].diagonal()[active]
        self.factors = factors
        self.base = base
        self.reference = self.correction(base)

    def defect(self, c):
        """Normalized change of the conservative face correction, per GWT row."""
        return (self.correction(c) - self.reference) * self.scale

    def linear_base(self, c):
        """Transport RHS at a single lagged concentration, for projection."""
        return self.base + self.factors.solve(self.defect(c))
