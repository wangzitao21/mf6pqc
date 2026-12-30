"""Independent component operators in the mineral Picard iteration.

MF6 assembles A_i c_i = b_i + V nu_i dm/dt with a negative diagonal
and dm positive for precipitation. Divide each row by its own diagonal,
giving R_i(c_i - base_i) + d_i nu_i dm = 0, d_i = -V/(dt diag A_i).
Component equations must be applied *before* changing the chemical basis.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from mf6pqc.exceptions import ConfigurationError, ConvergenceError


class StoichiometricCharge:
    """Explicitly chosen dependent Charge, only for fixed-valence chemistry.

    Require B_q = w B_elements for every species and mineral. The Charge
    GWT model gets the difference between required and nominal flux
    divergences. No element is adjusted. This does not impose zero current.
    """

    def __init__(self, components, b, nu):
        self.index = j = components.index("Charge")
        self.keep = np.arange(len(b)) != j
        w, _, rank, _ = np.linalg.lstsq(b[self.keep].T, b[j], rcond=None)
        if (
            rank != len(b) - 1
            or np.max(abs(w @ b[self.keep] - b[j])) > 1.0e-12
            or np.max(abs(w @ nu[self.keep] - nu[j])) > 1.0e-12
            or np.any(nu[j])
        ):
            raise ConfigurationError(
                "Charge is independent in this chemical system; "
                "a fixed-valence identity is required"
            )
        self.coefficients = w

    def defect(self, c):
        return c[:, self.index] - c[:, self.keep] @ self.coefficients

    def reconstruct(self, c, active):
        c[active, self.index] = c[active][:, self.keep] @ self.coefficients

    def source(self, matrix, base, c, volume, active):
        j = self.index
        difference = matrix @ (base[j] - c[:, j])
        return np.where(active, difference / volume, 0.0)


class ComponentTransport:
    """Group equal CSR operators. Never assume equal diffusion or flow direction."""

    def __init__(self, matrices, volume, dt, active, transform, nu):
        self.groups = []
        self.inverse = np.zeros((len(volume), len(matrices)))
        seen = []
        for i, a in enumerate(matrices):
            for j, first in enumerate(seen):
                if first is a or (first != a).nnz == 0:
                    self.groups[j][0].append(i)
                    self.inverse[:, i] = self.inverse[:, self.groups[j][0][0]]
                    break
            else:
                diag = a.diagonal()
                if np.any(diag == 0) or not np.all(np.isfinite(diag)):
                    raise ConvergenceError("Invalid diagonal in a GWT transport operator")
                normalized = diags(1.0 / diag) @ a
                self.groups.append(([i], normalized, splu(normalized.tocsc())))
                seen.append(a)
                self.inverse[active, i] = -volume[active] / (dt * diag[active])
        # Left factor of the local mineral Jacobian, P diag(d_i) nu.
        # The right factor is (P nu).T, *not* its left transpose.
        self.left = transform @ (self.inverse[:, :, None] * nu)

    def __matmul__(self, concentrations):
        value = np.empty_like(concentrations)
        for columns, matrix, _ in self.groups:
            value[:, columns] = matrix @ concentrations[:, columns]
        return value

    def solve(self, rhs):
        value = np.empty_like(rhs)
        for columns, _, factor in self.groups:
            value[:, columns] = factor.solve(rhs[:, columns])
        return value
