"""Local chemistry predictor and upstream block sweep for TVD Picard."""

from __future__ import annotations

import numpy as np


def buffer_solvent(components, species, minerals):
    """Detect a redundant redox direction in the frozen activity predictor.

    Exclude neutral solvent-only species from this test only. If each
    remaining species and mineral has a consistent set of elemental
    valences, a vanishing dissolved gas pool can leave the effective
    capacity singular in H-2O. A unit proximal term on the change in
    this potential regularizes the predictor. It is reset every time
    PHREEQC is called and is absent from all acceptance equations.
    """
    if "Charge" not in components:
        return False
    h, o, q = (components.index(e) for e in ("H", "O", "Charge"))
    other = np.delete(np.arange(len(components)), [h, o, q])
    keep = (species[q] != 0) | np.any(species[other] != 0.0, axis=0)
    basis = np.column_stack((species[:, keep], minerals))
    rhs = basis[q] - basis[h] + 2.0 * basis[o]
    valence = np.linalg.lstsq(basis[other].T, rhs, rcond=None)[0]
    return bool(np.max(abs(valence @ basis[other] - rhs), initial=0.0) <= 1.0e-12)


class UpstreamSweep:
    """Precondition an iteration by propagating local aqueous responses.

    Keep at most one incoming link per row, with all other transport
    terms and all limiter corrections lagged. The resulting block
    Gauss-Seidel recurrence can be evaluated by parallel prefix doubling
    on the flow graph. No intercell chemistry Jacobian is assembled.
    """

    @classmethod
    def make(cls, matrix):
        from scipy.sparse import issparse

        if not issparse(matrix):
            return None
        a = matrix.tocoo()
        select = (a.row != a.col) & (a.data < 0.0)
        row, col, weight = a.row[select], a.col[select], -a.data[select]
        n = matrix.shape[0]
        best = np.zeros(n)
        np.maximum.at(best, row, weight)
        if best.max() < 0.075 or best.max() > 1.0 + 1.0e-10:
            return None
        parent = np.arange(n)
        mask = weight == best[row]
        parent[row[mask]] = col[mask]
        hops = []
        for _ in range((n - 1).bit_length()):
            hops.append(parent)
            parent = parent[parent]
            if not np.any(best[parent]):
                break
        if np.any(best[parent]) or not hops:
            # Cycles are handled by the ordinary damped Jacobi iteration.
            return None
        return cls(hops, best)

    def __init__(self, hops, weight):
        self.hops = hops
        self.weight = weight[:, None, None]

    def correction(self, capacity, aqueous, residual):
        # Local input s_i = -r_i + w_i v_parent, where v_i is the aqueous
        # increment from that cell's chemical response to s_i.
        inv = np.linalg.inv(capacity)
        response = aqueous @ inv
        source = -residual[..., None]
        update = response @ source
        gain = response * self.weight
        for j, parent in enumerate(self.hops):
            update = update + gain @ update[parent]
            if j + 1 < len(self.hops):
                gain = gain @ gain[parent]
        return (inv @ (source + self.weight * update[self.hops[0]]))[:, :, 0]
