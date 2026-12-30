"""Audit accepted TVD substeps from scripts/xie_timestep.py --tvd.

Usage: python scripts/check_tvd.py B3_final.npz B3_fine.npz
The solver never imports this file. Mineral formulae are transcribed
independently for the three advective verification models.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FORMULAE = {
    "Calcite": {"Ca": 1, "C": 1, "O": 3},
    "Gypsum": {"Ca": 1, "S": 1, "O": 6, "H": 4},
    "Ferrihydrite": {"Fe": 1, "O": 3, "H": 3},
    "Jarosite": {"K": 1, "Fe": 3, "S": 2, "O": 14, "H": 6},
    "Gibbsite": {"Al": 1, "O": 3, "H": 3},
    "Siderite": {"Fe": 1, "C": 1, "O": 3},
}


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def elements(data):
    return np.asarray(
        [i for i, name in enumerate(data["ions"]) if name not in {"H", "O", "Charge"}]
    )


def mass_balance(data):
    """Aqueous plus mineral inventory minus the two integrated GHB exchanges."""
    ids = np.flatnonzero(data["ions"] != "Charge")
    names = data["ions"][ids]
    stoich = np.array(
        [[FORMULAE[mineral].get(name, 0) for mineral in data["names"]] for name in names]
    )
    start = (data["init"][ids] * data["phi0"] + stoich @ data["m0"]) @ data["litres"]
    inventory = data["sub_aqueous"][:, ids] + data["sub_solid"] @ stoich.T
    inlet = data["sub_in_rate"][:, ids] * data["sub_dt"][:, None]
    outlet = data["sub_out_rate"][:, ids] * data["sub_dt"][:, None]
    if np.any(inlet < 0) or np.any(outlet > 0):
        raise ValueError("Unexpected sign of an external element flux")
    defect = inventory - start - np.cumsum(inlet + outlet, axis=0)
    scale = start + np.cumsum(inlet, axis=0)
    local = np.diff(inventory, axis=0, prepend=start[None, :]) - inlet - outlet
    q = list(data["ions"]).index("Charge")
    initial_charge = (data["init"][q] * data["phi0"]) @ data["litres"]
    charge_exchange = (data["sub_in_rate"][:, q] + data["sub_out_rate"][:, q]) * data["sub_dt"]
    charge = data["sub_aqueous"][:, q] - initial_charge - np.cumsum(charge_exchange)
    return {
        "max_charge_equivalents": abs(charge).max(),
        "elements": names,
        "initial_mol": start,
        "max_step_mol": abs(local).max(axis=0),
        "max_cumulative_mol": abs(defect).max(axis=0),
        "max_relative": (abs(defect) / scale).max(axis=0),
        "final_mol": defect[-1],
    }


def hydraulic_errors(data):
    """Independent series-resistance solution for the three unit-area columns.

    Both GHB conductances represent the outer half cells. At each scheduled
    interval the previous endpoint K is used by the *first* accepted flow
    solve. Saved heads coincide with this solve only on unsplit intervals.
    """
    k0 = 0.000116 * 86400.0
    phi, phi0 = data["phi"], data["phi0"]
    predicted = k0 * (phi / phi0) ** 3 * ((1.0 - phi0) / (1.0 - phi)) ** 2
    previous = np.vstack((np.full_like(phi0, k0), data["K"][:-1]))
    resistance = (data["litres"] / 1000.0) / previous
    flow = 0.007 / resistance.sum(axis=1)
    head = 0.007 - flow[:, None] * (np.cumsum(resistance, axis=1) - 0.5 * resistance)
    first = np.r_[0, np.cumsum(data["substeps"][:-1].astype(int))]
    single = data["substeps"] == 1
    qerr = abs(flow + data["sub_q_out"][first])
    return dict(
        conductivity_relative=abs(data["K"] / predicted - 1.0).max(),
        outlet_absolute=qerr.max(),
        outlet_relative=(qerr / flow).max(),
        water_imbalance=abs(data["sub_q_in"] + data["sub_q_out"]).max(),
        head_absolute=abs(data["head"] - head)[single].max(initial=0.0),
        heads_compared=int(single.sum()),
    )


def verify(data):
    if not (
        data["finished"]
        and data["advection"] == "TVD"
        and data["method"] == "SIA"
        and data["diag_variant"] == "mass_action"
        and not data["full_integrations"]
    ):
        raise ValueError("Expected a complete accelerated SIA run with native TVD")
    for key, values in data.items():
        if values.dtype.kind in "fi" and not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite values in {key}")
    times = data["sub_days"]
    if not (np.all(np.diff(times, prepend=0) > 0) and np.all(data["sub_dt"] > 0)):
        raise ValueError("The accepted time axis is not strictly increasing")
    np.testing.assert_allclose(times[-1], 365.0 * data["constants"][3], rtol=0, atol=1.0e-6)
    end = np.cumsum(data["substeps"].astype(int)) - 1
    np.testing.assert_array_equal(np.bincount(data["sub_parent"]), data["substeps"])
    np.testing.assert_array_equal(times[end], data["days"])
    np.testing.assert_allclose(
        np.diff(times, prepend=0.0), data["sub_dt"], rtol=1.0e-9, atol=1.0e-10
    )
    np.testing.assert_equal(
        data["run_cells"], data["sub_calls"].sum() + data["rejected_chemistry_calls"].sum()
    )
    np.testing.assert_allclose(
        data["minerals"] @ data["litres"], data["sub_solid"][end], rtol=1.0e-12, atol=1.0e-10
    )
    np.testing.assert_allclose(
        (data["component"] * data["phi"][:, None, :]) @ data["litres"],
        data["sub_aqueous"][end],
        rtol=1.0e-12,
        atol=1.0e-10,
    )
    porosity = data["phi0"] - np.einsum("i,tij->tj", data["vm"], data["minerals"] - data["m0"])
    np.testing.assert_allclose(porosity, data["phi"], rtol=0, atol=1.0e-10)
    if np.any(data["component"][:, elements(data)] < 0) or np.any(data["minerals"] < 0):
        raise ValueError("Negative element or mineral inventory")
    for key, limit in (
        ("sub_kinetic", data["tolerance"]),
        ("sub_gwt", 2.0e-12),
        ("sub_closure", 2.0e-12),
        ("max_transport_residual", 2.0e-12),
    ):
        if data[key].max() > limit:
            raise ValueError(f"{key} exceeds {limit}")
    balance = mass_balance(data)
    if not np.all(balance["max_relative"] < 1.0e-8):
        raise ValueError(f"Element inventory mismatch: {balance}")
    balance.update(hydraulic_errors(data))
    return balance


def snapshots(coarse, fine):
    """Compare physical fields at common times only, without interpolation."""
    for key in ("ions", "names", "litres", "init", "m0", "phi0"):
        np.testing.assert_array_equal(coarse[key], fine[key])
    for i, time in enumerate(coarse["days"]):
        j = min(int(np.searchsorted(fine["days"], time)), len(fine["days"]) - 1)
        if j > 0 and abs(fine["days"][j - 1] - time) < abs(fine["days"][j] - time):
            j -= 1
        if abs(fine["days"][j] - time) > 1.0e-7:
            continue
        diff = {}
        for k in ("minerals", "component", "phi", "K", "head"):
            diff[k] = np.abs(coarse[k][i] - fine[k][j])
        diff["elements"] = diff["component"][elements(coarse)]
        diff["discharge"] = abs(coarse["ghb"][i, 1] - fine["ghb"][j, 1])
        yield time / 365.0, i, j, diff


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    previous = None
    for path in args.runs:
        data = load(path)
        print(path.name, verify(data))
        print(
            "seconds",
            float(data["elapsed"]),
            "substeps",
            len(data["sub_days"]),
            "retries",
            int(data["retries"].sum()),
            "RunCells",
            int(data["run_cells"]),
        )
        if previous is not None:
            for year, _, _, diff in snapshots(previous, data):
                if abs(year - round(year)) < 1.0e-8 and (
                    year in {1, 10, 100, 120, 130} or year == data["constants"][3]
                ):
                    print(
                        "year",
                        year,
                        "maximum differences",
                        {k: float(np.max(v)) for k, v in diff.items()},
                    )
        previous = data


if __name__ == "__main__":
    main()
