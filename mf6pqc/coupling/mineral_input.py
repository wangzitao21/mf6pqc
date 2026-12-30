"""Conservative recognition of aqueous, saturation-controlled mineral kinetics.

This is deliberately a whitelist, not a BASIC interpreter. Any unrecognised
statement or reaction definition leaves integration to PhreeqcRM. PHREEQC
itself expands the mineral formula; no Python database of mineral names is used.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from mf6pqc.backends import CheckedPhreeqcRM, NativeBackendFactory, file_fingerprint
from mf6pqc.constants import SECONDS_PER_DAY
from mf6pqc.coupling.tst import TSTReaction, UnsupportedKinetics, parse_program


def _require(condition, reason):
    if not condition:
        raise UnsupportedKinetics(reason)


def _number(text):
    value = float(text.lower().replace("d", "e"))
    _require(np.isfinite(value) and value >= 0, "invalid kinetic parameter")
    return value


def _bounds(lines, keyword):
    starts = [i for i, line in enumerate(lines) if line.split()[0].lower() == keyword]
    _require(len(starts) == 1, f"expected a single {keyword} block")
    start = starts[0]
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lower() == "end"), None)
    _require(end is not None, f"unterminated {keyword} block")
    return lines[start + 1 : end]


def _parse_rates(block):
    """Match complete numbered programs, including order, mineral and endpoint cap."""
    programs = {}
    name = None
    for line in block:
        if name is None:
            _require(
                re.fullmatch(r"[\w.+()-]+", line) and line not in programs,
                "non-standard RATES name or duplicate definition",
            )
            name = line
            body = []
            previous = -1
            continue
        if line.lower() == "-start" and not body:
            continue
        if line.lower() == "-end":
            programs[name] = body
            name = None
            continue
        number, _, expression = line.partition(" ")
        _require(number.isdecimal() and int(number) > previous, "non-standard BASIC line order")
        previous = int(number)
        body.append(expression.strip())
    _require(name is None and programs, "incomplete RATES")
    return programs


def _read_laws(text):
    lines = [" ".join(line.partition("#")[0].split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    # PHASES and user-defined alternative stoichiometries are intentionally
    # excluded: the formula lookup must refer to the same database as the law.
    for line in lines:
        _require(
            ";" not in line
            and not line.casefold().startswith("include$")
            and not re.match(
                r"(?i)^(?:include\$|copy|delete|run_cells|(?:kinetics|solution)_(?:modify|raw)|"
                r"phases|reaction|mix|solid_solutions|equilibrium_phases|exchange|surface|gas_phase)\b",
                line,
            ),
            "additional PHREEQC definitions",
        )
    _require(
        sum(line.split()[0].lower() == "user_punch" for line in lines) <= 1,
        "custom selected output",
    )
    laws = _parse_rates(_bounds(lines, "rates"))
    kinetics = _bounds(lines, "kinetics")
    data = {}
    for line in kinetics:
        if line in laws:
            _require(line not in data, "duplicate KINETICS name")
            current = data[line] = {}
            continue
        kw, *values = line.lower().split()
        _require(
            data
            and kw in {"-m", "-m0", "-parms", "-tol", "-cvode", "-cvode_steps", "-bad_step_max"}
            and kw not in current,
            "unsupported KINETICS option",
        )
        current[kw] = values
    _require(data.keys() == laws.keys(), "incomplete reaction network")
    result = {}
    for name, params in data.items():
        _require(len(params.get("-m0", [])) == 1, "missing initial mineral amount")
        ref = _number(params["-m0"][0])
        values = [float(value.lower().replace("d", "e")) for value in params.get("-parms", [])]
        _require(np.isfinite(values).all(), "nonfinite kinetic parameter")
        result[name] = parse_program(name, laws[name], ref, values)
    return result


def tighter_kinetics(sim):
    """One optional accuracy retry for a uniform native KINETICS block.

    Only explicitly specified tolerances can be tightened. Never guess the
    reactants in a mixed cell or add a component to an existing assemblage.
    """
    ids = sim.kinetics_ids
    if (
        ids is None
        or not isinstance(sim.backend_factory, NativeBackendFactory)
        or sim.chemistry.input_revision != sim.phreeqc_rm.definition_revision
        or sim.sia_atol <= 0
        or sim.phreeqc_rm.GetUnitsKinetics() != 0
    ):
        return None
    active = np.flatnonzero(ids >= 0)
    if not active.size or np.unique(ids[active]).size != 1:
        return None
    info = sim.input_provenance["chemistry_input"]
    if file_fingerprint(info["path"])["sha256"] != info["sha256"]:
        return None
    text = Path(info["path"]).read_text(encoding="utf-8-sig")
    if re.search(r"(?im)^\s*(?:include\$|copy\s|kinetics_modify|kinetics_raw)", text):
        return None
    lines = [s.partition("#")[0].strip() for s in text.splitlines()]
    block = _bounds([s for s in lines if s], "kinetics")
    names = set(sim.phreeqc_rm.GetKineticReactions())
    component = None
    tolerances = {}
    for line in block:
        if line in names and re.fullmatch(r"[\w.+()-]+", line):
            component = line
        elif line.lower().startswith("-tol ") and component:
            tolerances[component] = _number(line.split()[1])
            component = None
    if not names or names != tolerances.keys() or min(tolerances.values()) <= 0:
        return None
    water = np.min((sim.porosity * sim.saturation)[active])
    limit = 0.01 * min(sim.sia_atol * water, min(tolerances.values()))
    if limit <= 0:
        return None
    instructions = []
    for i in active:
        instructions.append(f"KINETICS_MODIFY {i}")
        instructions.extend(f"-component {name}\n-tol {limit:.17g}" for name in sorted(names))
    return limit, "\n".join(instructions) + "\nEND\n"


def _formulas(sim, names):
    """Query the native PHASE_FORMULA$ function in an isolated one-cell module."""
    components = sim.components
    _require(all(re.fullmatch(r"[\w.+()-]+", c) for c in components), "component name")
    size = len(components)
    code = []
    for name in names:
        code.append(f'w$=PHASE_FORMULA$("{name}",cnt,el$,x)')
        code.extend(f"p{i}=0" for i in range(size + 1))
        code.extend(["FOR j=1 TO cnt", "v=0"])
        code.extend(f'IF el$(j)="{c}" THEN p{i}=x(j): v=1' for i, c in enumerate(components))
        code.extend(
            [
                f"IF v=0 THEN p{size}=1",
                "NEXT j",
                "PUNCH " + ",".join(f"p{i}" for i in range(size + 1)),
            ]
        )
    headings = " ".join(f"v{i}" for i in range(len(names) * (size + 1)))
    query = [
        "SELECTED_OUTPUT 1",
        "-reset false",
        "-high_precision true",
        "USER_PUNCH 1",
        "-headings " + headings,
        "-start",
    ]
    query.extend(f"{10 * (i + 1)} {v}" for i, v in enumerate(code))
    query.extend(["-end", "END"])
    rm = CheckedPhreeqcRM(sim.backend_factory.create_phreeqcrm(1, 1))
    try:
        rm.SetScreenOn(False)
        rm.SetSelectedOutputOn(True)
        rm.SetComponentH2O(False)
        rm.LoadDatabase(sim.input_provenance["database"]["path"])
        rm.RunString(False, True, False, "SOLUTION 0\npH 7\nEND\n")
        rm.RunString(True, False, False, "\n".join(query) + "\n")
        rm.FindComponents()
        rm.InitialPhreeqc2Module(np.array([0, -1, -1, -1, -1, -1, -1], dtype=np.int32))
        rm.SetTimeStep(0.0)
        rm.RunCells()
        table = np.asarray(rm.GetSelectedOutput()).reshape(len(names), size + 1)
        _require(
            np.all(table[:, -1] == 0)
            and np.all(np.isfinite(table))
            and np.all(np.any(table[:, :-1] != 0, axis=1)),
            "mineral formula not represented",
        )
        return [
            {c: float(v) for c, v in zip(components, row[:-1], strict=True) if v} for row in table
        ]
    finally:
        rm.MpiWorkerBreak()


def ensure_mineral_columns(sim, headings):
    """Fill in missing inventory/transfer columns only for verified TST inputs.

    Leave all user columns in their original order. Internally added outputs
    go to a separate numbered table so existing BASIC programs are unchanged.
    """
    rm = sim.phreeqc_rm
    if not isinstance(sim.backend_factory, NativeBackendFactory) or sim.kinetics_ids is None:
        return headings
    names = list(rm.GetKineticReactions())
    fields = {}
    for name in names:
        if name not in headings:
            fields[name] = f'KIN("{name}")'
        if "d_" + name not in headings:
            fields["d_" + name] = f'KIN_DELTA("{name}")'
    if (
        sim.if_update_density
        and not sim.use_phreeqc_calculated_density
        and sim.density_output_heading == "RHO"
        and "RHO" not in headings
    ):
        fields["RHO"] = "RHO"
    if not fields:
        return headings
    try:
        text = Path(sim.input_provenance["chemistry_input"]["path"]).read_text(encoding="utf-8-sig")
        if set(_read_laws(text)) != set(names):
            return headings
    except (ValueError, ArithmeticError, OSError):
        return headings
    if sim.if_update_porosity_K and not set(names) <= set(sim.mineral_molar_volumes):
        return headings
    number = rm.add_diagnostics(fields)
    if headings:
        rm.extra_output = number
    else:
        rm.user_output = number
    rm.generated_columns = fields
    sim.chemistry.input_revision = rm.definition_revision
    rm.RunCells()
    return [*headings, *fields]


def mineral_reactions(sim):
    """Return rate metadata only when the entire input is supported."""
    ids = sim.chemistry.kinetics_ids
    _require(
        isinstance(sim.backend_factory, NativeBackendFactory)
        and ids is not None
        and sim.chemistry.input_revision == sim.phreeqc_rm.definition_revision
        and sim.phreeqc_rm.GetUnitsKinetics() == 0
        and set(sim.initial_condition_modules) == {"solution", "kinetics"}
        and not sim.componentH2O
        and not sim.solution_density_volume
        and not sim.energy_enabled
        and not sim.has_water_only_sinks
        and sim.phreeqc_rm.GetChemistryCellCount() == sim.nxyz
        and "H" in sim.components
        and "O" in sim.components,
        "requires unmixed aqueous solutions with only kinetic minerals",
    )
    for key in ("chemistry_input", "database"):
        info = sim.input_provenance[key]
        _require(
            file_fingerprint(info["path"])["sha256"] == info["sha256"], "input changed since setup"
        )
    text = Path(sim.input_provenance["chemistry_input"]["path"]).read_text(encoding="utf-8-sig")
    laws = _read_laws(text)
    header = re.search(r"(?im)^\s*kinetics\s+(\d+)\s*(?:#.*)?$", text)
    _require(header and np.all((ids == -1) | (ids == int(header[1]))), "kinetic cell mapping")
    names = list(laws)
    _require(set(names) == set(sim.phreeqc_rm.GetKineticReactions()), "kinetic names do not match")
    # Only a verified output layout may supply the mineral and affinity rows.
    punches = []
    lines = [line.partition("#")[0].strip() for line in text.splitlines()]
    previous = -1
    block = (
        _bounds([line for line in lines if line], "user_punch")
        if any(line.lower().startswith("user_punch") for line in lines)
        else []
    )
    for statement in block:
        if statement.lower().startswith(("-headings", "-start", "-end")):
            continue
        punch = re.fullmatch(r"(?i)(\d+)\s+punch\s+(.+)", statement)
        _require(punch and int(punch[1]) > previous, "custom USER_PUNCH program")
        previous = int(punch[1])
        terms = "".join(punch[2].casefold().split()).split(",")
        _require(
            not any(re.search(r"\b(?:put|save|punch|goto|gosub)\b", t) for t in terms),
            "stateful USER_PUNCH program",
        )
        punches.extend(terms)
    punches.extend(v.casefold() for v in sim.phreeqc_rm.generated_columns.values())
    # Standard SELECTED_OUTPUT fields precede the USER_PUNCH columns.
    punches = [""] * (len(sim.headings) - len(punches)) + punches
    _require(len(punches) == len(sim.headings), "unrecognised selected output")
    for name in names:
        for h, func in ((name, "kin"), ("d_" + name, "kin_delta"), ("SI_" + name, "si")):
            if func == "si" and h not in sim.headings:
                continue
            _require(
                sim.headings.count(h) == 1
                and punches[sim.headings.index(h)] == f'{func}("{name.casefold()}")',
                f"missing or ambiguous {h} output",
            )
    enabled = ids >= 0
    result = []
    for name, formula in zip(names, _formulas(sim, names), strict=True):
        power, ref, rate, minimum, eta, expression = laws[name]
        _require(
            np.all(sim.selected_output[sim.headings.index(name)] >= minimum * enabled),
            "initial amount below the kinetic dissolution limit",
        )
        result.append(
            TSTReaction(
                name,
                formula,
                rate * SECONDS_PER_DAY * enabled,
                surface_exponent=power,
                reference_amount=ref if power else 1.0,
                minimum_amount=minimum * enabled,
                saturation_index_heading=("SI_" + name if "SI_" + name in sim.headings else None),
                prefactor=expression,
                affinity_power=eta,
            ).validated(allow_linear_surface=True)
        )
    return tuple(result)
