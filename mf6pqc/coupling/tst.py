"""Recognise separable TST rate laws in PHREEQC BASIC, without executing Python.

Factor a side-effect-free expression into a solution-dependent prefactor,
(M/M0)^p, (1-SR^eta) and TIME. PHREEQC itself evaluates the prefactor at
trial states. Unknown constructs require native integration of the entire cell.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import NamedTuple

from mf6pqc.kinetics import KineticReaction


class UnsupportedKinetics(ValueError):
    """Use the original PHREEQC operator."""


@dataclass(frozen=True)
class TSTReaction(KineticReaction):
    prefactor: str | None = None
    affinity_power: float = 1.0


class Law(NamedTuple):
    power: float
    reference: float
    rate: float
    minimum: float
    affinity_power: float
    expression: str | None


@dataclass(frozen=True)
class _Term:
    coefficient: float | str = 1.0
    surface: float = 0.0
    time: int = 0
    affinity: float = 0.0

    def scalar(self):
        if self.surface or self.time or self.affinity:
            raise UnsupportedKinetics("nonseparable TST expression")
        return self.coefficient

    def constant(self):
        value = self.scalar()
        if not isinstance(value, float):
            raise UnsupportedKinetics("a constant exponent is required")
        return value


def _check(ok):
    if not ok:
        raise UnsupportedKinetics("unknown or nonseparable kinetic expression")


def _literal(v):
    return format(v, ".17g") if isinstance(v, float) else v


_OPS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
    ast.Pow: ("^", math.pow),
}


def _combine(a, b, op):
    token, fn = _OPS[op]
    if isinstance(a, float) and isinstance(b, float):
        value = fn(a, b)
        _check(math.isfinite(value))
        return value
    if op is ast.Mult and a == 1.0:
        return b
    if op in (ast.Mult, ast.Div) and b == 1.0:
        return a
    expression = f"({_literal(a)}{token}{_literal(b)})"
    _check(len(expression) < 2048)
    return expression


def _symbol(node):
    return node.id.lower() if isinstance(node, ast.Name) else ""


class _Program:
    def __init__(self, name, reference, parameters):
        self.name = name.casefold()
        self.reference = reference
        self.parameters = parameters
        self.variables = {}

    def _affinity(self, node):
        """Return eta for SR(name)^eta or 10^(SI(name)*eta)."""
        power = 1.0
        function = "sr"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.left, ast.Constant) and node.left.value == 10:
                node = node.right
                function = "si"
                if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Mult)):
                    power = self.term(node.right).constant()
                    if isinstance(node.op, ast.Div):
                        power = 1.0 / power
                    node = node.left
            else:
                power = self.term(node.right).constant()
                node = node.left
        if (
            isinstance(node, ast.Call)
            and _symbol(node.func) == function
            and not node.keywords
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and str(node.args[0].value).casefold() == self.name
        ):
            _check(power > 0)
            return power
        return None

    def term(self, x):
        if isinstance(x, ast.Constant) and type(x.value) in (float, int):
            _check(math.isfinite(x.value))
            return _Term(float(x.value))
        if isinstance(x, ast.Name):
            key = _symbol(x)
            if key in self.variables:
                return self.variables[key]
            if key == "time":
                return _Term(time=1)
            if key == "m0":
                return _Term(self.reference)
            if key == "m":
                _check(self.reference > 0)
                return _Term(self.reference, surface=1.0)
            if key in {"tk", "tc", "mu", "rho", "soln_vol"}:
                return _Term(key.upper())
        if isinstance(x, ast.UnaryOp) and isinstance(x.op, (ast.USub, ast.UAdd)):
            value = self.term(x.operand).scalar()
            return _Term(_combine(-1.0, value, ast.Mult) if isinstance(x.op, ast.USub) else value)
        if isinstance(x, ast.Call) and len(x.args) == 1 and not x.keywords:
            name = _symbol(x.func)
            arg = x.args[0]
            if name == "parm":
                _check(
                    isinstance(arg, ast.Constant)
                    and type(arg.value) is int
                    and 1 <= arg.value <= len(self.parameters)
                )
                return _Term(self.parameters[arg.value - 1])
            if name in {"act", "tot", "mol", "la", "lm", "rate_pk", "rate_svd", "rate_hermanska"}:
                _check(
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and re.fullmatch(r"[\w.+():-]+", arg.value)
                )
                return _Term(f'{name.upper()}("{arg.value}")')
            if name in {"exp", "log", "log10", "abs", "sqr"}:
                arg_value = self.term(arg).scalar()
                return _Term(f"{name.upper()}({_literal(arg_value)})")
        if isinstance(x, ast.BinOp) and type(x.op) in _OPS:
            op = type(x.op)
            if op is ast.Div and _symbol(x.left) == "m" and _symbol(x.right) == "m0":
                _check(self.reference > 0)
                return _Term(surface=1.0)
            left = self.term(x.left)
            if op is ast.Sub and left == _Term():
                eta = self._affinity(x.right)
                if eta is not None:
                    return _Term(affinity=eta)
            right = self.term(x.right)
            if op is ast.Mult:
                _check(not (left.affinity and right.affinity))
                return _Term(
                    _combine(left.coefficient, right.coefficient, op),
                    left.surface + right.surface,
                    left.time + right.time,
                    left.affinity or right.affinity,
                )
            if op is ast.Div:
                return _Term(
                    _combine(left.coefficient, right.scalar(), op),
                    left.surface,
                    left.time,
                    left.affinity,
                )
            if op is ast.Pow and left.surface:
                _check(left.coefficient == 1.0 and not left.time and not left.affinity)
                return _Term(surface=left.surface * right.constant())
            return _Term(_combine(left.scalar(), right.scalar(), op))
        raise UnsupportedKinetics(f"unsupported BASIC term in {self.name}")

    def parse(self, expression):
        # Only the arithmetic syntax shared with BASIC is accepted. In
        # particular, reject comments, Python string escapes and extra code.
        _check(len(expression) <= 2048 and not re.search(r"['\\;:#]|\*\*", expression))
        try:
            tree = ast.parse(expression.replace("^", "**").strip(), mode="eval")
            _check(sum(1 for _ in ast.walk(tree)) < 256)
            return self.term(tree.body)
        except (SyntaxError, RecursionError, ArithmeticError, TypeError) as exc:
            raise UnsupportedKinetics(f"unsupported RATES expression for {self.name}") from exc

    def read(self, lines):
        _check(len(lines) >= 1)
        bound = None
        guard = False
        for line in lines[:-1]:
            cap = re.fullmatch(
                r"if\s+(\w+)\s*>\s*0\s+and\s+\1\s*>\s*m\s*-\s*parm\((\d+)\)\s+then\s+\1\s*=\s*m\s*-\s*parm\(\2\)",
                line,
                re.I,
            )
            if cap:
                _check(not bound and 1 <= int(cap[2]) <= len(self.parameters))
                bound = (cap[1].lower(), self.parameters[int(cap[2]) - 1])
                continue
            _check(not bound)
            conditional = re.fullmatch(
                r"if\s+m\s*>\s*0\s+then\s+(\w+)\s*=\s*(.*?)\s+else\s+\1\s*=\s*0", line, re.I
            )
            assignment = conditional or re.fullmatch(
                r"(?:let\s+)?([a-z]\w*)\s*=\s*(.+)", line, re.I
            )
            _check(assignment)
            key = assignment[1].lower()
            _check(key not in {"m", "m0", "time", "tk", "tc", "mu", "rho", "soln_vol"})
            value = self.parse(assignment[2])
            if conditional:
                _check(value.surface > 0)
                guard = True
            self.variables[key] = value
        saved = re.fullmatch(r"save\s+(.+)", lines[-1], re.I)
        _check(saved)
        rate = self.parse(saved[1])
        _check(rate.time == 1 and rate.affinity > 0 and 0 <= rate.surface <= 1)
        _check(not guard or rate.surface > 0)
        if bound:
            _check(self.variables.get(bound[0]) == rate and bound[1] >= 0)
        coef = rate.coefficient
        _check(isinstance(coef, str) or coef >= 0.0)
        return Law(
            rate.surface,
            self.reference,
            1.0 if isinstance(coef, str) else coef,
            bound[1] if bound else 0.0,
            rate.affinity,
            coef if isinstance(coef, str) else None,
        )


def parse_program(name, lines, reference, parameters):
    return _Program(name, reference, parameters).read(lines)
