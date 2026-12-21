"""Restricted mathematical expressions, search templates and provenance."""

import ast
from collections import Counter
from dataclasses import dataclass
import math
import operator
import re

import numpy as np
import sympy as sp
import torch


_FUNCTIONS = {
    "log": sp.log,
    "ln": sp.log,
    "log10": lambda x: sp.log(x) / sp.log(10),
    "exp": sp.exp,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "tanh": sp.tanh,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "square": lambda x: x**2,
    "cube": lambda x: x**3,
}
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _dispatch(name):
    def apply(x):
        return getattr(torch if torch.is_tensor(x) else np, name)(x)

    return apply


_MATH = {
    name: _dispatch(name) for name in ("exp", "log", "sqrt", "sin", "cos", "tan", "tanh", "abs")
}
_MATH["Abs"] = _MATH["abs"]


def _parse(text, *, search=False, tie=True):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty equation string")
    try:
        root = ast.parse(text.strip().replace("^", "**"), mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Invalid formula: {text}") from exc
    seeds, slots, names = {}, {}, {}
    count = 0

    def visit(node, fixed=False):
        nonlocal count
        count += 1
        if count > 512:
            raise ValueError("Expression exceeds 512 nodes")
        if isinstance(node, ast.Name) and not node.id.startswith("_"):
            if node.id in _FUNCTIONS:
                raise ValueError(f"Reserved function name {node.id}")
            if search and re.fullmatch(r"p\d+", node.id):
                raise ValueError("Numeric search expressions reserve p0, p1, ...")
            return names.setdefault(node.id, sp.Symbol(node.id))
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            if not math.isfinite(node.value):
                raise ValueError("Nonfinite number")
            if search and not fixed:
                key = node.value if tie else len(slots)
                p = slots.setdefault(key, sp.Symbol(f"p{len(slots)}"))
                seeds[p] = float(node.value)
                return p
            return sp.sympify(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            arg = visit(node.operand, fixed)
            return -arg if isinstance(node.op, ast.USub) else arg
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and (node.func.id in _FUNCTIONS and len(node.args) == 1 and not node.keywords)
        ):
            return _FUNCTIONS[node.func.id](visit(node.args[0], fixed))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            a = visit(node.left, fixed)
            power = isinstance(node.op, ast.Pow)
            if power and any(isinstance(n, ast.Pow) for n in ast.walk(node.right)):
                raise ValueError("Nested exponents are unsupported")
            b = visit(node.right, fixed or power)
            if power and b.is_number and (not b.is_real or abs(float(b)) > 100):
                raise ValueError("Fixed exponents must be real and within [-100, 100]")
            if power and a.is_number and b.is_number:
                return sp.Float(float(a) ** float(b))
            return _BINARY[type(node.op)](a, b)
        raise ValueError(f"Unsupported syntax in {text!r}")

    expr = visit(root)
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I):
        raise ValueError("Expression has no finite real value")
    return expr, seeds, tuple(name for name, v in names.items() if v in expr.free_symbols), count


def complexity(equation):
    """Count nodes of the input expression before simplifying it."""
    return _parse(equation)[3]


def simplify(equation):
    """Return simplified symbolic text. Numerical constants remain fixed."""
    return str(sp.factor_terms(_parse(equation)[0]))


@dataclass(frozen=True)
class Template:
    equation: str
    initial: dict[str, float]
    complexity: int
    original: str

    @property
    def key(self):
        """Canonical key under renaming of a small number of free coefficients."""
        from itertools import permutations

        expr = _parse(self.equation)[0]
        ps = [sp.Symbol(n) for n in self.initial]
        if len(ps) > 5:
            return str(expr)
        return min(str(expr.xreplace(dict(zip(ps, order)))) for order in permutations(ps))


def parameterize(text, *, tie=True):
    """Turn search constants into slots. Preserve integer powers and multiplicities."""
    expr, seeds, _, size = _parse(text, search=True, tie=tie)
    counts = Counter(v for v in sp.preorder_traversal(expr) if v in seeds)
    shared = {v for v, n in counts.items() if n > 1}

    def collapse(e):
        if e.is_Atom:
            return e
        # Adjacent constants e.g. (x+a)+b or a*x/b form one identifiable slot.
        if e.is_Add or e.is_Mul:
            scalar = [arg for arg in e.args if arg.free_symbols <= seeds.keys()]
            model = [collapse(arg) for arg in e.args if arg not in scalar]
            value = e.func(*scalar)
            independent_offset = e.is_Add and any(
                term in seeds and term not in shared for term in scalar
            )
            if value.free_symbols and (independent_offset or not (value.free_symbols & shared)):
                p = sp.Symbol(f"p{len(seeds)}")
                seeds[p] = float(value.xreplace(seeds))
                value = p
            # Remove the redundant offset in a + b*(c + g(x)) while keeping
            # one multiplier for the entire g(x), including signed terms.
            if e.is_Add and value in seeds and value not in shared:
                for pos, term in enumerate(model):
                    k, part = term.as_independent(
                        *[v for v in term.free_symbols if v not in seeds], as_Add=False
                    )
                    if part.is_Add and k.free_symbols <= seeds.keys():
                        offsets = [a for a in part.args if a in seeds and a not in shared]
                        if offsets:
                            seeds[value] += float((k * offsets[0]).xreplace(seeds))
                            model[pos] = k * (part - offsets[0])
            return e.func(value, *model)
        return e.func(*(collapse(arg) for arg in e.args))

    simple = collapse(expr)
    order = list(dict.fromkeys(v for v in sp.preorder_traversal(simple) if v in seeds))
    renamed = simple.xreplace({v: sp.Symbol(f"p{i}") for i, v in enumerate(order)})

    return Template(str(renamed), {f"p{i}": seeds[v] for i, v in enumerate(order)}, size, text)


def deduplicate(equations, *, tie=True):
    """Keep the simplest representative per normalized search template."""
    best = {}
    for raw in equations:
        item = parameterize(raw, tie=tie)
        key = item.key
        if key not in best or item.complexity < best[key].complexity:
            best[key] = item
    return list(best.values())


def _latex_number(value):
    mantissa, _, exponent = f"{value:.6g}".partition("e")
    if exponent:
        return rf"{mantissa} \times 10^{{{int(exponent)}}}"
    return mantissa


def _latex_target(target):
    name = str(target)
    if name.isidentifier() and not name.startswith("_"):
        return sp.latex(sp.Symbol(name))
    # Response column labels can contain spaces and TeX control characters.
    escapes = {c: "\\" + c for c in "&%$#_{}"}
    escapes.update(
        {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    )
    return r"\text{" + name.translate(str.maketrans(escapes)) + "}"


class Formula:
    def __init__(self, text, columns, target, parameters=None):
        self.expr, _, names, self.complexity = _parse(text)
        if target in names:
            raise ValueError("Response cannot appear in its own equation")
        if parameters is None:
            unknown = [s for s in names if s not in columns]
            missing = [s for s in unknown if re.fullmatch(r"x\d+", s)]
            if missing:
                raise ValueError(f"Missing predictor columns: {missing}")
            parameters = unknown
        elif isinstance(parameters, str):
            parameters = [parameters]
        self.params = tuple(parameters)
        if len(set(self.params)) != len(self.params) or not set(self.params) <= set(names):
            raise ValueError(f"Expected distinct parameters present in {text!r}")
        self.variables = tuple(s for s in names if s not in self.params)
        missing = set(self.variables) - set(columns)
        if missing:
            raise ValueError(f"Missing predictor columns: {sorted(missing)}")
        symbols = [sp.Symbol(n) for n in self.variables + self.params]
        self.fn = sp.lambdify(
            symbols, self.expr, modules=[_MATH, "math"], dummify=True, docstring_limit=0
        )

    def __call__(self, x, coeff):
        return self.fn(*x.unbind(-1), *coeff) + x.new_zeros(x.shape[:-1])

    def render(self, values):
        return str(
            self.expr.xreplace({sp.Symbol(k): sp.Float(float(v), 15) for k, v in values.items()})
        )

    def latex(self, target, values, errors):
        # Label each symbol before numeric substitution can merge distinct
        # coefficients or eliminate a coefficient whose estimate is zero.
        labels, signs = {}, {}
        for name, value in values.items():
            symbol = sp.Symbol(name)
            if name in errors:
                se = errors[name]
                width = _latex_number(se) if math.isfinite(se) else r"\mathrm{N/A}"
                labels[symbol] = rf"\left({_latex_number(value)} \pm {width}\right)"
            else:
                if value < 0:
                    signs[symbol] = -symbol
                number = _latex_number(abs(value))
                # Group scientific notation when a coefficient is raised to a power.
                labels[symbol] = rf"\left({number}\right)" if r"\times" in number else number
        rhs = sp.latex(self.expr.xreplace(signs), symbol_names=labels)
        return f"{_latex_target(target)} = {rhs}"

    def affine(self, cols):
        syms = [sp.Symbol(self.variables[j]) for j in cols]
        return not syms or bool(
            self.expr.is_polynomial(*syms) and sp.Poly(self.expr, *syms).total_degree() <= 1
        )
