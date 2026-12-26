"""Restricted mathematical expressions, search templates and provenance."""

import ast
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import math
import operator
import re
import sys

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


def _sensitive(node):
    """Only plain nonzero scalar divisors and nonnegative integer powers are safe."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id in ("log", "ln", "log10", "sqrt", "tan")
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Pow)):
        value = node.right
        if not isinstance(value, ast.Constant) or type(value.value) not in (int, float):
            return True
        if isinstance(node.op, ast.Div):
            return value.value == 0
        return value.value < 0 or (type(value.value) is float and not value.value.is_integer())
    return False


def _unevaluated(op, a, b):
    # Only for display. SymPy's ordinary constructors can cancel a denominator
    # even before an explicit simplify() or lambdify() call.
    if isinstance(op, ast.Sub):
        return sp.Add(a, sp.Mul(-1, b, evaluate=False), evaluate=False)
    if isinstance(op, ast.Div):
        return sp.Mul(a, sp.Pow(b, -1, evaluate=False), evaluate=False)
    return {ast.Add: sp.Add, ast.Mult: sp.Mul, ast.Pow: sp.Pow}[type(op)](a, b, evaluate=False)


def _tree_value(root, inputs, x):
    """Evaluate validated arithmetic directly, propagating invalid intermediates."""
    invalid = None

    def scalar(value):
        # Fill directly on the input device. new_tensor(value) would stage
        # every numeric literal and fixed coefficient via host memory on CUDA.
        return x.new_full((), float(value))

    def visit(node):
        nonlocal invalid
        if isinstance(node, ast.Name):
            v = inputs[node.id]
            return v if torch.is_tensor(v) else scalar(v)
        if isinstance(node, ast.Constant):
            return scalar(node.value)
        if isinstance(node, ast.UnaryOp):
            arg = visit(node.operand)
            return -arg if isinstance(node.op, ast.USub) else arg
        if isinstance(node, ast.Call):
            name = {"ln": "log", "Abs": "abs"}.get(node.func.id, node.func.id)
            arg = visit(node.args[0])
            value = arg**3 if name == "cube" else getattr(torch, name)(arg)
        else:
            value = _BINARY[type(node.op)](visit(node.left), visit(node.right))
        # exp(log(0)), 1/(1/0) and nan**0 can all yield a finite final result.
        bad = ~torch.isfinite(value.detach())
        invalid = bad if invalid is None else invalid | bad
        return value

    result = visit(root) + x.new_zeros(x.shape[:-1])
    return result.masked_fill(invalid, math.nan) if invalid is not None else result


class _Substitute(ast.NodeTransformer):
    def __init__(self, values):
        self.values = values

    def visit_Name(self, node):
        if node.id not in self.values:
            return node
        # Negative literals require a unary node to preserve power precedence.
        return ast.parse(repr(float(self.values[node.id])), mode="eval").body


def _parse(text, *, search=False, tie=True, numeric_powers=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty equation string")
    try:
        root = ast.parse(text.strip().replace("^", "**"), mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"Invalid formula: {text}") from exc
    guarded = any(_sensitive(node) for node in ast.walk(root))
    if guarded and search:
        # Reject invalid literals (e.g. x/0) before introducing adjustable slots.
        _parse(text)
    seeds, slots, names, replacements = {}, {}, {}, {}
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
            if not -sys.float_info.max <= node.value <= sys.float_info.max:
                raise ValueError("Nonfinite number")
            # A zero coefficient can deliberately keep a predictor in the
            # measurement model without giving it a fitted structural effect.
            if search and not fixed and node.value != 0:
                key = node.value if tie else len(slots)
                p = slots.setdefault(key, sp.Symbol(f"p{len(slots)}"))
                seeds[p] = float(node.value)
                replacements[node] = ast.Name(id=p.name, ctx=ast.Load())
                return p
            return sp.sympify(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            arg = visit(node.operand, fixed)
            if guarded and isinstance(node.op, ast.USub) and arg.free_symbols:
                return sp.Mul(-1, arg, evaluate=False)
            return -arg if isinstance(node.op, ast.USub) else arg
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and (node.func.id in _FUNCTIONS and len(node.args) == 1 and not node.keywords)
        ):
            name = node.func.id
            arg = visit(node.args[0], fixed)
            if guarded and arg.free_symbols:
                if name in ("square", "cube"):
                    return sp.Pow(arg, 2 if name == "square" else 3, evaluate=False)
                if name == "log10":
                    return _unevaluated(ast.Div(), sp.log(arg, evaluate=False), sp.log(10))
                return _FUNCTIONS[name](arg, evaluate=False)
            return _FUNCTIONS[name](arg)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            a = visit(node.left, fixed)
            power = isinstance(node.op, ast.Pow)
            if power and any(isinstance(n, ast.Pow) for n in ast.walk(node.right)):
                raise ValueError("Nested exponents are unsupported")
            b = visit(node.right, fixed or power)
            if power and b.is_number and (not b.is_real or abs(float(b)) > 100):
                raise ValueError("Fixed exponents must be real and within [-100, 100]")
            if power and b.is_number and numeric_powers is not None:
                # Capture explicit powers before SymPy can expand or combine them.
                numeric_powers.append((node, float(b)))
            if power and a.is_number and b.is_number:
                try:
                    value = sp.Float(float(a) ** float(b))
                except (TypeError, ArithmeticError) as exc:
                    raise ValueError("Power has no finite real value") from exc
                return value
            if guarded and (a.free_symbols or b.free_symbols):
                if isinstance(node.op, ast.Div) and b.is_zero:
                    raise ValueError("Division by zero")
                return _unevaluated(node.op, a, b)
            return _BINARY[type(node.op)](a, b)
        raise ValueError(f"Unsupported syntax in {text!r}")

    expr = visit(root)
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I):
        raise ValueError("Expression has no finite real value")
    # Keep canceled names visible to response, predictor and strict-name checks.
    guarded |= not set(names.values()) <= expr.free_symbols
    # Algebra can introduce names like E or combine allowed powers into an
    # exponent outside the input grammar. Keep these forms round-trippable.
    guarded |= expr.has(sp.E, sp.pi) or any(
        p.exp.is_Integer and abs(int(p.exp)) > 100 for p in expr.atoms(sp.Pow)
    )
    if search and tie:
        counts = Counter(slot.id for slot in replacements.values())
        guarded |= any(
            isinstance(n, ast.BinOp)
            and isinstance(n.op, ast.Div)
            and n.right in replacements
            and counts[replacements[n.right].id] > 1
            for n in ast.walk(root)
        )
    if guarded and replacements:

        class ReplaceLiterals(ast.NodeTransformer):
            def visit_Constant(self, node):
                return replacements.get(node, node)

        root = ReplaceLiterals().visit(root)
    return expr, seeds, tuple(names), count, root if guarded else None


def complexity(equation):
    """Count nodes of the input expression before simplifying it."""
    return _parse(equation)[3]


def simplify(equation):
    """Factor safe algebra and retain the original operations for sensitive domains."""
    expr, _, _, _, tree = _parse(equation)
    return ast.unparse(tree) if tree is not None else str(sp.factor_terms(expr))


@dataclass(frozen=True)
class Template:
    equation: str
    initial: dict[str, float]
    complexity: int
    original: str
    fixed_exponents: tuple[float, ...] = ()
    refitted_exponents: tuple[str, ...] = ()

    @property
    def key(self):
        """Canonical key under renaming of a small number of free coefficients."""
        from itertools import permutations

        expr, _, _, _, tree = _parse(self.equation)
        if tree is not None:
            # Search slots already follow first occurrence for guarded formulas.
            return ast.unparse(tree)
        ps = [sp.Symbol(n) for n in self.initial]
        if len(ps) > 5:
            return str(expr)
        return min(str(expr.xreplace(dict(zip(ps, order)))) for order in permutations(ps))


def parameterize(text, *, tie=True, refit_exponents=False):
    """Turn nonzero search constants into slots. Numeric powers are fixed by default.

    refit_exponents=True frees noninteger literal powers of predictor expressions.
    They need positive bases. Equal signed powers share a slot unless tie=False,
    independently of the ordinary coefficient slots. Use a named parameter for
    a fitted integer or compound exponent, or a term initialized at zero.
    """
    if not isinstance(refit_exponents, bool):
        raise ValueError("refit_exponents must be True or False")
    powers = []
    expr, seeds, names, size, tree = _parse(text, search=True, tie=tie, numeric_powers=powers)
    fixed, exponents = [], {}
    for node, value in powers:
        literal = node.right.operand if isinstance(node.right, ast.UnaryOp) else node.right
        if (
            not refit_exponents
            or value.is_integer()
            or not isinstance(literal, ast.Constant)
            or not any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(node.left))
        ):
            fixed.append(value)
            continue
        # Fractional powers always retain the guarded AST. Replace the whole
        # signed literal, keeping its original value as the optimizer seed.
        key = value if tie else len(exponents)
        slot = exponents.setdefault(key, f"p{len(seeds)}")
        seeds[sp.Symbol(slot)] = value
        node.right = ast.Name(id=slot, ctx=ast.Load())
    if tree is not None:
        return Template(
            ast.unparse(tree), {p.name: v for p, v in seeds.items()}, size, text,
            tuple(fixed), tuple(exponents.values()),
        )
    counts = Counter(v for v in sp.preorder_traversal(expr) if v in seeds)
    shared = {v for v, n in counts.items() if n > 1}

    def simple_product(value):
        # SymPy may distribute a power across a product or merge a tied
        # factor with itself. A squared slot (or exp, abs, etc.) cannot be
        # replaced by an unrestricted multiplier. Keep simple x/a ↔ b*x.
        return all(
            factor.is_number or factor in seeds
            or (factor.is_Pow and factor.base in seeds and factor.exp == -1)
            for factor in sp.Mul.make_args(value)
        )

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
            if value.free_symbols and (
                independent_offset or (simple_product(value) and not (value.free_symbols & shared))
            ):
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

    return Template(
        str(renamed), {f"p{i}": seeds[v] for i, v in enumerate(order)}, size, text, tuple(fixed)
    )


def deduplicate(equations, *, tie=True, refit_exponents=False):
    """Keep the simplest representative per normalized search template."""
    best = {}
    for raw in equations:
        item = parameterize(raw, tie=tie, refit_exponents=refit_exponents)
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
    def __init__(self, text, columns, target, parameters=None, *, strict_names=False):
        self.expr, _, names, self.complexity, self.tree = _parse(text)
        if target in names:
            raise ValueError("Response cannot appear in its own equation")
        if parameters is None:
            unknown = [s for s in names if s not in columns]
            missing = [s for s in unknown if re.fullmatch(r"x_?\d+", s)]
            if missing:
                raise ValueError(f"Missing predictor columns: {missing}")
            if strict_names and unknown:
                raise ValueError(f"Missing columns or undeclared parameters: {unknown}")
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
        if self.tree is None:
            symbols = [sp.Symbol(n) for n in self.variables + self.params]
            self.fn = sp.lambdify(
                symbols, self.expr, modules=[_MATH, "math"], dummify=True, docstring_limit=0
            )

    def __call__(self, x, coeff, *, active=None):
        columns = x.unbind(-1)
        if active is not None and len(active) < len(columns):
            # For tangents, exact covariates are constants. Detach before
            # evaluation so even higher derivatives avoid 0 * inf at a cusp.
            columns = tuple(v if j in active else v.detach() for j, v in enumerate(columns))
        if self.tree is not None:
            inputs = dict(zip(self.variables + self.params, (*columns, *coeff), strict=True))
            return _tree_value(self.tree, inputs, x)
        return self.fn(*columns, *coeff) + x.new_zeros(x.shape[:-1])

    def render(self, values):
        if self.tree is not None:
            return ast.unparse(_Substitute(values).visit(deepcopy(self.tree)))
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
                if self.tree is not None and value < 0:
                    labels[symbol] = rf"\left({_latex_number(value)}\right)"
                    continue
                if value < 0:
                    signs[symbol] = -symbol
                number = _latex_number(abs(value))
                # Group scientific notation when a coefficient is raised to a power.
                labels[symbol] = rf"\left({number}\right)" if r"\times" in number else number
        rhs = sp.latex(self.expr.xreplace(signs), symbol_names=labels)
        return f"{_latex_target(target)} = {rhs}"

    def affine(self, cols):
        syms = [sp.Symbol(self.variables[j]) for j in cols]
        if self.tree is not None:
            active = {s.name for s in syms}
            for node in ast.walk(self.tree):
                if not _sensitive(node):
                    continue
                division = isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                scope = node.right if division else node
                if any(isinstance(n, ast.Name) and n.id in active for n in ast.walk(scope)):
                    return False
        return not syms or bool(
            self.expr.is_polynomial(*syms) and sp.Poly(self.expr, *syms).total_degree() <= 1
        )
