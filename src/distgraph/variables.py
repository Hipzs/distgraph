"""Paramètres littéraux : des nombres qui se souviennent de leur expression.

`variable("sigma", 2) ** 2` vaut 4 dans les calculs, et s'écrit σ² dans les formules.
"""
from __future__ import annotations

import ast
import keyword
import math
import operator
import re

OPS = {ast.Add: ("+", operator.add), ast.Sub: ("-", operator.sub), ast.Mult: ("*", operator.mul),
       ast.Div: ("/", operator.truediv), ast.Pow: ("**", operator.pow)}


# Lettres déjà utilisées par les formules, avec un autre sens.
RESERVED = {"x", "z", "s", "j", "i", "e", "X", "Z", "Y", "theta", "sqrt"}


def _code(x):
    if isinstance(x, Literal):
        return x.code
    return repr(int(x) if isinstance(x, int) else float(x))


def _combine(sign, f, a, b):
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return NotImplemented
    try:
        value = f(float(a), float(b))
    except (OverflowError, ZeroDivisionError):
        raise ValueError(f"Calcul impossible : {_code(a)} {sign} {_code(b)}") from None
    if isinstance(value, complex) or not math.isfinite(value):
        raise ValueError(f"Calcul impossible : {_code(a)} {sign} {_code(b)}")
    names = {**getattr(a, "names", {}), **getattr(b, "names", {})}
    return literal(value, f"({_code(a)} {sign} {_code(b)})", names)


def _both(sign, f):
    return (lambda a, b: _combine(sign, f, a, b)), (lambda a, b: _combine(sign, f, b, a))


class Literal:
    """`code` : expression Python ; `names` : valeur de chaque variable utilisée."""

    __add__, __radd__ = _both("+", operator.add)
    __sub__, __rsub__ = _both("-", operator.sub)
    __mul__, __rmul__ = _both("*", operator.mul)
    __truediv__, __rtruediv__ = _both("/", operator.truediv)
    __pow__, __rpow__ = _both("**", operator.pow)

    def __neg__(self):
        return 0 - self

    def __repr__(self):
        return self.code        # parenthèses comprises : sert dans des expressions plus grandes

    __str__ = __repr__

    def __format__(self, spec):
        return format(float(self), spec) if spec else self.code


class LiteralInt(Literal, int):
    __hash__ = int.__hash__


class LiteralFloat(Literal, float):
    __hash__ = float.__hash__


def literal(value, code, names):
    out = LiteralInt(value) if value == int(value) and abs(value) < 2 ** 53 else LiteralFloat(value)
    out.code, out.names = code, names
    return out


def check_name(name):
    if not re.fullmatch(r"[A-Za-z]\w*", str(name), re.ASCII) or keyword.iskeyword(name):
        raise ValueError(f"« {name} » n'est pas un nom de variable : lettres sans accent, chiffres et _.")
    if name in RESERVED:
        raise ValueError(f"« {name} » a déjà un sens dans les formules : choisis un autre nom.")
    return name


def variable(name, value):
    """Paramètre littéral à passer aux lois : complex_normal(0, variable("sigma", 2) ** 2)."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Variable {name} : nombre attendu.")
    return literal(value, check_name(name), {name: value})


def constant(value):
    """Un nombre écrit dans une formule, sans variable."""
    return literal(value, repr(value), {})


class _Keeper(ast.NodeTransformer):
    def __init__(self, variables):
        self.variables = variables

    def visit_BinOp(self, n):
        self.generic_visit(n)
        names = {m.id for m in ast.walk(n.right) if isinstance(m, ast.Name)} - {"_number"}
        if names and names <= set(self.variables) and not any(isinstance(m, (ast.Name, ast.Call)) for m in ast.walk(n.left)):
            n.left = _Wrapper().visit(n.left)
        return n


class _Wrapper(ast.NodeTransformer):
    def visit_Constant(self, n):
        return ast.Call(ast.Name("_number", ast.Load()), [n], []) if isinstance(n.value, float) else n


def keeping(text, variables):
    """Code de « 1.5 * n » qui garde la lettre : Python multiplierait un nombre à virgule par un entier sans passer par `Literal`."""
    if not variables:
        return text
    return compile(ast.fix_missing_locations(_Keeper(variables).visit(ast.parse(text, mode="eval"))), "<bloc>", "eval")


def _walk(text, name, number):
    """Évalue une expression arithmétique sans jamais exécuter de code."""
    def go(n):
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)][1](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -go(n.operand) if isinstance(n.op, ast.USub) else go(n.operand)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return number(n.value)
        if isinstance(n, ast.Name):
            return name(n.id)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sqrt" and len(n.args) == 1:
            return go(n.args[0]) ** number(0.5)
        raise ValueError(f"Expression incomprise : {text}")
    try:
        return go(ast.parse(str(text).strip().replace("^", "**"), mode="eval").body)
    except (SyntaxError, RecursionError, MemoryError):
        raise ValueError(f"Expression incomprise : {text}") from None


def parse(text, variables):
    """« 2*sigma^2 » -> Literal, avec variables = {nom: valeur}."""
    def name(n):
        if n not in variables:
            raise ValueError(f"Variable inconnue : « {n} ». Ajoute-la dans « Variables ».")
        return variable(n, variables[n])
    # Des flottants littéraux, pour que 10^10^10 échoue au lieu de bloquer.
    return _walk(text, name, lambda v: literal(float(v), repr(v), {}))


def to_sympy(x):
    """Expression sympy exacte ; les décimales deviennent des fractions."""
    import sympy as sp
    if not isinstance(x, Literal):
        return _exact(x) if isinstance(x, float) and abs(x) > 1e-150 and not _exact(x).is_Rational else sp.Rational(f"{x:.12g}") if not isinstance(x, int) else sp.Integer(x)
    return _walk(x.code, lambda n: sp.Symbol(n, positive=True) if x.names[n] > 0 else sp.Symbol(n, real=True),
                 _exact)


def _exact(v):
    """Le nombre écrit ; 1.4142135623730951 redevient √2."""
    import sympy as sp
    out = sp.Rational(repr(v))
    if out.q > 10 ** 12:
        square = sp.Rational(v ** 2).limit_denominator(1000)
        if square > 0 and abs(math.sqrt(square) - abs(v)) <= 4e-16 * abs(v):
            return sp.sqrt(square) * (1 if v > 0 else -1)
    return out
