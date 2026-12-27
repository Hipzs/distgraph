"""Formule libre : « P*V/(R*T) » devient une expression de l'API, lue sans jamais exécuter ce qui est écrit."""
from __future__ import annotations

import ast
import math

import numpy as np

from .engine import RV, NotExact, ExactSolver, as_rv, maximum, minimum, where

PLAIN = {"sqrt": math.sqrt, "exp": math.exp, "log": math.log, "abs": abs, "sin": math.sin, "cos": math.cos, "tan": math.tan, "tanh": math.tanh,
         "floor": math.floor, "ceil": math.ceil, "round": round}
NAMES = {"ln": "log", "racine": "sqrt", "log10": "log10", **{n: n for n in PLAIN}}
MANY = {"min": "minimum", "max": "maximum", "si": "where"}
BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
CMP = {ast.Gt: ">", ast.GtE: ">=", ast.Lt: "<", ast.LtE: "<="}
HELP = "Tu peux écrire + − * / ^, des parenthèses, sqrt, exp, ln, log10, abs, sin, cos, min, max, π, et si(A > 3; B; C)."


def function_of(name, x):
    """sqrt, exp, log… d'un nombre ou d'une variable aléatoire."""
    if name == "log10":
        return function_of("log", x) / math.log(10)
    if isinstance(x, RV):
        return x.apply(name)
    try:
        return PLAIN[name](float(x))
    except (ValueError, OverflowError):
        raise ValueError(f"Calcul impossible : {name}({float(x):g}).") from None


def power_of(x, p):
    """x puissance p, chacun un nombre ou une variable aléatoire."""
    if not isinstance(x, RV) and not isinstance(p, RV):
        try:
            out = float(x) ** float(p)
        except (OverflowError, ZeroDivisionError):
            out = math.nan
        if isinstance(out, complex) or not math.isfinite(out):
            raise ValueError("Puissance impossible à calculer.")
        return out
    if not isinstance(p, RV):
        p = float(p)
        if p in (1, 2, .5, -1):
            return {1: lambda: x, 2: lambda: x.apply("square"), .5: lambda: x.apply("sqrt"), -1: lambda: 1 / x}[p]()
        if p == int(p) and 0 < abs(p) <= 12 and not _positive(x):
            out = x
            for _ in range(int(abs(p)) - 1):
                out = out * x
            return out if p > 0 else 1 / out
    if not isinstance(x, RV):
        if x <= 0:
            raise ValueError("Une puissance aléatoire demande un nombre positif au-dessous.")
        return (p * math.log(x)).apply("exp")
    return (x.apply("log") * p).apply("exp")


def _positive(x):
    try:
        law = ExactSolver().law(x)
        return not x.is_complex and float(law.cdf(np.array(0.0))) == 0
    except (NotExact, ValueError, AttributeError):
        return False


def rewrite(text, ports, variables):
    """Texte -> expression Python. `ports` : lettre -> nom du fil, ou None s'il manque ; `variables` : noms connus."""
    source = str(text).strip().replace("^", "**").replace("−", "-").replace("×", "*").replace("·", "*").replace(";", ",").replace("π", "pi").replace("²", "**2").replace("³", "**3").replace("√", "sqrt")
    if not source:
        raise ValueError("Écris une formule, par exemple A*B/(C+1).")
    if len(source) > 600:
        raise ValueError("Formule trop longue.")
    used = set()

    def go(n):
        if isinstance(n, ast.BinOp) and type(n.op) in BIN:
            return f"({go(n.left)} {BIN[type(n.op)]} {go(n.right)})"
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            return f"power_of({go(n.left)}, {go(n.right)})"
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return go(n.operand) if isinstance(n.op, ast.UAdd) else f"(0 - {go(n.operand)})"
        if isinstance(n, ast.Constant) and type(n.value) in (int, float) and math.isfinite(n.value):
            return repr(float(n.value)) if abs(n.value) > 1e15 or isinstance(n.value, float) else repr(n.value)
        if isinstance(n, ast.Name):
            if ports.get(n.id):
                used.add(n.id)
                return ports[n.id]
            if n.id in variables:
                return n.id
            if n.id == "pi":
                return repr(math.pi)
            if n.id in ports:
                raise ValueError(f"Branche l'entrée « {n.id} », ou crée une variable de ce nom.")
            raise ValueError(f"« {n.id} » est inconnu : utilise {', '.join(ports)} pour les fils, ou une de tes variables.")
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in CMP:
            return f"(value_of({go(n.left)}) {CMP[type(n.ops[0])]} {go(n.comparators[0])})"
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            f = n.func.id
            if f in NAMES and len(n.args) == 1:
                return f"function_of({NAMES[f]!r}, {go(n.args[0])})"
            if f in ("min", "max") and len(n.args) >= 2 or f == "si" and len(n.args) == 3:
                return f"{MANY[f]}({', '.join(map(go, n.args))})"
        raise ValueError(f"Formule incomprise. {HELP}")
    try:
        out = go(ast.parse(source, mode="eval").body)
    except (SyntaxError, RecursionError, MemoryError):
        raise ValueError(f"Formule incomprise : mets * entre deux facteurs, comme π*A^2. {HELP}") from None
    idle = [k for k, v in ports.items() if v and k not in used]
    if idle:
        raise ValueError(f"L'entrée « {idle[0]} » est branchée mais n'apparaît pas dans la formule.")
    return f"value_of({out})"


def value_of(x):
    """Un nombre ou une variable aléatoire -> une variable aléatoire."""
    return as_rv(x)


# --- fonction donnée par des points ------------------------------------------------------
def parse_points(text, least=2):
    """« 0:1 ; 2:5 » ou deux colonnes collées d'un tableur -> [(x, y)] rangés."""
    out = []
    for item in str(text).replace("\n", ";").split(";") if ";" in str(text) or "\n" in str(text) else str(text).split(","):
        item = item.strip()
        if not item:
            continue
        a, _, b = item.replace("\t", ":").partition(":")
        try:
            out.append((float(a.replace(",", ".")), float(b.replace(",", "."))))
        except ValueError:
            raise ValueError(f"Points : « {item} » n'est pas de la forme x:y.") from None
    out = sorted(dict(out).items())
    if len(out) < least:
        raise ValueError(f"Il faut au moins {least} points, par exemple 0:1 ; 2:5.")
    if len(out) > 5000:
        raise ValueError("Au plus 5 000 points.")
    return out


def interpolate(x, points):
    """y(x) lu sur une table de points (x, y), en ligne droite entre deux points et constant au-delà."""
    x = as_rv(x)
    xs, ys = (np.array(v, float) for v in zip(*sorted(points)))
    d = np.diff(ys)
    up = (d > 0).all()
    inside = False
    if up or (d < 0).all():
        try:
            law = ExactSolver().law(x)
            inside = not x.is_complex and float(law.cdf(np.array(xs[0]))) < 1e-12 and float(law.cdf(np.array(xs[-1]))) > 1 - 1e-12
        except (NotExact, ValueError, AttributeError):
            pass
    back = (lambda y: np.interp(y, ys if up else ys[::-1], xs if up else xs[::-1]), bool(up)) if inside else None
    return RV("map", (x,), f=lambda v: np.interp(v, xs, ys), inverse=back)


def with_function(x, f):
    """Applique ta propre fonction Python (vectorisée) à x : un calcul extérieur, un modèle, un programme."""
    return RV("map", (as_rv(x),), f=lambda v: np.asarray(f(v), float), inverse=None)
