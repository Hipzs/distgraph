"""Unités : « 5 mV » devient 0.005 volt, et les unités suivent le calcul pour refuser d'additionner des volts et des mètres.

Une dimension est un dictionnaire {unité de base: puissance}. None veut dire « rien n'est précisé » : un nombre nu
s'additionne à tout, et compte comme un simple facteur dans un produit.
"""
from __future__ import annotations

import ast
import math
import re
from fractions import Fraction

from .variables import OPS

_B = dict
# symbole : (échelle, dimension, accepte un préfixe)
TABLE = {
    "m": (1, _B(m=1), 1), "g": (1e-3, _B(kg=1), 1), "s": (1, _B(s=1), 1), "A": (1, _B(A=1), 1), "K": (1, _B(K=1), 1), "mol": (1, _B(mol=1), 1), "cd": (1, _B(cd=1), 1),
    "V": (1, _B(kg=1, m=2, s=-3, A=-1), 1), "W": (1, _B(kg=1, m=2, s=-3), 1), "Ω": (1, _B(kg=1, m=2, s=-3, A=-2), 1), "ohm": (1, _B(kg=1, m=2, s=-3, A=-2), 1),
    "J": (1, _B(kg=1, m=2, s=-2), 1), "N": (1, _B(kg=1, m=1, s=-2), 1), "Pa": (1, _B(kg=1, m=-1, s=-2), 1), "bar": (1e5, _B(kg=1, m=-1, s=-2), 1),
    "Hz": (1, _B(s=-1), 1), "F": (1, _B(kg=-1, m=-2, s=4, A=2), 1), "H": (1, _B(kg=1, m=2, s=-2, A=-2), 1), "C": (1, _B(A=1, s=1), 1), "T": (1, _B(kg=1, s=-2, A=-1), 1),
    "S": (1, _B(kg=-1, m=-2, s=3, A=2), 1), "Wh": (3600, _B(kg=1, m=2, s=-2), 1), "eV": (1.602176634e-19, _B(kg=1, m=2, s=-2), 1), "L": (1e-3, _B(m=3), 1), "l": (1e-3, _B(m=3), 1),
    "min": (60, _B(s=1), 0), "h": (3600, _B(s=1), 0), "jour": (86400, _B(s=1), 0), "jours": (86400, _B(s=1), 0), "an": (31557600, _B(s=1), 0), "ans": (31557600, _B(s=1), 0),
    "t": (1e3, _B(kg=1), 0), "ha": (1e4, _B(m=2), 0), "€": (1, {"€": 1}, 1), "$": (1, {"$": 1}, 1),
    "rad": (1, {}, 0), "°": (math.pi / 180, {}, 0), "%": (.01, {}, 0), "dB": (1, {}, 0),
}
PREFIX = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "µ": 1e-6, "u": 1e-6, "m": 1e-3, "c": 1e-2, "d": .1, "h": 100, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
NAMED = ["V", "W", "Ω", "J", "N", "Pa", "Hz", "F", "H", "C", "T", "S"]        # pour écrire une dimension avec un seul symbole
QUANTITY = re.compile(r"\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zµμΩ°%€$].*?)\s*")
PART = re.compile(r"([A-Za-zµΩ°%€$]+)(?:\^?([+-]?\d+))?")
SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


class UnitError(ValueError):
    """Des unités qui ne vont pas ensemble."""


def _symbol(s):
    if s in TABLE:
        return TABLE[s][:2]
    if s[:1] in PREFIX and TABLE.get(s[1:], (0, 0, 0))[2]:
        scale, dims, _ = TABLE[s[1:]]
        return scale * PREFIX[s[0]], dims
    return None


def unit(text):
    """« km/h » -> (0.2777…, {m: 1, s: -1}), ou None si ce n'est pas une unité connue."""
    text = str(text).replace("μ", "µ").replace("²", "^2").replace("³", "^3").translate(SUPER).replace("**", "^").replace(" ", "")
    scale, dims, sign, at = 1.0, {}, 1, 0
    while True:
        m = PART.match(text, at)
        got = m and _symbol(m[1])
        if not got:
            return None
        p = sign * int(m[2] or 1)
        if abs(p) > 12:
            return None
        scale *= got[0] ** p
        for k, v in got[1].items():
            dims[k] = dims.get(k, 0) + v * p
        at = m.end()
        if at == len(text):
            return scale, {k: v for k, v in dims.items() if v}
        if text[at] not in "·*./" or sign < 0 and text[at] == "/" and "/" in text[at + 1:]:
            return None
        sign = -1 if text[at] == "/" else sign
        at += 1


def quantity(raw):
    """« 5 mV » -> (0.005, dimension), ou None si ce n'est pas un nombre suivi d'une unité."""
    if not isinstance(raw, str):
        return None
    m = QUANTITY.fullmatch(raw)
    got = m and unit(m[2])
    if m and got is None and re.fullmatch(r"°[CF]", m[2]):
        raise ValueError("Écris les températures en kelvins (K) : 20 °C font 293,15 K.")
    return (float(f"{float(m[1].replace(',', '.')) * got[0]:.15g}"), got[1]) if got else None


def name(dims):
    """La façon la plus courte d'écrire une dimension : {kg: 1, m: 2, s: -3, A: -1} -> « V »."""
    dims = {k: Fraction(v).limit_denominator(12) for k, v in (dims or {}).items() if v}
    if not dims:
        return ""
    for s in NAMED:
        for p, sup in ((1, ""), (2, "²")):
            if dims == {k: v * p for k, v in TABLE[s][1].items()}:
                return s + sup

    if len(dims) > 2:           # « m/V » plutôt que « s³·A/m/kg »
        for s in NAMED:
            for p in (1, -1):
                rest = {k: v for k, v in _times(dims, TABLE[s][1], -p).items() if v}
                if len(rest) == 1 and all(abs(v) <= 3 for v in rest.values()):
                    k, v = next(iter(rest.items()))
                    other = k + {1: "", 2: "²", 3: "³"}.get(abs(v), f"^{abs(v)}")
                    return f"{s}·{other}" if p > 0 and v > 0 else f"{s}/{other}" if p > 0 else f"{other}/{s}" if v > 0 else f"1/{s}/{other}"

    def one(k, p):
        if p == 1:
            return k
        return k + {2: "²", 3: "³"}[p] if p in (2, 3) else f"{k}^{p}"
    up, down = [one(k, v) for k, v in dims.items() if v > 0], [one(k, -v) for k, v in dims.items() if v < 0]
    return "·".join(up or ["1"]) + "".join("/" + d for d in down)


def _same(all_dims, verb="s'additionnent"):
    """La dimension commune ; refuse deux dimensions différentes."""
    known = [d for d in all_dims if d is not None]
    for d in known[1:]:
        if d != known[0]:
            raise UnitError(f"Unités différentes : {name(known[0]) or 'un nombre sans unité'} et {name(d) or 'un nombre sans unité'} ne {verb} pas.")
    return known[0] if known else None


def _times(a, b, sign=1):
    if a is None and b is None:
        return None
    out = dict(a or {})
    for k, v in (b or {}).items():
        out[k] = out.get(k, 0) + sign * v
    return {k: v for k, v in out.items() if v}


def _power(a, p):
    return None if a is None else {k: v * p for k, v in a.items() if p}


def _bare(a, what):
    if a:
        raise UnitError(f"{what} demande un nombre sans unité : ici il reçoit des {name(a)}. Divise d'abord par une valeur dans la même unité.")
    return a


def _walk(text, names, values):
    """Dimension d'une expression : `names` {nom: dimension}, `values` {nom: valeur} pour les puissances."""
    def number(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            v = number(n.operand)
            return None if v is None else -v
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = number(n.left), number(n.right)
            return None if a is None or b is None or isinstance(n.op, ast.Div) and b == 0 else OPS[type(n.op)][1](a, b)
        return values.get(n.id) if isinstance(n, ast.Name) else None

    def go(n):
        if isinstance(n, ast.BinOp):
            a, b = go(n.left), go(n.right)
            if isinstance(n.op, (ast.Add, ast.Sub)):
                return _same([a, b])
            if isinstance(n.op, (ast.Mult, ast.Div)):
                return _times(a, b, 1 if isinstance(n.op, ast.Mult) else -1)
            _bare(b, "Une puissance")
            p = number(n.right)
            return _power(a, p) if p is not None else _bare(a, "Une puissance qui varie")
        if isinstance(n, ast.UnaryOp):
            return go(n.operand)
        if isinstance(n, ast.Name):
            return names.get(n.id)
        if isinstance(n, ast.Compare):
            _same([go(n.left), *map(go, n.comparators)], "se comparent")
            return None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            f, args = n.func.id, [go(a) for a in n.args]
            if f in ("sqrt", "racine"):
                return _power(args[0], .5)
            if f in ("abs", "floor", "ceil", "round"):
                return args[0]
            if f in ("min", "max"):
                return _same(args, "se comparent")
            if f == "si":
                return _same(args[1:], "se mélangent")
            for a in args:
                _bare(a, f"La fonction {f}")
        return None
    try:
        return go(ast.parse(str(text).strip().replace("^", "**").replace("−", "-").replace("×", "*").replace("·", "*").replace(";", ","), mode="eval").body)
    except (SyntaxError, RecursionError, MemoryError, OverflowError):
        return None


# Puissance de l'unité de sortie portée par chaque réglage : une variance est en V² quand la sortie est en V.
SOURCES = {"constant": {"value": 1}, "normal": {"mu": 1, "sigma": 1}, "complex_normal": {"var": 2, "re": 1, "im": 1}, "modulus": {"radius": 1}, "uniform": {"a": 1, "b": 1}, "exponential": {"mean": 1},
           "gamma": {"scale": 1}, "student": {"loc": 1, "scale": 1}, "weibull": {"scale": 1}, "rayleigh": {"power": 2}, "rice": {"amplitude": 1, "var": 2}, "nakagami": {"power": 2}, "k_law": {"power": 2},
           "extreme": {"loc": 1, "scale": 1}, "expert": {"low": 1, "mode": 1, "high": 1}, "vector": {"var": 2}}
# Réglages dans l'unité des entrées, et sortie : "x" comme les entrées, None sans unité.
SAME = {"max": ((), "x"), "min": ((), "x"), "kth": ((), "x"), "add": ((), "x"), "sub": ((), "x"), "repeat": ((), "x"), "reduce": ((), "x"), "component": ((), "x"), "fresh": ((), "x"), "input": ((), "x"),
        "output": ((), "x"), "mixture": ((), "x"), "linked": ((), "x"), "stack": ((), "x"), "compare": (("value", "high"), None), "threshold": ((), "x"), "detect": ((), None), "best_order": ((), "x"), "best_cut": ((), "x"),
        "path": (("start",), "x"), "queue": ((), "x"), "tolerance": (("low", "high"), None), "strength": ((), None), "system": (("mission",), "x"), "uptime": (("period",), None), "shortfall": ((), "x"),
        "rare": (("limit",), None), "return_level": ((), "x"), "convert": (("full",), "x"), "distance": ((), None), "roc": ((), None), "qq": ((), None), "power": ((), None), "likelihood": (("x", "im"), None)}


def output(node_type, given, wired, names, values):
    """Dimension de sortie d'un bloc. `given` : {réglage: dimension}, `wired` : {port: [dimensions]}."""
    ins = [d for port in sorted(wired) for d in wired[port]]
    first = ins[0] if ins else None
    if node_type in SOURCES:
        powers = SOURCES[node_type]
        for k, d in given.items():
            if d and k not in powers:
                raise UnitError("Ce réglage n'a pas d'unité : écris un simple nombre.")
        return _same([_power(given[k], Fraction(1, p)) for k, p in powers.items() if given.get(k) is not None])
    if node_type in SAME:
        own, gives = SAME[node_type]
        for k, d in given.items():
            if d and k not in own and node_type != "best_order":
                raise UnitError("Ce réglage n'a pas d'unité : écris un simple nombre.")
        verb = "s'additionnent" if node_type in ("add", "sub", "path", "queue") else "se comparent"
        got = _same([*ins, *(given[k] for k in own if given.get(k) is not None)], verb)
        return got if gives else None
    if node_type == "mul":
        out = first
        for d in ins[1:]:
            out = _times(out, d)
        return out
    if node_type in ("div", "zone", "losses") and len(ins) == 2:
        if node_type == "losses":
            _bare(ins[0], "Le nombre de fois")
            return ins[1]
        return _times(ins[0], ins[1], -1 if node_type == "div" else 1)
    if node_type == "affine":
        return _same([_times(first, given.get("a")), given.get("b")])
    if node_type in ("where", "given"):
        return _same(ins[1:], "se mélangent") if node_type == "where" else first
    if node_type == "apply":
        f = names["f"]
        if f in ("abs2", "square"):
            return _power(first, 2)
        if f == "sqrt":
            return _power(first, .5)
        if f in ("exp", "log", "sin", "cos", "tanh"):
            return _bare(first, "Cette fonction")
        return None if f == "phase" else first
    if node_type == "formula":
        ports = {letter: wired[k][0] for k, letter in enumerate("ABCD") if wired.get(k)}
        return _walk(names["formula"], {**names["_variables"], **ports}, {k: v for k, v in values.items() if k not in ports})
    if any(given.values()):
        raise UnitError("Ce bloc ne connaît pas les unités : écris de simples nombres.")
    return None


def dimensions(graph, node, inputs):
    """Dimension de sortie d'un bloc du projet, à partir de celles de ses entrées {port: [dimensions]}."""
    from .blocks import BLOCKS
    raw, of = node.get("params", {}), graph.unit_of
    given, texts = {}, {"_variables": of}
    for p in BLOCKS[node["type"]].params:
        v = raw.get(p.name, p.default)
        if p.kind in ("float", "int"):
            q = quantity(v)
            given[p.name] = q[1] if q else _walk(v, of, graph.variables) if isinstance(v, str) else None
        else:
            texts[p.name] = v
    return output(node["type"], given, inputs, texts, graph.variables)


def show(x, unit_text):
    """5e-07, "W" -> « 500 nW » ; un préfixe seulement quand l'unité est un simple symbole."""
    from .metrics import _num
    if x and math.isfinite(x) and TABLE.get(unit_text, (0, 0, 0))[2] and not 0.1 <= abs(x) < 10_000 and unit_text != "€":
        k = min(3, max(-5, math.floor(math.log10(abs(x)) / 3 + 1e-12)))
        if k and (k < 0 or unit_text not in ("s", "K")):
            return f"{_num(float(f'{x / 1000.0 ** k:.12g}'))} {({-5: 'f', -4: 'p', -3: 'n', -2: 'µ', -1: 'm', 1: 'k', 2: 'M', 3: 'G'})[k]}{unit_text}"
    return f"{_num(x)} {unit_text}" if unit_text else _num(x)


def table():
    """La même table pour l'interface, qui lit et écrit les nombres."""
    return {"units": {k: [s, d, p] for k, (s, d, p) in TABLE.items()}, "prefix": PREFIX}
