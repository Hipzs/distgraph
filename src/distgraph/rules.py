"""Règles apprises : des lois exactes trouvées une fois par SymPy, puis réutilisées sans lui.

Une somme de lois uniformes et gamma, ou un produit d'uniformes, est ramenée à une forme type
(« U U G1 » : deux uniformes et une exponentielle) dont les paramètres sont des lettres. Chaque
règle garde la répartition F par intervalle et ses conditions de validité : l'ordre des bornes.
Les entrées sont toujours indépendantes ; le moteur s'en assure avant d'appeler ce module.

`regles.json` est livré avec le paquet (voir tools/learn_rules.py). Une forme inconnue lève
`Learnable` : le bloc est simulé, et `learn` peut chercher sa règle.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
from pathlib import Path

import numpy as np

from .laws import Continuous

LETTERS = "abcd"
MAX_SHAPE = 3
SHIPPED = Path(__file__).with_name("regles.json")
store = None            # fichier où garder les règles apprises, choisi par le serveur local (`open_store`)
failed = set()          # formes sans règle : inutile de redemander


class Unknown(Exception):
    """Pas de règle applicable. `form` : (clé, valeurs) si SymPy peut la chercher."""

    def __init__(self, form=None):
        super().__init__("Règle inconnue.")
        self.form = form


# --- expressions enregistrées : évaluées sans jamais exécuter de code -----------------
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
CALLS = {"exp": np.exp, "log": np.log, "sqrt": np.sqrt}


def compute(text, env):
    def go(n):
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -go(n.operand) if isinstance(n.op, ast.USub) else go(n.operand)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.Name) and n.id == "oo":
            return math.inf
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in CALLS and len(n.args) == 1 and not n.keywords:
            return CALLS[n.func.id](go(n.args[0]))
        raise ValueError(f"Expression refusée : {text}")
    return go(_parse(text))


_parsed = {}


def _parse(text):
    if text not in _parsed:
        _parsed[text] = ast.parse(text, mode="eval").body
    return _parsed[text]


def sign(v, scale=1.0):
    return 0 if abs(v) <= 1e-12 * max(scale, 1e-300) else 1 if v > 0 else -1


# --- formes types ---------------------------------------------------------------------
def terms_of(law):
    """(décalage, termes) : la loi est celle de décalage + Σ termes indépendants, ou None.

    Un terme est ("U", largeur) pour une uniforme sur [0, largeur], ou ("G", forme, ±échelle).
    """
    if law.terms:
        return law.terms
    if law.gamma and law.gamma[0] == int(law.gamma[0]) <= MAX_SHAPE:
        return 0.0, (("G", int(law.gamma[0]), float(law.gamma[1])),)
    if law.family and law.family[0] == "uniform":
        lo, hi = map(float, law.family[1])
        return lo, (("U", hi - lo),)
    return None


def scaled(terms, a, b):
    """Termes de a·X + b."""
    shift, items = terms
    shift = a * shift + b
    out = []
    for t in items:
        if t[0] == "U":
            shift += min(a * t[1], 0)
            out.append(("U", abs(a) * t[1]))
        else:
            out.append(("G", t[1], a * t[2]))
    return shift, tuple(out)


def _sum_form(items):
    merged = {}
    for t in items:
        if t[0] == "G":             # même échelle : les formes s'ajoutent
            same = next((s for s in merged if isinstance(s, float) and math.isclose(s, t[2], rel_tol=1e-12)), t[2])
            merged[same] = merged.get(same, 0) + t[1]
    widths = sorted((t[1] for t in items if t[0] == "U"), reverse=True)
    gammas = sorted(((s > 0, k, abs(s)) for s, k in merged.items()), reverse=True)
    if len(widths) + len(gammas) > len(LETTERS) or any(k > MAX_SHAPE for _, k, _ in gammas):
        return None
    key = " ".join(["U"] * len(widths) + [("" if up else "-") + f"G{k}" for up, k, _ in gammas])
    return key, widths + [s for _, _, s in gammas]


# --- recherche ------------------------------------------------------------------------
_rules = None


def table():
    global _rules
    if _rules is None:
        _rules = {}
        if SHIPPED.exists():
            for r in json.loads(SHIPPED.read_text("utf-8")):
                add(r)
    return _rules


def add(rule):
    """Range une règle, après contrôle de sa forme."""
    key, texts = rule["key"], [c for c, _ in rule["conditions"]] + [t for p in rule["pieces"] for t in p[:3]]
    env = dict.fromkeys((*LETTERS, "x"), 0.7)
    with np.errstate(all="ignore"):
        for t in texts:
            try:
                compute(t, env)
            except ZeroDivisionError:
                pass
    known = table().setdefault(key, [])
    if all(r["conditions"] != rule["conditions"] for r in known):
        known.append(rule)


def load(path):
    """Règles apprises lors des sessions précédentes ; un fichier abîmé est ignoré."""
    global store
    store = Path(path)
    try:
        for r in json.loads(store.read_text("utf-8")):
            add(r)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError):
        pass


def checkout():
    """Dossier du dépôt git si distgraph est lancé depuis ses sources, sinon None."""
    root = SHIPPED.parents[2]
    return root if (root / ".git").exists() and (root / "pyproject.toml").exists() else None


def open_store(home):
    """Choisit où garder les règles : regles.json du dépôt, à pousser avec git, ou le dossier personnel."""
    global store
    load(home)
    if checkout():
        known = {_id(r) for r in _read(SHIPPED)}
        waiting = [r for r in _read(home) if _id(r) not in known]     # apprises avant, hors du dépôt
        store = SHIPPED
        if waiting:
            write(SHIPPED, _read(SHIPPED) + waiting)


def _id(rule):
    return rule["key"], json.dumps(rule["conditions"])


def _read(path):
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError):
        return []


def write(path, rules):
    """Une règle par ligne : les ajouts se lisent bien dans git."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rules) + "\n]\n", "utf-8", newline="\n")
    os.replace(tmp, path)


def keep(rule):
    """Ajoute une règle apprise. Renvoie le fichier où elle est écrite, ou None (session seulement)."""
    add(rule)
    if store:
        try:
            old = json.loads(store.read_text("utf-8")) if store.exists() else []
            if _id(rule) not in {_id(r) for r in old}:
                write(store, [*old, rule])
            return store
        except (OSError, ValueError):       # fichier illisible : on n'y touche pas
            return None


def holds(rule, env):
    scale = max(map(abs, env.values()))
    return all(sign(compute(c, env), scale) == s for c, s in rule["conditions"])


def _find(form):
    """(règle, F, début, fin) pour ces valeurs. Lève `Unknown` si aucune règle ne convient."""
    if form is None:
        raise Unknown
    key, values = form
    env = dict(zip(LETTERS, values))
    for rule in table().get(key, ()):
        if holds(rule, env):
            F, lo, hi = _cdf(rule, env)
            if not _sound(F, lo, hi):
                raise Unknown           # paramètres trop proches ou trop éloignés pour cette formule
            return rule, F, lo, hi
    raise Unknown(None if (key, _regime(values)) in failed else form)


def _regime(values):
    return tuple(sign(a - b, a) for a, b in zip(values, values[1:]))


def _cdf(rule, env):
    pieces = [(compute(a, env), compute(b, env), t) for a, b, t in (p[:3] for p in rule["pieces"])]

    def F(x):
        x = np.asarray(x, float)
        out = np.where(x >= pieces[-1][1], 1.0, 0.0)
        for a, b, t in pieces:
            inside = (x > a) & (x <= b)
            if inside.any():
                out[inside] = compute(t, env | {"x": x[inside]})
        return out
    return (lambda x: F(np.atleast_1d(x)).reshape(np.shape(x))), pieces[0][0], pieces[-1][1]


def _sound(F, lo, hi):
    """F est-elle bien une répartition ? Écarte les pertes de précision (différences de valeurs proches)."""
    with np.errstate(all="ignore"):
        if math.isinf(lo) or math.isinf(hi):
            far = np.geomspace(1e-6, 1e6, 400)
            x = np.concatenate([-far[::-1] if math.isinf(lo) else [lo], [0] if lo < 0 < hi else [], (max(lo, 0) + far) if math.isinf(hi) else np.linspace(max(lo, 0) if math.isinf(lo) else lo, hi, 400)])
            x = np.unique(x)
        else:
            x = np.linspace(lo, hi, 800)
        y = F(x)
    return bool(np.isfinite(y).all() and (np.diff(y) > -1e-9).all() and abs(y[0]) < 1e-4 and abs(y[-1] - 1) < 1e-4)


def total(a, b):
    """Loi de X + Y, X et Y indépendantes."""
    ta, tb = terms_of(a), terms_of(b)
    if not ta or not tb:
        raise Unknown
    shift, items = ta[0] + tb[0], ta[1] + tb[1]
    form = _sum_form(items)
    rule, F, lo, hi = _find(form)
    mean = shift + sum(t[1] / 2 if t[0] == "U" else t[1] * t[2] for t in items)
    var = sum(t[1] ** 2 / 12 if t[0] == "U" else t[1] * t[2] ** 2 for t in items)
    out = Continuous(lambda x: F(np.asarray(x, float) - shift), lo + shift, hi + shift, mean=mean, std=math.sqrt(var))
    out.terms, out.rule = (shift, items), (rule, form[1], shift)
    return out


def product(a, b):
    """Loi de X Y pour des uniformes positives indépendantes."""
    fa, fb = (getattr(l, "factors", None) or (l.family and l.family[0] == "uniform" and l.lo >= 0 and ((l.lo, l.hi),)) for l in (a, b))
    if not fa or not fb:
        raise Unknown
    factors = sorted(fa + fb, key=lambda f: (f[0] > 0, -f[1], -f[0]))
    values = [v for f in factors for v in f if v > 0]
    form = ("*".join("Uab" if lo > 0 else "U0b" for lo, _ in factors), values) if len(values) <= len(LETTERS) else None
    rule, F, lo, hi = _find(form)
    mean = math.prod((p + q) / 2 for p, q in factors)
    square = math.prod((p * p + p * q + q * q) / 3 for p, q in factors)
    out = Continuous(F, lo, hi, mean=mean, std=math.sqrt(max(square - mean ** 2, 0)))
    out.factors, out.rule = tuple(factors), (rule, values, 0.0)
    return out


def lines(law, taken=()):
    """Densité en LaTeX, avec les lettres de la règle et leurs valeurs. `taken` : les variables de l'utilisateur, à ne pas confondre."""
    from .formulas import num
    rule, values, shift = law.rule
    x = ("t" if "u" in taken else "u") if shift else "x"
    named = {n: rf"c_{{{i + 1}}}" if set(taken) & set(LETTERS) else n for i, n in enumerate(LETTERS)}
    out = [re.sub(r"(?<![A-Za-z\\])[abcd](?![A-Za-z])", lambda m: named[m[0]], p[3]).replace("@x@", x) for p in rule["pieces"]]
    names = r",\; ".join(f"{n} = {num(v)}" for n, v in zip(named.values(), values))
    if len(out) > 1:
        out.insert(0, rf"\text{{densité exacte, en {len(out)} intervalles}}")
    return out + [names + (rf",\; {x} = x {'-' if shift > 0 else '+'} {num(abs(shift))}" if shift else "")]


# --- apprentissage (charge sympy) --------------------------------------------------------
def _draw(key, values, n, rng):
    """Tirages de la forme type, sans passer par la règle."""
    v, out = iter(values), 1.0 if key.startswith(("U0b", "Uab")) else 0.0
    if key.startswith(("U0b", "Uab")):
        for part in key.split("*"):
            lo = next(v) if part == "Uab" else 0.0
            out = out * rng.uniform(lo, next(v), n)
        return out
    for part in key.split():
        s = next(v)
        out = out + (rng.uniform(0, s, n) if part == "U" else (-1 if part[0] == "-" else 1) * rng.gamma(int(part[-1]), s, n))
    return out


def verified(rule, values, rng=None, n=200_000):
    """Compare la règle à une simulation, pour ces valeurs et d'autres du même domaine."""
    rng, tried = rng or np.random.default_rng(1), 0
    for k in range(40):
        env = dict(zip(LETTERS, [v * (1 if not k else rng.uniform(0.5, 1.5)) for v in values]))
        if k and not all(c[1] for c in rule["conditions"]):       # bornes confondues : garder les rapports
            f = rng.uniform(0.2, 5)
            env = {name: v * f for name, v in zip(LETTERS, values)}
        if not holds(rule, env):
            continue
        F, lo, hi = _cdf(rule, env)
        if not _sound(F, lo, hi):
            if not k:
                return False
            continue
        x = np.sort(_draw(rule["key"], list(env.values()), n, rng))
        rank = np.arange(1, n + 1) / n
        if np.abs(F(x) - rank).max() > 2.5 / math.sqrt(n):         # Kolmogorov-Smirnov, p ≈ 1e-5
            return False
        tried += 1
        if tried == 4:
            return True
    return tried >= 1


def learn(key, values):
    """Cherche la règle d'une forme inconnue avec SymPy, la vérifie, puis la garde. None si rien de sûr."""
    from .derivation import NoDerivation, rule_for
    values = [float(v) for v in values]
    if len(values) > len(LETTERS) or not all(0 < v < math.inf for v in values):
        raise ValueError("Paramètres refusés.")
    try:
        rule = rule_for(key, values)
        ok = verified(rule, values)
    except NoDerivation:
        ok = False
    if not ok:
        failed.add((key, _regime(values)))
        return None
    keep(rule)
    return rule
