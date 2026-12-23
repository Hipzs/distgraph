"""Catalogue des blocs : la seule source de vérité pour l'interface, le calcul
et l'export Python. Pour ajouter un bloc, ajoute une entrée à BLOCKS.

`code` est une expression de l'API publique ; elle sert à la fois à construire
la variable et à écrire le script exporté.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Param:
    name: str
    label: str
    default: object
    kind: str = "float"            # float, int, choice, text
    min: float | None = None
    max: float | None = None
    choices: list = field(default_factory=list)

    def read(self, raw):
        if self.kind == "choice":
            if raw not in [c[0] for c in self.choices]:
                raise ValueError(f"{self.label} : choix inconnu.")
            return raw
        if self.kind == "text":
            return str(raw)
        try:
            x = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{self.label} : nombre attendu.") from None
        if not math.isfinite(x):
            raise ValueError(f"{self.label} : nombre attendu.")
        if self.kind == "int":
            if x != int(x):
                raise ValueError(f"{self.label} : nombre entier attendu.")
            x = int(x)
        if self.min is not None and x < self.min:
            raise ValueError(f"{self.label} : minimum {self.min:g}.")
        if self.max is not None and x > self.max:
            raise ValueError(f"{self.label} : maximum {self.max:g}.")
        return x


@dataclass
class Block:
    type: str
    label: str
    group: str
    code: object                    # (entrées: list[str], params: dict) -> expression
    params: list = field(default_factory=list)
    inputs: list = field(default_factory=list)   # noms des ports
    variadic: bool = False          # un seul port, qui accepte plusieurs fils
    help: str = ""


POS = 1e-9
AGG = [("sum", "somme"), ("mean", "moyenne"), ("max", "maximum"), ("min", "minimum"),
       ("kth_largest", "k-ième plus grand"), ("kth_smallest", "k-ième plus petit"),
       ("sum_top", "somme des k plus grands"), ("sum_bottom", "somme des k plus petits")]
FUN = [("abs", "module |x|"), ("abs2", "module carré |x|²"), ("real", "partie réelle"),
       ("imag", "partie imaginaire"), ("phase", "phase (radians)"), ("square", "carré"), ("sqrt", "racine"), ("exp", "exponentielle"),
       ("log", "logarithme"), ("floor", "arrondi inférieur"), ("ceil", "arrondi supérieur"),
       ("round", "arrondi")]
CMP = [(">", ">"), (">=", "≥"), ("<", "<"), ("<=", "≤"), ("==", "=")]


def parse_table(text):
    """« 1:0.5, 2:0.3 » ou « 3, 5, 5, 8 » -> {valeur: poids}."""
    out = {}
    for item in text.replace(";", ",").replace("\n", ",").split(","):
        if item.strip():
            v, _, w = item.partition(":")
            try:
                v, w = float(v), float(w) if w.strip() else 1.0
            except ValueError:
                raise ValueError(f"Table : « {item.strip()} » n'est pas de la forme valeur:poids.") from None
            out[v] = out.get(v, 0.0) + w
    if not out:
        raise ValueError("Table vide : écris par exemple 1:0.5, 2:0.3, 10:0.2")
    return out


def _call(name):
    return lambda i, p: f"{name}({', '.join(i)})"


def _infix(op):
    return lambda i, p: f"{i[0]} {op} {i[1]}"


def _repeat_code(i, p):
    k = f", k={p['k']}" if p["agg"].startswith(("kth", "sum_")) else ""
    return f"{i[0]}.repeat({p['n']}, {p['agg']!r}{k})"


def _scipy(expr):
    return lambda i, p: "from_scipy(stats." + expr.format(**p) + ")"


SOURCES, COMBINE, TRANSFORM, LOGIC = "Sources", "Combiner", "Transformer", "Conditions"

BLOCKS = {b.type: b for b in [
    Block("die", "Dé", SOURCES, lambda i, p: f"discrete(range(1, {p['sides'] + 1}))",
          [Param("sides", "Faces", 6, "int", 1, 10000)]),
    Block("table", "Table de valeurs", SOURCES, lambda i, p: f"discrete({parse_table(p['table'])!r})",
          [Param("table", "valeur:poids", "1:0.5, 2:0.3, 10:0.2", "text")],
          help="Valeurs et poids, ou une simple liste d'observations."),
    Block("constant", "Constante", SOURCES, lambda i, p: f"constant({p['value']!r})",
          [Param("value", "Valeur", 1)]),
    Block("bernoulli", "Oui / non", SOURCES, lambda i, p: f"discrete([1, 0], [{p['p']!r}, {1 - p['p']!r}])",
          [Param("p", "Probabilité", 0.5, min=0, max=1)], help="Vaut 1 avec la probabilité donnée, sinon 0."),
    Block("binomial", "Binomiale", SOURCES, _scipy("binom({n}, {p!r})"),
          [Param("n", "Essais", 10, "int", 1, 10000), Param("p", "Probabilité", 0.5, min=0, max=1)]),
    Block("poisson", "Poisson", SOURCES, _scipy("poisson({lam!r})"),
          [Param("lam", "Moyenne", 3, min=POS, max=10000)]),
    Block("normal", "Normale", SOURCES, lambda i, p: f"normal({p['mu']!r}, {p['sigma']!r})",
          [Param("mu", "Moyenne", 0), Param("sigma", "Écart-type", 1, min=POS)]),
    Block("complex_normal", "Gaussienne complexe", SOURCES,
          lambda i, p: "complex_normal(" + (f"{p['re']!r}" if p["im"] == 0 else f"complex({p['re']!r}, {p['im']!r})")
          + f", {p['var']!r})",
          [Param("var", "Variance totale", 1, min=POS), Param("re", "Moyenne (re)", 0), Param("im", "Moyenne (im)", 0)],
          help="Circulaire. Variance totale E|z − μ|² : la moitié sur chaque partie, réelle et imaginaire."),
    Block("uniform", "Uniforme", SOURCES, _scipy("uniform({a!r}, {b!r} - {a!r})"),
          [Param("a", "Minimum", 0), Param("b", "Maximum", 1)]),
    Block("exponential", "Exponentielle", SOURCES, lambda i, p: f"exponential({p['mean']!r})",
          [Param("mean", "Moyenne", 1, min=POS)]),
    Block("lognormal", "Log-normale", SOURCES, lambda i, p: f"normal({p['mu']!r}, {p['sigma']!r}).apply('exp')",
          [Param("mu", "μ du log", 0), Param("sigma", "σ du log", 0.5, min=POS, max=5)]),
    Block("gamma", "Gamma", SOURCES, lambda i, p: f"gamma({p['shape']!r}, {p['scale']!r})",
          [Param("shape", "Forme", 2, min=0.05), Param("scale", "Échelle", 1, min=POS)]),
    Block("beta", "Bêta", SOURCES, _scipy("beta({a!r}, {b!r})"),
          [Param("a", "α", 2, min=0.05), Param("b", "β", 5, min=0.05)]),

    Block("max", "Maximum", COMBINE, _call("maximum"), variadic=True, inputs=["entrées"]),
    Block("min", "Minimum", COMBINE, _call("minimum"), variadic=True, inputs=["entrées"]),
    Block("kth", "k-ième élément", COMBINE,
          lambda i, p: f"kth_{p['side']}({p['k']}, {', '.join(i)})",
          [Param("k", "Rang", 2, "int", 1),
           Param("side", "En partant du", "largest", "choice",
                 choices=[("largest", "plus grand"), ("smallest", "plus petit")])],
          variadic=True, inputs=["entrées"], help="Le k-ième élément parmi les entrées branchées."),
    Block("add", "Somme", COMBINE, _call("total"), variadic=True, inputs=["entrées"]),
    Block("mul", "Produit", COMBINE, _call("product"), variadic=True, inputs=["entrées"]),
    Block("sub", "Différence", COMBINE, _infix("-"), inputs=["A", "B"], help="A − B"),
    Block("div", "Quotient", COMBINE, _infix("/"), inputs=["A", "B"], help="A ÷ B"),

    Block("repeat", "Répéter n fois", TRANSFORM, _repeat_code,
          [Param("n", "Tirages", 4, "int", 1, 100000), Param("agg", "Garder", "sum", "choice", choices=AGG),
           Param("k", "k", 3, "int", 1)], inputs=["X"],
          help="Fait n nouveaux tirages indépendants de X, puis les résume."),
    Block("affine", "a·X + b", TRANSFORM, lambda i, p: f"{i[0]} * {p['a']!r} + {p['b']!r}",
          [Param("a", "a", 1), Param("b", "b", 0)], inputs=["X"]),
    Block("apply", "Fonction", TRANSFORM, lambda i, p: f"{i[0]}.apply({p['f']!r})",
          [Param("f", "Fonction", "abs", "choice", choices=FUN)], inputs=["X"]),
    Block("fresh", "Nouveau tirage", TRANSFORM, lambda i, p: f"{i[0]}.fresh()", inputs=["X"],
          help="Copie indépendante de X : même loi, autre tirage."),

    Block("compare", "Comparer", LOGIC,
          lambda i, p: f"{i[0]}.eq({i[1]})" if p["op"] == "==" else f"{i[0]} {p['op']} {i[1]}",
          [Param("op", "Test", ">", "choice", choices=CMP)], inputs=["A", "B"],
          help="Vaut 1 si le test est vrai, sinon 0. Sa moyenne est la probabilité."),
    Block("where", "Si / sinon", LOGIC, _call("where"), inputs=["si", "alors", "sinon"]),
    Block("mixture", "Mélange", LOGIC, lambda i, p: f"mixture({p['p']!r}, {i[0]}, {i[1]})",
          [Param("p", "Probabilité de A", 0.5, min=0, max=1)], inputs=["A", "B"]),
]}


def catalog():
    return [{
        "type": b.type, "label": b.label, "group": b.group, "help": b.help,
        "inputs": b.inputs, "variadic": b.variadic,
        "params": [{"name": p.name, "label": p.label, "default": p.default, "kind": p.kind,
                    "min": p.min, "max": p.max, "choices": p.choices} for p in b.params],
    } for b in BLOCKS.values()]
