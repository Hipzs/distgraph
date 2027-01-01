"""Catalogue des blocs : la seule source de vérité pour l'interface, le calcul
et l'export Python. Pour ajouter un bloc, ajoute une entrée à BLOCKS.

`code` est une expression de l'API publique ; elle sert à la fois à construire
la variable et à écrire le script exporté.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import planning, radar, reports, trials
from .expression import parse_points, rewrite
from .matrices import parse_number
from .processes import _measures
from .units import quantity
from .variables import Literal, parse


@dataclass
class Param:
    name: str
    label: str
    default: object
    kind: str = "float"            # float, int, choice, text, matrix ; lines : plusieurs lignes ; formula : lettres des ports et variables ; drawing : points d'une courbe
    min: float | None = None
    max: float | None = None
    choices: list = field(default_factory=list)

    def read(self, raw, variables=None):
        if self.kind == "choice":
            if raw not in [c[0] for c in self.choices]:
                raise ValueError(f"{self.label} : choix inconnu.")
            return raw
        if self.kind in ("text", "lines", "formula", "drawing"):
            return str(raw)
        if self.kind == "matrix":
            return raw          # lue par Graph, qui a accès aux matrices importées
        x = self._number(raw, variables or {})
        if not math.isfinite(x):
            raise ValueError(f"{self.label} : nombre attendu.")
        if self.kind == "int":
            if x != int(x):
                raise ValueError(f"{self.label} : nombre entier attendu.")
            x = x if isinstance(x, Literal) else int(x)
        if self.min is not None and x < self.min:
            raise ValueError(f"{self.label} : " + ((f"trop petit, au moins {self.min:.0e}. ".replace("e-0", "e-") if x > 0 else "un nombre plus grand que 0.") if 0 < self.min < 1e-5 else "un nombre plus grand que −1." if self.min == -.9999 else f"minimum {self.min:g}."))
        if self.max is not None and x > self.max:
            raise ValueError(f"{self.label} : " + ("un nombre plus petit que 1." if .999 < self.max < 1 else f"maximum {self.max:g}."))
        return x

    def _number(self, raw, variables):
        try:
            return float(raw)
        except (TypeError, ValueError):
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{self.label} : nombre attendu.") from None
        got = quantity(raw)             # « 5 mV »
        return got[0] if got else parse(raw, variables)


METHOD = Param("method", "Calcul", "auto", "choice", choices=[("auto", "auto"), ("simulation", "simulation")])


def _method(p):
    return ", method='simulation'" if p["method"] == "simulation" else ""


def _point(p):
    return f"complex({p['x']!r}, {p['im']!r})" if p["im"] or isinstance(p["im"], Literal) else repr(p["x"])


@dataclass
class Block:
    type: str
    label: str
    group: str
    code: object                    # (entrées: list[str], params: dict) -> expression
    params: list = field(default_factory=list)
    inputs: list = field(default_factory=list)   # (nom, type accepté) des ports
    output: str = "Y"
    variadic: bool = False          # un seul port, qui accepte plusieurs fils
    help: str = ""
    fallback: dict = field(default_factory=dict)    # port non branché -> paramètre qui le remplace
    optional: object = False        # des ports peuvent rester libres (tous, ou ceux de cette liste) : `code` reçoit None
    outputs: tuple = ()             # noms des sorties quand il y en a plusieurs
    report: object = None           # explications sous le résultat : une fonction de reports.py, ou "own" si le calcul les donne déjà
    percent: bool = False           # le nombre qui sort est une probabilité
    old: bool = False               # remplacé par un autre bloc : lu dans les anciens projets, plus proposé


POS = 1e-9
AGG = [("sum", "somme"), ("mean", "moyenne"), ("max", "maximum"), ("min", "minimum"),
       ("kth_largest", "k-ième plus grand"), ("kth_smallest", "k-ième plus petit"),
       ("sum_top", "somme des k plus grands"), ("sum_bottom", "somme des k plus petits")]
FUN = [("abs", "module |x|"), ("abs2", "module carré |x|²"), ("real", "partie réelle"),
       ("imag", "partie imaginaire"), ("phase", "phase (radians)"), ("square", "carré"), ("sqrt", "racine"), ("exp", "exponentielle"),
       ("log", "logarithme"), ("floor", "arrondi inférieur"), ("ceil", "arrondi supérieur"),
       ("round", "arrondi"), ("sin", "sinus (radians)"), ("cos", "cosinus (radians)"), ("tanh", "tangente hyperbolique")]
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


def parse_mean(text):
    """« 0 » ou « 0; 1; 2+1i » -> un nombre ou une liste."""
    sep = ";" if ";" in text else ","
    values = [parse_number(t) for t in text.split(sep) if t.strip()]
    if not values:
        raise ValueError("Moyenne : écris un nombre, ou un par élément.")
    values = [z if z.imag else z.real for z in values]
    return values[0] if len(values) == 1 else values


def _vector_code(i, p):
    if p["corr"] == "iid":
        mean = parse_mean(p["mean"])
        if isinstance(mean, list):
            raise ValueError("Éléments de même loi : écris une seule moyenne, ou choisis la covariance « matrice ».")
        return (f"complex_normal({mean!r}, {p['var']!r})" if p["kind"] == "complex"
                else f"normal({mean!r}, {p['var']!r} ** 0.5)") + f".vector({p['n']!r})"
    name = "complex_normal_vector" if p["kind"] == "complex" else "normal_vector"
    return f"{name}({parse_mean(p['mean'])!r}, {p['cov']})"


def _modulus_code(i, p):
    phases = f", phases={p['m']}" if p["phase"] == "psk" else ""
    return f"constant_modulus({p['radius']!r}{phases})"


def _vec(n):
    return "" if n == 1 and not isinstance(n, Literal) else f".vector({n!r})"


def _compare_code(i, p):
    if p["op"] in ("in", "out"):
        return f"{'between' if p['op'] == 'in' else 'out_of_range'}({i[0]}, {i[1]}, {p['high']!r})"
    return f"{i[0]}.eq({i[1]})" if p["op"] == "==" else f"{i[0]} {p['op']} {i[1]}"


def _reduce_code(i, p):
    if p["agg"] == "range":
        return f"({i[0]}.reduce('max') - {i[0]}.reduce('min'))"
    if p["agg"] == "element":
        return f"{i[0]}[{p['i'] - 1}]"
    k = f", k={p['k']}" if p["agg"].startswith(("kth", "sum_")) else ""
    return f"{i[0]}.reduce({p['agg']!r}{k})"


def _table_of(text):
    """Une ligne par état : « 0,9 ; 0,1 »."""
    text = re.sub(r",[ \t]+", " ", text) if ";" not in text else text          # « 0,7, 0,3 »
    rows = [[c for c in re.split(r"[;\s]+" if ";" in row or "," not in row or "." not in row else r"[,\s]+", row.strip()) if c] for row in text.splitlines() if row.strip()]
    try:
        return [[float(c.replace(",", ".")) for c in row] for row in rows]
    except ValueError:
        raise ValueError("Tableau : une ligne par état, des nombres séparés par des points-virgules.") from None


def _chain_code(i, p):
    values = names = None
    if p["values"].strip():
        try:
            values = [v for v, _ in _measures(p["values"])]
        except ValueError:          # « soleil ; pluie » : des noms
            names = [t.strip() for t in re.split(r"[;,\n]", p["values"]) if t.strip()]
    return f"state_chain({_table_of(p['table'])!r}, {values!r}, {p['start']}, {p['n']}" + (f", {names!r})" if names else ")")


def _system_code(i, p):
    if p["kind"] == "k":
        if p["k"] > len(i):
            raise ValueError(f"Il faut {int(p['k'])} pièces en marche, mais {len(i)} seulement {'est branchée' if len(i) == 1 else 'sont branchées'}. Branche une loi par pièce : un vecteur compte pour une seule entrée.")
        return f"kth_largest({p['k']}, {', '.join(i)})"
    return f"{'minimum' if p['kind'] == 'series' else 'maximum'}({', '.join(i)})"


def _logic_code(i, p):
    if p["op"] == "atleast":
        if p["k"] > len(i):
            raise ValueError(f"Au moins {int(p['k'])} vraies, mais {len(i)} condition{'s' * (len(i) > 1)} seulement.")
        return f"at_least({p['k']}, {', '.join(i)})"
    return f"{ {'and': 'all_of', 'or': 'any_of', 'not': 'none_of'}[p['op']] }({', '.join(i)})"


def _data(p):
    return repr([v for v, _ in _measures(p["data"])])


def _formula_code(i, p):
    return rewrite(p["formula"], dict(zip("ABCD", i)), p["_names"])


def _at(p):
    """« 90 ; 3 ; oui » : des nombres, des mots, ou des variables du projet."""
    out = []
    for t in (t.strip() for t in p["at"].replace("\n", ";").split(";")):
        if t:
            out.append(t if t in p["_names"] else repr(t))
    return "[" + ", ".join(out) + "]"


def _learn(name, *more):
    """Appel d'une fonction de learning.py : le tableau, puis les réglages dans l'ordre."""
    return lambda i, p: f"{name}({i[0]}, " + ", ".join(_at(p) if k == "at" else repr(p[k]) for k in more) + ")"


def _call(name):
    return lambda i, p: f"{name}({', '.join(i)})"


def _infix(op):
    return lambda i, p: f"{i[0]} {op} {i[1]}"


def _repeat_code(i, p):
    k = f", k={p['k']}" if p["agg"].startswith(("kth", "sum_")) else ""
    return f"{i[0]}.repeat({p['n']}, {p['agg']!r}{k})"


def _hyper(i, p):
    if p["good"] > p["size"]:
        raise ValueError("Il ne peut pas y avoir plus de bons que d'objets dans le lot.")
    if p["n"] > p["size"]:
        raise ValueError("On ne peut pas tirer plus d'objets qu'il n'y en a dans le lot.")
    return f"from_scipy(stats.hypergeom({p['size']}, {p['good']}, {p['n']}))"


def _scipy(expr):
    return lambda i, p: "from_scipy(stats." + expr.format(**p) + ")"


# Les groupes suivent les chapitres d'un cours de probabilités et statistiques, dans cet ordre.
CHAPTERS = SOURCES, OPERATIONS, ORDER, EVENTS, LINK, VERSUS, DECISION, INFERENCE, PROCESS, EXTREMES, RISK, SIGNAL, LEARNING = (
    "Lois de probabilité", "Opérations sur les variables", "Échantillons et ordre", "Événements et conditionnement",
    "Dépendance et corrélation", "Comparaison de lois", "Tests et décision", "Estimation et inférence",
    "Processus stochastiques", "Valeurs extrêmes", "Fiabilité et risque", "Signal et transmission", "Apprentissage sur des données")
EDGE = "Entrées et sorties"         # seulement à l'intérieur d'un bloc composé (voir composite.py)
REAL, ANY, VEC, DATA = "réel", "réel ou complexe", "vecteur", "données"

HOMES = """Surface ; Pièces ; Prix ; Vendu vite
32 ; 1 ; 118 ; oui
41 ; 2 ; 131 ; oui
45 ; 2 ; 156 ; non
52 ; 2 ; 164 ; oui
58 ; 3 ; 171 ; oui
63 ; 3 ; 199 ; oui
67 ; 3 ; 194 ; non
74 ; 4 ; 226 ; oui
79 ; 3 ; 221 ; non
85 ; 4 ; 257 ; non
92 ; 4 ; 262 ; oui
98 ; 5 ; 296 ; non
110 ; 5 ; 311 ; non
124 ; 6 ; 362 ; non"""
TRIALS = {"normal": ("normale", "normal(0, 1)"), "uniform": ("uniforme, 0 à 1", "uniform(0, 1)"), "complex": ("gaussienne complexe", "complex_normal(0, 1)"),
          "event": ("0 ou 1", "discrete([1, 0], [0.5, 0.5])")}

BLOCKS = {b.type: b for b in [
    Block("die", "Dé", SOURCES, lambda i, p: f"die({p['sides']})",
          [Param("sides", "Faces", 6, "int", 1, 10000)], output="X",
          help="Un entier entre 1 et le nombre de faces, tous équiprobables."),
    Block("table", "Loi discrète (table)", SOURCES, lambda i, p: f"discrete({parse_table(p['table'])!r})",
          [Param("table", "valeur:poids", "1:0.5, 2:0.3, 10:0.2", "text")], output="X",
          help="Valeurs et poids, ou une simple liste d'observations."),
    Block("constant", "Constante", SOURCES, lambda i, p: f"constant({p['value']!r})",
          [Param("value", "Valeur", 1)], output="X", help="Toujours la même valeur."),
    Block("bernoulli", "Bernoulli (oui ou non)", SOURCES, lambda i, p: f"discrete([1, 0], [{p['p']!r}, {1 - p['p']!r}])",
          [Param("p", "Probabilité", 0.5, min=0, max=1)], output="X",
          help="Vaut 1 avec la probabilité donnée, sinon 0."),
    Block("binomial", "Binomiale", SOURCES, _scipy("binom({n}, {p!r})"),
          [Param("n", "Essais", 10, "int", 1, 10000), Param("p", "Probabilité", 0.5, min=0, max=1)],
          output="X", help="Nombre de succès parmi n essais, comme le nombre de piles sur 10 lancers."),
    Block("geometric", "Géométrique", SOURCES, _scipy("geom({p!r})"),
          [Param("p", "Chance de succès", 0.2, min=0.001, max=1)], output="X",
          help="Nombre d'essais jusqu'au premier succès, comme le nombre de lancers avant de faire un 6."),
    Block("hypergeometric", "Hypergéométrique", SOURCES, _hyper,
          [Param("size", "Taille du lot", 52, "int", 1, 100000), Param("good", "Bons dans le lot", 4, "int", 0, 100000), Param("n", "Nombre de tirages", 5, "int", 1, 10000)], output="X",
          help="Nombre de bons quand on tire sans remettre, comme le nombre d'as dans une main de 5 cartes."),
    Block("poisson", "Poisson", SOURCES, _scipy("poisson({lam!r})"),
          [Param("lam", "Moyenne", 3, min=POS, max=10000)], output="X",
          help="Nombre d'événements sur une période, quand ils arrivent au hasard."),
    Block("normal", "Normale", SOURCES, lambda i, p: f"normal({p['mu']!r}, {p['sigma']!r})",
          [Param("mu", "Moyenne", 0), Param("sigma", "Écart-type", 1, min=POS)], output="X",
          help="La courbe en cloche, symétrique autour de la moyenne."),
    Block("complex_normal", "Gaussienne complexe", SOURCES,
          lambda i, p: "complex_normal(" + (f"{p['re']!r}" if p["im"] == 0 else f"{p['re']!r}")
          + f", {p['var']!r}" + ("" if p["im"] == 0 else f", {p['im']!r}") + ")",
          [Param("var", "Variance totale", 1, min=POS), Param("re", "Moyenne (re)", 0), Param("im", "Moyenne (im)", 0)],
          output="z",
          help="Circulaire. Variance totale E|z − μ|² : la moitié sur chaque partie, réelle et imaginaire."),
    Block("modulus", "Module constant", SOURCES, _modulus_code,
          [Param("radius", "Module A", 1, min=POS),
           Param("phase", "Phase", "uniform", "choice",
                 choices=[("uniform", "uniforme"), ("psk", "M phases")]),
           Param("m", "Nombre de phases M", 4, "int", 2, 1024)],
          output="z", help="Amplitude fixe, phase aléatoire (uniforme, ou M phases : PSK)."),
    Block("uniform", "Uniforme", SOURCES, lambda i, p: f"uniform({p['a']!r}, {p['b']!r})",
          [Param("a", "Minimum", 0), Param("b", "Maximum", 1)], output="X",
          help="Toutes les valeurs de l'intervalle se valent."),
    Block("exponential", "Exponentielle", SOURCES, lambda i, p: f"exponential({p['mean']!r})",
          [Param("mean", "Moyenne", 1, min=POS)], output="X",
          help="Temps d'attente sans mémoire."),
    Block("lognormal", "Log-normale", SOURCES, lambda i, p: f"normal({p['mu']!r}, {p['sigma']!r}){_vec(p['dim'])}.apply('exp')",
          [Param("mu", "μ du log", 0), Param("sigma", "σ du log", 0.5, min=POS, max=5)],
          output="X", help="Exponentielle d'une gaussienne."),
    Block("gamma", "Gamma", SOURCES, lambda i, p: f"gamma({p['shape']!r}, {p['scale']!r})",
          [Param("shape", "Forme", 2, min=0.05), Param("scale", "Échelle", 1, min=POS)], output="X",
          help="Somme d'exponentielles, généralisée."),
    Block("chi2", "Khi-deux", SOURCES, lambda i, p: f"gamma({p['df']!r} / 2, 2)",
          [Param("df", "Degrés de liberté", 3, min=0.1)], output="X",
          help="Somme de carrés de gaussiennes centrées réduites, une par degré de liberté. Sert dans beaucoup de tests."),
    Block("beta", "Bêta", SOURCES, _scipy("beta({a!r}, {b!r})"),
          [Param("a", "α", 2, min=0.05), Param("b", "β", 5, min=0.05)], output="X",
          help="Une proportion entre 0 et 1."),
    Block("student", "Student", SOURCES, lambda i, p: f"student({p['df']!r}, {p['loc']!r}, {p['scale']!r})",
          [Param("df", "Degrés de liberté", 4, min=0.2), Param("loc", "Centre", 0), Param("scale", "Échelle", 1, min=POS)], output="X",
          help="Comme une gaussienne, avec plus de valeurs extrêmes. Jusqu'à 2 degrés, la variance est infinie."),
    Block("weibull", "Weibull", SOURCES, lambda i, p: f"weibull({p['shape']!r}, {p['scale']!r})",
          [Param("shape", "Forme", 1.5, min=0.1), Param("scale", "Échelle", 1, min=POS)], output="X",
          help="Durées de vie, vent, fouillis radar. Forme 1 : exponentielle ; forme 2 : Rayleigh."),
    Block("rayleigh", "Rayleigh", SOURCES, lambda i, p: f"rayleigh({p['power']!r})",
          [Param("power", "Puissance E[X²]", 1, min=POS)], output="X",
          help="Module d'un bruit gaussien complexe."),
    Block("rice", "Rice", SOURCES, lambda i, p: f"rice({p['amplitude']!r}, {p['var']!r})",
          [Param("amplitude", "Amplitude", 2, min=POS), Param("var", "Variance du bruit", 1, min=POS)], output="X",
          help="Module d'un signal d'amplitude fixe dans un bruit gaussien complexe."),
    Block("nakagami", "Nakagami", SOURCES, lambda i, p: f"nakagami({p['shape']!r}, {p['power']!r})",
          [Param("shape", "Forme m", 2, min=0.05), Param("power", "Puissance E[X²]", 1, min=POS)], output="X",
          help="Amplitude reçue après évanouissements. Forme 1 : Rayleigh ; plus elle est grande, plus l'amplitude est stable."),
    Block("k_law", "Loi K", SOURCES, lambda i, p: f"k_law({p['shape']!r}, {p['power']!r})",
          [Param("shape", "Forme ν", 1, min=0.05, max=50), Param("power", "Puissance E[X²]", 1, min=POS)], output="X",
          help="Amplitude du fouillis radar : un bruit dont la puissance fluctue. Petite forme : fouillis impulsif ; grande : Rayleigh."),

    Block("extreme", "Valeurs extrêmes (GEV)", SOURCES, lambda i, p: f"extreme_law({p['loc']!r}, {p['scale']!r}, {p['shape']!r})",
          [Param("loc", "Position", 100), Param("scale", "Échelle", 20, min=POS), Param("shape", "Forme", 0.1, min=-1, max=2)], output="X",
          help="Le maximum d'une année, d'un lot ou d'une série : crue, vent, charge. Forme 0 : loi de Gumbel ; positive : pas de limite."),
    Block("expert", "Avis d'expert (PERT)", SOURCES, lambda i, p: f"expert_law({p['low']!r}, {p['mode']!r}, {p['high']!r}, {p['kind']!r})",
          [Param("low", "Pessimiste ou bas", 2), Param("mode", "Le plus probable", 3), Param("high", "Optimiste ou haut", 7),
           Param("kind", "Ces valeurs sont", "pert", "choice", choices=[("pert", "les limites (PERT)"), ("triangle", "les limites (triangle)"), ("quantiles", "1 sur 10, 1 sur 2, 9 sur 10")])], output="X",
          help="Une loi à partir de trois valeurs données par quelqu'un qui connaît le sujet."),
    Block("drawn", "Densité dessinée", SOURCES, lambda i, p: f"drawn_law({parse_points(p['shape'])!r})",
          [Param("shape", "Courbe x:hauteur", "0:0 ; 1:2 ; 2:3 ; 4:1 ; 6:1.5 ; 8:0", "drawing")], output="X",
          help="Trace la courbe au doigt : là où elle est haute, les valeurs sortent souvent."),

    Block("vector", "Vecteur gaussien", SOURCES, _vector_code,
          [Param("kind", "Type", "complex", "choice", choices=[("real", "réel"), ("complex", "complexe")]),
           Param("corr", "Covariance", "iid", "choice",
                 choices=[("iid", "aucune"), ("matrix", "matrice")]),
           Param("n", "dim", 8, "int", 1, 256), Param("var", "Variance", 1, min=POS),
           Param("cov", "Matrice", {"rows": [["1", "0.5"], ["0.5", "1"]]}, "matrix"),
           Param("mean", "Moyenne : un nombre, ou un par élément", "0", "text")],
          output="x", help="Plusieurs gaussiennes sur un seul fil : indépendantes, ou corrélées par une matrice."),
    Block("stack", "Vecteur aléatoire", ORDER, _call("vector_of"), variadic=True, inputs=[("lois", ANY)], output="vecteur",
          help="Réunit plusieurs lois en un vecteur : un élément par fil, dans l'ordre. Les éléments restent indépendants, sauf si leurs fils partagent un tirage."),
    Block("component", "Élément i", ORDER, lambda i, p: f"{i[0]}[{p['i'] - 1}]",
          [Param("i", "Numéro de l'élément", 1, "int", 1)], inputs=[("x", VEC)], output="x_i",
          help="Extrait une valeur du vecteur (la première porte le numéro 1).", old=True),
    Block("reduce", "Statistique d'un vecteur", ORDER, _reduce_code,
          [Param("agg", "Garder", "max", "choice", choices=[*AGG, ("range", "étendue (max − min)"), ("element", "élément i")]), Param("k", "Rang, ou combien", 2, "int", 1), Param("i", "Numéro de l'élément", 1, "int", 1)],
          inputs=[("x", VEC)], help="Une seule valeur à partir du vecteur : son maximum, sa somme… ou un de ses éléments (le premier porte le numéro 1)."),

    Block("max", "Maximum", ORDER, _call("maximum"), variadic=True, inputs=[("entrées", REAL)],
          help="La plus grande des entrées branchées."),
    Block("min", "Minimum", ORDER, _call("minimum"), variadic=True, inputs=[("entrées", REAL)],
          help="La plus petite des entrées branchées."),
    Block("kth", "Statistique d'ordre (k-ième)", ORDER,
          lambda i, p: f"kth_{p['side']}({p['k']}, {', '.join(i)})",
          [Param("k", "Rang", 2, "int", 1),
           Param("side", "En partant du", "largest", "choice",
                 choices=[("largest", "plus grand"), ("smallest", "plus petit")])],
          variadic=True, inputs=[("entrées", REAL)], help="Range les entrées branchées et garde celle d'un rang : la 2e plus grande, la 3e plus petite."),
    Block("add", "Somme", OPERATIONS, _call("total"), variadic=True, inputs=[("entrées", ANY)],
          help="La somme des entrées branchées."),
    Block("mul", "Produit", OPERATIONS, _call("product"), variadic=True, inputs=[("entrées", ANY)],
          help="Le produit des entrées branchées."),
    Block("sub", "Différence A − B", OPERATIONS, _infix("-"), inputs=[("A", ANY), ("B", ANY)], output="A − B",
          help="Retire B de A."),
    Block("div", "Quotient A ÷ B", OPERATIONS, _infix("/"), inputs=[("A", ANY), ("B", ANY)], output="A ÷ B",
          help="Divise A par B."),

    Block("formula", "Formule libre", OPERATIONS, _formula_code, [Param("formula", "Formule", "A*B/(1+C)", "formula")],
          inputs=[(c, REAL) for c in "ABCD"], optional=True, output="résultat",
          help="Écris ton calcul avec les lettres des fils et tes variables : A*B/(R*T), sqrt(A^2+B^2), si(A > 3; B; 0)."),
    Block("response", "Fonction donnée par points", OPERATIONS, lambda i, p: f"interpolate({i[0]}, {parse_points(p['points'])!r})",
          [Param("points", "Points x:y", "0:0 ; 1:2 ; 2:5 ; 3:6", "lines")], inputs=[("X", REAL)], output="y(X)",
          help="Le résultat de ton propre calcul, donné point par point : colle deux colonnes, x et y. En ligne droite entre les points."),
    Block("repeat", "Échantillon de n tirages", ORDER, _repeat_code,
          [Param("n", "Tirages", 4, "int", 1, 100000), Param("agg", "Garder", "sum", "choice", choices=AGG),
           Param("k", "Rang, ou combien", 3, "int", 1)], inputs=[("X", ANY)],
          help="Fait n nouveaux tirages indépendants de X, puis les résume."),
    Block("affine", "Transformation affine a·X + b", OPERATIONS, lambda i, p: f"{i[0]} * {p['a']!r} + {p['b']!r}",
          [Param("a", "Multiplier par (a)", 1), Param("b", "Ajouter (b)", 0)], inputs=[("X", ANY)],
          output="a·X + b", help="Change l'échelle et décale."),
    Block("apply", "Fonction d'une variable f(X)", OPERATIONS, lambda i, p: f"{i[0]}.apply({p['f']!r})",
          [Param("f", "Fonction", "abs", "choice", choices=FUN)], inputs=[("X", ANY)],
          output="f(X)", help="Applique la fonction à chaque valeur."),
    Block("db", "Décibels", SIGNAL, lambda i, p: f"{i[0]}.db({p['kind']!r})",
          [Param("kind", "X est une", "power", "choice", choices=[("power", "puissance"), ("amplitude", "amplitude")])],
          inputs=[("X", ANY)], output="dB", help="Puissance : 10·log₁₀(X). Amplitude : 20·log₁₀|X|."),
    Block("convert", "Saturation et quantification", SIGNAL,
          lambda i, p: f"{i[0]}.convert({p['full']!r}{'' if p['mode'] == 'clip' else ', ' + repr(p['bits'])})",
          [Param("mode", "Effet", "both", "choice", choices=[("both", "saturer et quantifier"), ("clip", "saturer seulement")]),
           Param("full", "Pleine échelle A", 3, min=1e-6), Param("bits", "Bits", 3, "int", 1, 16)],
          inputs=[("X", ANY)],
          help="Comme un convertisseur analogique-numérique : bloque X entre −A et A, puis l'arrondit à 2^bits niveaux."),
    Block("fresh", "Copie indépendante de X", OPERATIONS, lambda i, p: f"{i[0]}.fresh()", inputs=[("X", ANY)], output="X′",
          help="Copie indépendante de X : même loi, autre tirage."),

    Block("compare", "Comparer A et B", EVENTS,
          _compare_code,
          [Param("op", "Test", ">", "choice", choices=[*CMP, ("in", "entre B et C"), ("out", "hors de B à C")]), Param("value", "Valeur de B", 0), Param("high", "Valeur de C", 1)],
          inputs=[("A", REAL), ("B", REAL)], output="0 ou 1", fallback={1: "value"},
          help="Pose une question, comme « A > B ? », et donne la probabilité que ce soit vrai. Vaut 1 si oui, 0 si non. B : un fil, ou une valeur."),
    Block("logic", "Union, intersection (et, ou)", EVENTS, _logic_code,
          [Param("op", "Vrai si", "and", "choice", choices=[("and", "toutes sont vraies (et)"), ("or", "au moins une (ou)"), ("not", "aucune (non)"), ("atleast", "au moins k")]),
           Param("k", "Combien au moins", 2, "int", 1)], variadic=True, inputs=[("conditions", "0 ou 1")], output="0 ou 1",
          help="Plusieurs conditions en une seule : toutes vraies (et), au moins une (ou), aucune (non). Avec un seul fil, « aucune » veut dire « non »."),
    Block("where", "Valeur selon un événement", EVENTS, _call("where"),
          inputs=[("condition", "0 ou 1"), ("si vraie", ANY), ("si fausse", ANY)],
          help="Sort une valeur quand la condition est vraie, et une autre quand elle est fausse."),
    Block("conditional", "Loi conditionnelle à un seuil", EVENTS,
          lambda i, p: f"given({i[0]}, {_compare_code([i[1] or i[0], i[2]], p)})",
          [Param("op", "Condition", ">", "choice", choices=[(">", "> supérieur à"), (">=", "≥ au moins"), ("<", "< inférieur à"), ("<=", "≤ au plus"), ("==", "= égal à"), ("in", "entre deux seuils"), ("out", "hors de deux seuils")]),
           Param("value", "Seuil", 0), Param("high", "Seuil haut", 1)],
          inputs=[("X", ANY), ("Y", REAL), ("Seuil", REAL)], output="X sachant", outputs=("X sachant", "condition 0 ou 1"), fallback={2: "value"}, optional=(1,),
          help="Loi de X quand X dépasse un seuil, ou l'atteint. Branche Y pour poser la condition sur Y. « condition » va sur « Valeur selon un événement »."),
    Block("given", "Loi conditionnelle X | C", EVENTS, _call("given"),
          inputs=[("X", ANY), ("condition", "0 ou 1")], output="X | C",
          help="Ne garde que les cas où la condition est vraie, et montre X dans ces cas-là. Exemple : le total de deux dés, si tu sais qu'il dépasse 8. La sortie est un nouveau tirage."),
    Block("mixture", "Mélange de deux lois", EVENTS, lambda i, p: f"mixture({p['p']!r}, {i[0]}, {i[1]})",
          [Param("p", "Probabilité de A", 0.5, min=0, max=1)], inputs=[("A", ANY), ("B", ANY)],
          help="A avec la probabilité donnée, sinon B."),

    Block("threshold", "Quantile (calculer un seuil)", DECISION, lambda i, p: f"threshold({i[0]}, {p['p']!r}, {p['side']!r})",
          [Param("side", "Régler", "above", "choice", choices=[("above", "P(X > s)"), ("below", "P(X < s)")]),
           Param("p", "à la valeur", 0.001, min=1e-9, max=1 - 1e-9)], inputs=[("X", REAL)], output="s",
          help="Calcule s d'après la loi de X. Branche ensuite s sur « Comparer A et B »."),
    Block("detect", "Test de détection (Pfa, Pd)", DECISION, lambda i, p: f"detect({i[0]}, {i[1]}, pfa={p['pfa']!r})",
          [Param("pfa", "Fausse alarme Pfa", 0.001, min=1e-12, max=0.999)],
          inputs=[("H0 : bruit seul", REAL), ("H1 : avec signal", REAL)], output="0 ou 1",
          help="Règle le seuil sur H0 pour tenir la fausse alarme, puis donne la probabilité de détection."),

    Block("best_order", "Quantité optimale à prévoir", DECISION, lambda i, p: f"best_order({i[0]}, {p['under']!r}, {p['over']!r})",
          [Param("under", "Coût d'un manque", 5, min=POS), Param("over", "Coût d'un reste", 1, min=POS)], inputs=[("demande", REAL)], output="quantité", report="own",
          help="Le meilleur stock, ou la meilleure marge, quand manquer et gâcher ne coûtent pas pareil."),
    Block("best_cut", "Décision à coût minimal", DECISION, lambda i, p: f"best_cut({i[0]}, {i[1]}, {p['prior']!r}, {p['alarm']!r}, {p['miss']!r})",
          [Param("prior", "Part de cas à trouver", 0.1, min=1e-9, max=1 - 1e-9), Param("alarm", "Coût d'une fausse alerte", 1, min=POS), Param("miss", "Coût d'un cas manqué", 10, min=POS)],
          inputs=[("cas normaux", REAL), ("cas à trouver", REAL)], output="seuil", report="own",
          help="À partir de quelle valeur agir, quand se tromper dans un sens coûte plus cher que dans l'autre."),

    Block("path", "Marche aléatoire ou AR(1)", PROCESS, lambda i, p: f"random_path({i[0]}, {p['n']!r}, {(p['keep'] if p['kind'] == 'memory' else 1)!r}, {p['start']!r})",
          [Param("kind", "Type", "walk", "choice", choices=[("walk", "marche au hasard"), ("memory", "bruit qui a de la mémoire")]),
           Param("keep", "Part gardée à chaque pas", 0.8, min=-1, max=1), Param("start", "Départ", 0), Param("n", "Nombre de pas", 30, "int", 1, 256)],
          inputs=[("un pas", REAL)], output="trajectoire", help="Chaque pas ajoute un nouveau tirage de X à la valeur d'avant. Sort toute la trajectoire, un élément par pas."),
    Block("chain", "Chaîne de Markov", PROCESS, _chain_code,
          [Param("table", "Chances de passage, une ligne par état", "0.9 ; 0.1\n0.4 ; 0.6", "lines"), Param("values", "Nom ou valeur de chaque état", "", "text"),
           Param("start", "État de départ", 1, "int", 1, 30), Param("n", "Nombre de pas", 20, "int", 1, 256)], output="états", report="own",
          help="Beau temps ou pluie, marche ou panne : la suite ne dépend que de l'état présent. Écris les noms des états, par exemple « soleil ; pluie »."),
    Block("queue", "File d'attente", PROCESS, lambda i, p: f"queue_time({i[0]}, {i[1]}, {p['servers']!r}, {p['what']!r})",
          [Param("servers", "Serveurs", 1, "int", 1, 50), Param("what", "Donner", "wait", "choice", choices=[("wait", "l'attente"), ("stay", "l'attente et le service")])],
          inputs=[("entre deux arrivées", REAL), ("durée du service", REAL)], output="durée", report="own",
          help="Combien de temps on attend quand les demandes arrivent au hasard sur un nombre limité de serveurs."),
    Block("project", "Planning d'un projet (PERT)", RISK, lambda i, p: f"schedule({p['tasks']!r}, {p['what']!r})",
          [Param("tasks", "nom ; optimiste ; probable ; pessimiste ; coût par jour ; après", planning.SAMPLE, "lines"),
           Param("what", "Donner", "time", "choice", choices=[("time", "la durée"), ("cost", "le coût")]), Param("share", "Tenir avec une chance de", 0.8, min=0.01, max=0.99)],
          output="total", report=lambda laws, out, tasks, **p: planning.report(laws, out, tasks, **p),
          help="Enchaîne des tâches incertaines : date et budget tenus 8 fois sur 10, et tâches qui retardent la fin."),

    Block("tolerance", "Capabilité (Cp, Cpk)", RISK, lambda i, p: f"out_of_range({i[0]}, {p['low']!r}, {p['high']!r})",
          [Param("low", "Limite basse", -3), Param("high", "Limite haute", 3)], inputs=[("X", REAL)], output="hors limites (0 ou 1)", report=reports.tolerance,
          help="Vaut 1 si X sort des limites. Donne le taux de rebut, Cp et Cpk."),
    Block("strength", "Résistance et contrainte (β)", RISK, lambda i, p: f"{i[1]} > {i[0]}", inputs=[("résistance", REAL), ("charge", REAL)], output="échec (0 ou 1)", report=reports.strength,
          help="Vaut 1 si la charge dépasse la résistance. Donne le risque d'échec et l'indice de sûreté β."),
    Block("system", "Fiabilité d'un système", RISK, _system_code,
          [Param("kind", "Montage", "series", "choice", choices=[("series", "en série"), ("parallel", "en parallèle"), ("k", "k sur n")]), Param("k", "Pièces nécessaires k", 2, "int", 1),
           Param("mission", "Durée à tenir", 1, min=0)], variadic=True, inputs=[("durées de vie", REAL)], output="durée de vie", report=reports.system,
          help="Durée de vie d'un ensemble de pièces, d'après celle de chacune."),
    Block("uptime", "Disponibilité (pannes)", RISK, lambda i, p: f"uptime({i[0]}, {i[1]}, {p['units']!r}, {p['need']!r}, {p['period']!r})",
          [Param("units", "Machines", 1, "int", 1, 100), Param("need", "Dont nécessaires", 1, "int", 1, 100), Param("period", "Période", 8760, min=POS)],
          inputs=[("durée de marche", REAL), ("durée de réparation", REAL)], output="disponibilité", report="own", percent=True,
          help="Part du temps où le système marche, quand on répare ce qui casse. 8 760 heures font un an."),
    Block("losses", "Somme aléatoire (pertes)", RISK, lambda i, p: f"compound_sum({i[0]}, {i[1]})", inputs=[("nombre", "entier"), ("montant", REAL)], output="total", report=reports.losses,
          help="La somme d'un nombre aléatoire de montants aléatoires : sinistres d'une année, commandes d'un jour."),
    Block("shortfall", "Moyenne des pires cas (CVaR)", RISK, lambda i, p: f"expected_shortfall({i[0]}, {p['p']!r}, {p['side']!r})",
          [Param("p", "Part de pires cas", 0.05, min=1e-9, max=.5), Param("side", "Le pire est", "above", "choice", choices=[("above", "en haut (perte)"), ("below", "en bas (gain)")])],
          inputs=[("X", REAL)], output="moyenne au-delà", report="own", help="La valeur moyenne dans les pires cas, pas seulement la limite."),
    Block("rare", "Probabilité d'événement rare", EXTREMES, lambda i, p: f"rare_event({i[0]}, {i[1]})", [Param("limit", "Valeur de B", 5)], inputs=[("A", REAL), ("B", REAL)], fallback={1: "limit"}, output="P(A > B)", report="own", percent=True,
          help="Chance que A dépasse B, même une sur un milliard : la simulation est guidée vers l'événement."),
    Block("return_level", "Période de retour", EXTREMES, lambda i, p: f"return_level({i[0]}, {p['years']!r}, {p['life']!r})",
          [Param("years", "Une fois toutes les … périodes", 100, min=1.001), Param("life", "Durée de l'ouvrage", 50, min=POS)], inputs=[("maximum d'une période", REAL)], output="valeur", report="own",
          help="La crue du siècle : la valeur dépassée une fois tous les cent ans. Pour partir de relevés, utilise « Mesures »."),
    Block("zone", "Région de confiance (position)", INFERENCE, lambda i, p: f"position_zone({i[0]}, {i[1]}, {p['level']!r})", [Param("level", "Part contenue", 0.95, min=0.01, max=0.9999)],
          inputs=[("X", REAL), ("Y", REAL)], output="aire", report="own", help="L'ellipse qui contient la vraie position, avec la confiance choisie."),

    Block("learned", "Inférence bayésienne", INFERENCE, lambda i, p: f"learned({i[0]}, {p['data']!r}, {p['about']!r}, {p['sigma']!r}, {p['give']!r})",
          [Param("about", "Le paramètre est", "mean", "choice", choices=[("mean", "la moyenne des mesures"), ("share", "une proportion (mesures 0 ou 1)"), ("rate", "un nombre moyen par période"), ("life", "une durée moyenne")]),
           Param("data", "Mesures", "1.2 ; 0.8 ; 1.5", "lines"), Param("sigma", "Écart-type d'une mesure", 1, min=POS),
           Param("give", "Donner", "parameter", "choice", choices=[("parameter", "le paramètre corrigé"), ("next", "la prochaine mesure")])],
          inputs=[("idée de départ", REAL)], output="après mesures", report="own",
          help="Pars d'une idée de départ, ajoute des mesures : la loi se corrige toute seule (Bayes)."),
    Block("precision", "Intervalle de confiance", INFERENCE, lambda i, p: f"estimate_precision({i[0]}, {p['n']!r}, {p['what']!r}, {p['level']!r}, {p['goal']!r})",
          [Param("what", "Estimer", "mean", "choice", choices=[("mean", "la moyenne"), ("std", "l'écart-type"), ("median", "la médiane")]), Param("n", "Mesures", 30, "int", 2, 10 ** 9),
           Param("level", "Confiance", 0.95, min=0.01, max=0.99999), Param("goal", "Précision voulue ±", 0.1, min=1e-12)], inputs=[("une mesure", REAL)], output="précision ±", report="own",
          help="À combien près on connaîtra un paramètre après n mesures, et combien il en faut."),
    Block("check", "Calibration des prévisions", INFERENCE, lambda i, p: f"forecast_check({i[0]}, {_data(p)})", [Param("data", "Ce qui s'est passé", "0.3 ; -1.1 ; 0.8 ; 1.9 ; -0.2", "lines")],
          inputs=[("prévision", REAL)], output="dans l'intervalle à 80 %", report="own", percent=True, help="Compare la loi prévue aux résultats réels, et dit si elle était trop optimiste."),
    Block("interim", "Test séquentiel", DECISION, lambda i, p: f"interim_risk({p['looks']!r}, {p['alpha']!r}, {p['rule']!r}, {p['power']!r})",
          [Param("looks", "Regards prévus", 5, "int", 1, 20), Param("rule", "Règle d'arrêt", "obf", "choice", choices=[("none", "p sous le risque, sans correction"), ("pocock", "même seuil à chaque regard (Pocock)"), ("obf", "strict au début (O'Brien-Fleming)")]),
           Param("alpha", "Risque accepté", 0.05, min=1e-6, max=.5), Param("power", "Puissance voulue", 0.9, min=.05, max=.999)], output="fausse alerte", report="own", percent=True,
          help="Regarder les résultats en cours de route sans fausser la conclusion : les seuils à chaque regard."),
    Block("accelerated", "Essais accélérés", RISK, lambda i, p: f"accelerated_life({p['data']!r}, {p['use']!r}, {p['model']!r})",
          [Param("model", "On force par", "heat", "choice", choices=[("heat", "la température (°C)"), ("power", "l'effort (tension, charge)")]), Param("data", "niveau : durées (+ si encore en marche)", trials.SAMPLE, "lines"),
           Param("use", "Niveau normal", 55)], output="durée de vie", report=lambda laws, out, data, **p: trials.life_report(laws, out, data, **p),
          help="Déduit la durée de vie normale d'essais faits plus chaud ou plus fort."),

    Block("echo", "Écho radar (Swerling)", SIGNAL, lambda i, p: f"radar_echo({p['target']!r}, {p['snr']!r}, {p['pulses']!r})",
          [Param("target", "Cible", "1", "choice", choices=list(radar.TARGETS.items())), Param("snr", "SNR par impulsion (dB)", 10, min=-60, max=80), Param("pulses", "Impulsions cumulées", 1, "int", 1, 256),
           Param("pfa", "Fausse alarme (rapport)", 1e-4, min=1e-12, max=.5)], output="puissance", report=lambda laws, out, **p: radar.echo_report(**p),
          help="Puissance reçue d'une cible qui scintille (Swerling), bruit de puissance 1, impulsions additionnées."),
    Block("cfar", "Détection CFAR", SIGNAL, lambda i, p: f"adaptive_threshold({p['way']!r}, {p['cells']!r}, {p['pfa']!r}, {p['target']!r}, {p['snr']!r}, {p['pulses']!r})",
          [Param("way", "Bruit estimé par", "ca", "choice", choices=[("ca", "la moyenne des cases (CA)"), ("go", "la plus forte moitié (GO)"), ("so", "la plus faible moitié (SO)"), ("os", "la case aux ¾ du classement (OS)")]),
           Param("cells", "Cases voisines", 16, "int", 2, 512), Param("pfa", "Fausse alarme Pfa", 1e-4, min=1e-12, max=.5), Param("target", "Cible", "1", "choice", choices=[c for c in radar.TARGETS.items() if c[0] != "none"]),
           Param("snr", "SNR par impulsion (dB)", 15, min=-60, max=80), Param("pulses", "Impulsions cumulées", 1, "int", 1, 256)], output="Pd", report="own", percent=True,
          help="CFAR : le seuil se règle sur les cases voisines. Donne la détection, et ce que cela fait perdre."),
    Block("symbols", "Taux d'erreur symbole", SIGNAL, lambda i, p: f"symbol_errors({i[0]}, {p['scheme']!r}, {p['per']!r})",
          [Param("scheme", "Modulation", "qpsk", "choice", choices=[(k, v[0]) for k, v in radar.SCHEMES.items()]), Param("snr", "SNR (dB)", 10, min=-60, max=80),
           Param("per", "SNR donné par", "symbol", "choice", choices=[("symbol", "symbole (Es/N0)"), ("bit", "bit (Eb/N0)")])], inputs=[("SNR en dB", REAL)], fallback={0: "snr"}, output="symboles faux", report="own", percent=True,
          help="Part de symboles mal reçus selon le bruit, pour chaque modulation. Branche une loi de SNR pour un canal qui fluctue."),

    Block("linked", "Copule (lois dépendantes)", LINK, lambda i, p: f"linked({', '.join(i)}, rho={p['rho']!r}, kind={p['kind']!r})",
          [Param("rho", "Corrélation", 0.7, min=-0.9999, max=0.9999), Param("kind", "Lien", "normal", "choice", choices=[("normal", "classique (copule gaussienne)"), ("t", "extrêmes ensemble, haut et bas"), ("low", "elles chutent ensemble"), ("high", "elles montent ensemble")])],
          variadic=True, inputs=[("entrées", REAL)], output="vecteur lié", report="own",
          help="Fait varier ensemble des lois quelconques. Sort un vecteur : un élément par fil, dans l'ordre."),
    Block("joint", "Loi jointe de X et Y", LINK, lambda i, p: f"dependence({i[0]}, {i[1]}, {p['measure']!r}, {p['part']!r}{_method(p)})",
          [Param("measure", "Mesure", "pearson", "choice", choices=[("pearson", "corrélation"), ("spearman", "corrélation des rangs"), ("explained", "part de Y expliquée par X")]),
           Param("part", "Regarder", "abs", "choice", choices=[("abs", "module"), ("real", "partie réelle"), ("imag", "partie imaginaire")]), METHOD],
          inputs=[("X", ANY), ("Y", ANY)], output="lien",
          help="X et Y sont-elles liées ? Le nuage montre comment l'une bouge avec l'autre."),
    Block("distance", "Distance entre deux lois", VERSUS, lambda i, p: f"law_distance({i[0]}, {i[1]}, {p['measure']!r}{_method(p)})",
          [Param("measure", "Mesure", "ks", "choice", choices=[("ks", "Kolmogorov"), ("tv", "variation totale"), ("w1", "Wasserstein"), ("kl", "Kullback-Leibler")]), METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="écart",
          help="À quel point les lois de A et de B diffèrent : 0 si elles sont identiques."),
    Block("roc", "Courbe ROC", DECISION, lambda i, p: f"roc_area({i[0]}, {i[1]}{_method(p)})", [METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="aire",
          help="Peut-on distinguer B de A avec un seuil ? Aire de 0,5 : non. 1 ou 0 : toujours."),
    Block("qq", "Diagramme quantile-quantile", VERSUS, lambda i, p: f"quantile_match({i[0]}, {i[1]}, {p['part']!r}{_method(p)})",
          [Param("part", "Comparer", "abs", "choice", choices=[("abs", "module"), ("real", "partie réelle"), ("imag", "partie imaginaire")]), METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="corrélation",
          help="Où les lois diffèrent : au centre, dans les queues, par l'échelle. Lois identiques : les points suivent la diagonale."),
    Block("likelihood", "Rapport de vraisemblance (Bayes)", DECISION, lambda i, p: f"likely_first({i[0]}, {i[1]}, {_point(p)}, {p['prior']!r}{_method(p)})",
          [Param("x", "Valeur observée x", 1), Param("im", "Partie imaginaire", 0), Param("prior", "P(A) au départ", 0.5, min=1e-9, max=1 - 1e-9), METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="P(A | x)",
          help="Une valeur x est observée : vient-elle plutôt de A ou de B ?"),
    Block("power", "Puissance d'un test", DECISION,
          lambda i, p: f"test_power({i[0]}, {i[1]}, {p['n']!r}, {p['alpha']!r}, {p['test']!r}, {p['goal']!r}{_method(p)})",
          [Param("test", "Test", "means", "choice", choices=[("means", "moyennes (Student)"), ("ranks", "rangs (Mann-Whitney)"), ("cdfs", "cumuls (Kolmogorov)")]),
           Param("n", "Mesures de chaque", 30, "int", 2, 2000), Param("alpha", "Fausse alerte", 0.05, min=1e-6, max=0.5),
           Param("goal", "Puissance voulue", 0.9, min=0.01, max=0.999), METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="puissance",
          help="Avec n mesures de A et n de B, quelle chance de voir qu'elles diffèrent, dans un sens ou dans l'autre (test bilatéral) ?"),

    Block("dataset", "Tableau de données", LEARNING, lambda i, p: f"data_table({p['data']!r})",
          [Param("data", "Données, une ligne par cas", HOMES, "lines")], output="une ligne", report="own",
          help="Colle ou importe un tableau, avec le nom des colonnes sur la première ligne. Branche-le ensuite sur un bloc qui apprend."),
    Block("regression", "Régression linéaire", LEARNING, _learn("linear_fit", "target", "using", "at", "give"),
          [Param("target", "Colonne à prédire", "", "text"), Param("using", "D'après les colonnes", "", "text"), Param("at", "Valeurs connues du nouveau cas", "", "text"),
           Param("give", "Donner", "next", "choice", choices=[("next", "une nouvelle valeur"), ("mean", "la moyenne des cas semblables")])], inputs=[("tableau", DATA)], output="valeur prévue", report="own",
          help="Prédit un nombre, comme un prix d'après la surface. Donne toute la loi de la prévision, pas seulement sa moyenne."),
    Block("logistic", "Régression logistique", LEARNING, _learn("logistic_fit", "target", "using", "at", "wanted"),
          [Param("target", "Colonne à prédire", "", "text"), Param("using", "D'après les colonnes", "", "text"), Param("at", "Valeurs connues du nouveau cas", "", "text"), Param("wanted", "Réponse étudiée", "", "text")],
          inputs=[("tableau", DATA)], output="0 ou 1", report="own", help="Prédit une réponse oui ou non, comme « vendu ou pas ? », et donne sa probabilité."),
    Block("naive_bayes", "Classement bayésien naïf", LEARNING, _learn("bayes_class", "target", "using", "at", "wanted"),
          [Param("target", "Colonne à prédire", "", "text"), Param("using", "D'après les colonnes", "", "text"), Param("at", "Valeurs connues du nouveau cas", "", "text"), Param("wanted", "Réponse étudiée", "", "text")],
          inputs=[("tableau", DATA)], output="0 ou 1", report="own", help="Reconnaît une catégorie, comme « spam ou pas ? », en appliquant la formule de Bayes à chaque indice."),
    Block("groups", "Groupes cachés (mélange appris)", LEARNING, _learn("hidden_groups", "column", "groups"),
          [Param("column", "Colonne étudiée", "", "text"), Param("groups", "Nombre de groupes (0 : auto)", 0, "int", 0, 8)], inputs=[("tableau", DATA)], output="valeur", report="own",
          help="Retrouve seul les groupes mélangés dans une colonne, avec la part et la courbe de chacun."),
    Block("bootstrap", "Marge d'erreur (bootstrap)", LEARNING, _learn("bootstrap", "column", "what", "other"),
          [Param("column", "Colonne étudiée", "", "text"), Param("what", "Calculer", "mean", "choice", choices=[("mean", "la moyenne"), ("median", "la médiane"), ("std", "l'écart-type"), ("corr", "la corrélation")]),
           Param("other", "Deuxième colonne", "", "text")], inputs=[("tableau", DATA)], output="estimation", report="own",
          help="Retire au hasard dans tes propres lignes, des milliers de fois, pour voir de combien un résultat peut bouger."),
    Block("quality", "Qualité d'un modèle", LEARNING, _learn("model_quality", "target", "using", "model", "wanted"),
          [Param("target", "Colonne à prédire", "", "text"), Param("using", "D'après les colonnes", "", "text"),
           Param("model", "Modèle", "auto", "choice", choices=[("auto", "choisi selon la colonne"), ("linear", "régression linéaire"), ("logistic", "régression logistique"), ("bayes", "bayésien naïf")]), Param("wanted", "Réponse étudiée", "", "text")],
          inputs=[("tableau", DATA)], output="erreur", report="own", help="Mesure les erreurs d'un modèle sur des lignes qu'il n'a jamais vues, et les compare à une réponse toute faite."),

    Block("input", "Entrée", EDGE, lambda i, p: TRIALS[p["trial"]][1],
          [Param("trial", "Loi d'essai", "normal", "choice", choices=[(k, label) for k, (label, _) in TRIALS.items()])], output="X",
          help="Une entrée du bloc composé. La loi d'essai ne sert qu'ici, pour voir le résultat pendant que tu construis."),
    Block("output", "Sortie", EDGE, lambda i, p: i[0], inputs=[("X", ANY)],
          help="Une sortie du bloc composé : son nom sera affiché sur le bloc."),
]}

# L'interface réunit toutes les sources en un seul bloc : ces lois sont ses choix.
LAWS = {
    "Continues": ["normal", "uniform", "exponential", "gamma", "chi2", "beta", "lognormal", "student", "weibull", "rayleigh", "rice", "nakagami", "k_law", "extreme", "expert", "drawn"],
    "Complexes": ["complex_normal", "modulus"],
    "Discrètes": ["die", "bernoulli", "binomial", "poisson", "geometric", "hypergeometric", "table", "constant"],
    "Vecteurs": ["vector"],
}


def _with_dim(block):
    """Toute source simple peut aussi donner un vecteur de tirages indépendants."""
    one = block.code
    if block.type != "lognormal":       # la sienne se place avant l'exponentielle
        block.code = lambda i, p: one(i, p) + _vec(p["dim"])
    block.params.append(Param("dim", "dim", 1, "int", 1, 256))


for _b in BLOCKS.values():
    if _b.group == SOURCES and _b.type not in ("constant", "vector"):
        _with_dim(_b)


# Blocs aux réglages longs, affichés sur toute la largeur, et dont la sortie est toujours réelle.
LATE = {"dataset", "regression", "logistic", "naive_bayes", "groups", "bootstrap", "quality", "accelerated", "cfar", "chain", "check", "echo", "expert", "interim", "learned", "linked", "logic", "losses", "path", "precision", "project", "queue", "rare", "return_level", "shortfall", "strength", "symbols", "system", "tolerance", "uptime", "zone"}


def catalog():
    from .recipes import made
    law = {t: family for family, types in LAWS.items() for t in types}
    return [{
        "type": b.type, "label": b.label, "group": b.group, "help": b.help, "law": law.get(b.type),
        "inputs": [{"name": n, "accepts": a} for n, a in b.inputs], "output": b.output, "fallback": b.fallback, "variadic": b.variadic, "optional": b.optional, **({"outputs": b.outputs} if b.outputs else {}), "percent": b.percent, "old": b.old, "late": b.type in LATE, "made": made(b.type),
        "params": [{"name": p.name, "label": p.label, "default": p.default, "kind": p.kind,
                    "min": p.min, "max": p.max, "choices": p.choices} for p in b.params],
    } for b in sorted(BLOCKS.values(), key=lambda b: [*CHAPTERS, EDGE].index(b.group))]
