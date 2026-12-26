"""Catalogue des blocs : la seule source de vérité pour l'interface, le calcul
et l'export Python. Pour ajouter un bloc, ajoute une entrée à BLOCKS.

`code` est une expression de l'API publique ; elle sert à la fois à construire
la variable et à écrire le script exporté.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .matrices import parse_number
from .variables import Literal, parse


@dataclass
class Param:
    name: str
    label: str
    default: object
    kind: str = "float"            # float, int, choice, text, matrix
    min: float | None = None
    max: float | None = None
    choices: list = field(default_factory=list)

    def read(self, raw, variables=None):
        if self.kind == "choice":
            if raw not in [c[0] for c in self.choices]:
                raise ValueError(f"{self.label} : choix inconnu.")
            return raw
        if self.kind == "text":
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
            raise ValueError(f"{self.label} : minimum {self.min:g}.")
        if self.max is not None and x > self.max:
            raise ValueError(f"{self.label} : maximum {self.max:g}.")
        return x

    def _number(self, raw, variables):
        try:
            return float(raw)
        except (TypeError, ValueError):
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{self.label} : nombre attendu.") from None
        return parse(raw, variables)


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


def _reduce_code(i, p):
    k = f", k={p['k']}" if p["agg"].startswith(("kth", "sum_")) else ""
    return f"{i[0]}.reduce({p['agg']!r}{k})"


def _call(name):
    return lambda i, p: f"{name}({', '.join(i)})"


def _infix(op):
    return lambda i, p: f"{i[0]} {op} {i[1]}"


def _repeat_code(i, p):
    k = f", k={p['k']}" if p["agg"].startswith(("kth", "sum_")) else ""
    return f"{i[0]}.repeat({p['n']}, {p['agg']!r}{k})"


def _scipy(expr):
    return lambda i, p: "from_scipy(stats." + expr.format(**p) + ")"


SOURCES, VECTORS, COMBINE, TRANSFORM, LOGIC = ("Sources", "Vecteurs", "Combiner", "Transformer",
                                               "Conditions")
DECISION = "Décision"
VERSUS = "Comparer des lois"
LINK = "Dépendance"
EDGE = "Entrées et sorties"         # seulement à l'intérieur d'un bloc composé (voir composite.py)
REAL, ANY, VEC = "réel", "réel ou complexe", "vecteur"

TRIALS = {"normal": ("normale", "normal(0, 1)"), "uniform": ("uniforme, 0 à 1", "uniform(0, 1)"), "complex": ("gaussienne complexe", "complex_normal(0, 1)"),
          "event": ("0 ou 1", "discrete([1, 0], [0.5, 0.5])")}

BLOCKS = {b.type: b for b in [
    Block("die", "Dé", SOURCES, lambda i, p: f"discrete(range(1, {p['sides'] + 1}))",
          [Param("sides", "Faces", 6, "int", 1, 10000)], output="X",
          help="Un entier entre 1 et le nombre de faces, tous équiprobables."),
    Block("table", "Table de valeurs", SOURCES, lambda i, p: f"discrete({parse_table(p['table'])!r})",
          [Param("table", "valeur:poids", "1:0.5, 2:0.3, 10:0.2", "text")], output="X",
          help="Valeurs et poids, ou une simple liste d'observations."),
    Block("constant", "Constante", SOURCES, lambda i, p: f"constant({p['value']!r})",
          [Param("value", "Valeur", 1)], output="X", help="Toujours la même valeur."),
    Block("bernoulli", "Oui / non", SOURCES, lambda i, p: f"discrete([1, 0], [{p['p']!r}, {1 - p['p']!r}])",
          [Param("p", "Probabilité", 0.5, min=0, max=1)], output="X",
          help="Vaut 1 avec la probabilité donnée, sinon 0."),
    Block("binomial", "Binomiale", SOURCES, _scipy("binom({n}, {p!r})"),
          [Param("n", "Essais", 10, "int", 1, 10000), Param("p", "Probabilité", 0.5, min=0, max=1)],
          output="X", help="Nombre de succès parmi n essais."),
    Block("poisson", "Poisson", SOURCES, _scipy("poisson({lam!r})"),
          [Param("lam", "Moyenne", 3, min=POS, max=10000)], output="X",
          help="Nombre d'événements rares sur une période."),
    Block("normal", "Normale", SOURCES, lambda i, p: f"normal({p['mu']!r}, {p['sigma']!r})",
          [Param("mu", "Moyenne", 0), Param("sigma", "Écart-type", 1, min=POS)], output="X",
          help="Gaussienne réelle."),
    Block("complex_normal", "Gaussienne complexe", SOURCES,
          lambda i, p: "complex_normal(" + (f"{p['re']!r}" if p["im"] == 0 else f"complex({p['re']!r}, {p['im']!r})")
          + f", {p['var']!r})",
          [Param("var", "Variance totale", 1, min=POS), Param("re", "Moyenne (re)", 0), Param("im", "Moyenne (im)", 0)],
          output="z",
          help="Circulaire. Variance totale E|z − μ|² : la moitié sur chaque partie, réelle et imaginaire."),
    Block("modulus", "Module constant", SOURCES, _modulus_code,
          [Param("radius", "Module A", 1, min=POS),
           Param("phase", "Phase", "uniform", "choice",
                 choices=[("uniform", "uniforme"), ("psk", "M phases")]),
           Param("m", "M", 4, "int", 2, 1024)],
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

    Block("vector", "Vecteur gaussien", VECTORS, _vector_code,
          [Param("kind", "Type", "complex", "choice", choices=[("real", "réel"), ("complex", "complexe")]),
           Param("corr", "Covariance", "iid", "choice",
                 choices=[("iid", "aucune"), ("matrix", "matrice")]),
           Param("n", "dim", 8, "int", 1, 256), Param("var", "Variance", 1, min=POS),
           Param("cov", "Matrice", {"rows": [["1", "0.5"], ["0.5", "1"]]}, "matrix"),
           Param("mean", "Moyenne : un nombre, ou un par élément", "0", "text")],
          output="x", help="Plusieurs gaussiennes sur un seul fil : indépendantes, ou corrélées par une matrice."),
    Block("component", "Élément i", VECTORS, lambda i, p: f"{i[0]}[{p['i'] - 1}]",
          [Param("i", "i", 1, "int", 1)], inputs=[("x", VEC)], output="x_i",
          help="Extrait une valeur du vecteur (la première porte le numéro 1)."),
    Block("reduce", "Résumer le vecteur", VECTORS, _reduce_code,
          [Param("agg", "Garder", "max", "choice", choices=AGG), Param("k", "k", 2, "int", 1)],
          inputs=[("x", VEC)], help="Combine tous les éléments en une seule valeur."),

    Block("max", "Maximum", COMBINE, _call("maximum"), variadic=True, inputs=[("entrées", REAL)],
          help="La plus grande des entrées branchées."),
    Block("min", "Minimum", COMBINE, _call("minimum"), variadic=True, inputs=[("entrées", REAL)],
          help="La plus petite des entrées branchées."),
    Block("kth", "k-ième élément", COMBINE,
          lambda i, p: f"kth_{p['side']}({p['k']}, {', '.join(i)})",
          [Param("k", "Rang", 2, "int", 1),
           Param("side", "En partant du", "largest", "choice",
                 choices=[("largest", "plus grand"), ("smallest", "plus petit")])],
          variadic=True, inputs=[("entrées", REAL)], help="Le k-ième élément parmi les entrées branchées."),
    Block("add", "Somme", COMBINE, _call("total"), variadic=True, inputs=[("entrées", ANY)],
          help="La somme des entrées branchées."),
    Block("mul", "Produit", COMBINE, _call("product"), variadic=True, inputs=[("entrées", ANY)],
          help="Le produit des entrées branchées."),
    Block("sub", "Différence", COMBINE, _infix("-"), inputs=[("A", ANY), ("B", ANY)], output="A − B",
          help="Retire B de A."),
    Block("div", "Quotient", COMBINE, _infix("/"), inputs=[("A", ANY), ("B", ANY)], output="A ÷ B",
          help="Divise A par B."),

    Block("repeat", "Répéter n fois", TRANSFORM, _repeat_code,
          [Param("n", "Tirages", 4, "int", 1, 100000), Param("agg", "Garder", "sum", "choice", choices=AGG),
           Param("k", "k", 3, "int", 1)], inputs=[("X", ANY)],
          help="Fait n nouveaux tirages indépendants de X, puis les résume."),
    Block("affine", "a·X + b", TRANSFORM, lambda i, p: f"{i[0]} * {p['a']!r} + {p['b']!r}",
          [Param("a", "a", 1), Param("b", "b", 0)], inputs=[("X", ANY)],
          output="a·X + b", help="Change l'échelle et décale."),
    Block("apply", "Fonction", TRANSFORM, lambda i, p: f"{i[0]}.apply({p['f']!r})",
          [Param("f", "Fonction", "abs", "choice", choices=FUN)], inputs=[("X", ANY)],
          output="f(X)", help="Applique la fonction à chaque valeur."),
    Block("db", "Décibels", TRANSFORM, lambda i, p: f"{i[0]}.db({p['kind']!r})",
          [Param("kind", "X est une", "power", "choice", choices=[("power", "puissance"), ("amplitude", "amplitude")])],
          inputs=[("X", ANY)], output="dB", help="Puissance : 10·log₁₀(X). Amplitude : 20·log₁₀|X|."),
    Block("convert", "Saturation et quantification", TRANSFORM,
          lambda i, p: f"{i[0]}.convert({p['full']!r}{'' if p['mode'] == 'clip' else ', ' + repr(p['bits'])})",
          [Param("mode", "Effet", "both", "choice", choices=[("both", "saturer et quantifier"), ("clip", "saturer seulement")]),
           Param("full", "Pleine échelle A", 3, min=1e-6), Param("bits", "Bits", 3, "int", 1, 16)],
          inputs=[("X", ANY)],
          help="Comme un convertisseur analogique-numérique : bloque X entre −A et A, puis l'arrondit à 2^bits niveaux."),
    Block("fresh", "Nouveau tirage", TRANSFORM, lambda i, p: f"{i[0]}.fresh()", inputs=[("X", ANY)], output="X′",
          help="Copie indépendante de X : même loi, autre tirage."),

    Block("compare", "Comparer", LOGIC,
          lambda i, p: f"{i[0]}.eq({i[1]})" if p["op"] == "==" else f"{i[0]} {p['op']} {i[1]}",
          [Param("op", "Test", ">", "choice", choices=CMP), Param("value", "B =", 0)],
          inputs=[("A", REAL), ("B", REAL)], output="0 ou 1", fallback={1: "value"},
          help="Vaut 1 si le test est vrai, sinon 0. Sa moyenne est la probabilité. B : un fil, ou une valeur."),
    Block("where", "Si / sinon", LOGIC, _call("where"),
          inputs=[("si", "0 ou 1"), ("alors", ANY), ("sinon", ANY)],
          help="Prend « alors » quand « si » n'est pas nul, sinon « sinon »."),
    Block("given", "Sachant que", LOGIC, _call("given"),
          inputs=[("X", ANY), ("condition", "0 ou 1")], output="X | C",
          help="Loi de X sachant que la condition est vraie. C'est un nouveau tirage."),
    Block("mixture", "Mélange", LOGIC, lambda i, p: f"mixture({p['p']!r}, {i[0]}, {i[1]})",
          [Param("p", "Probabilité de A", 0.5, min=0, max=1)], inputs=[("A", ANY), ("B", ANY)],
          help="A avec la probabilité donnée, sinon B."),

    Block("threshold", "Seuil", DECISION, lambda i, p: f"threshold({i[0]}, {p['p']!r}, {p['side']!r})",
          [Param("side", "Régler", "above", "choice", choices=[("above", "P(X > s)"), ("below", "P(X < s)")]),
           Param("p", "à la valeur", 0.001, min=1e-9, max=1 - 1e-9)], inputs=[("X", REAL)], output="s",
          help="Calcule s d'après la loi de X. Branche ensuite s sur « Comparer »."),
    Block("detect", "Test de détection", DECISION, lambda i, p: f"detect({i[0]}, {i[1]}, pfa={p['pfa']!r})",
          [Param("pfa", "Fausse alarme Pfa", 0.001, min=1e-9, max=0.999)],
          inputs=[("H0 : bruit seul", REAL), ("H1 : avec signal", REAL)], output="0 ou 1",
          help="Règle le seuil sur H0 pour tenir la fausse alarme, puis donne la probabilité de détection."),

    Block("joint", "Deux variables ensemble", LINK, lambda i, p: f"dependence({i[0]}, {i[1]}, {p['measure']!r}, {p['part']!r}{_method(p)})",
          [Param("measure", "Mesure", "pearson", "choice", choices=[("pearson", "corrélation"), ("spearman", "corrélation des rangs"), ("explained", "part de Y expliquée par X")]),
           Param("part", "Regarder", "abs", "choice", choices=[("abs", "module"), ("real", "partie réelle"), ("imag", "partie imaginaire")]), METHOD],
          inputs=[("X", ANY), ("Y", ANY)], output="lien",
          help="X et Y sont-elles liées ? Le nuage montre comment l'une bouge avec l'autre."),
    Block("distance", "Écart entre lois", VERSUS, lambda i, p: f"law_distance({i[0]}, {i[1]}, {p['measure']!r}{_method(p)})",
          [Param("measure", "Mesure", "ks", "choice", choices=[("ks", "Kolmogorov"), ("tv", "variation totale"), ("w1", "Wasserstein"), ("kl", "Kullback-Leibler")]), METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="écart",
          help="À quel point les lois de A et de B diffèrent : 0 si elles sont identiques."),
    Block("roc", "Séparabilité (ROC)", VERSUS, lambda i, p: f"roc_area({i[0]}, {i[1]}{_method(p)})", [METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="aire",
          help="Peut-on distinguer B de A avec un seuil ? Aire de 0,5 : non. 1 ou 0 : toujours."),
    Block("qq", "Quantiles contre quantiles", VERSUS, lambda i, p: f"quantile_match({i[0]}, {i[1]}, {p['part']!r}{_method(p)})",
          [Param("part", "Comparer", "abs", "choice", choices=[("abs", "module"), ("real", "partie réelle"), ("imag", "partie imaginaire")]), METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="corrélation",
          help="Où les lois diffèrent : au centre, dans les queues, par l'échelle. Lois identiques : les points suivent la diagonale."),
    Block("likelihood", "Rapport de vraisemblance", VERSUS, lambda i, p: f"likely_first({i[0]}, {i[1]}, {_point(p)}, {p['prior']!r}{_method(p)})",
          [Param("x", "Valeur observée x", 1), Param("im", "Partie imaginaire", 0), Param("prior", "P(A) au départ", 0.5, min=1e-9, max=1 - 1e-9), METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="P(A | x)",
          help="Une valeur x est observée : vient-elle plutôt de A ou de B ?"),
    Block("power", "Test sur échantillons", VERSUS,
          lambda i, p: f"test_power({i[0]}, {i[1]}, {p['n']!r}, {p['alpha']!r}, {p['test']!r}, {p['goal']!r}{_method(p)})",
          [Param("test", "Test", "means", "choice", choices=[("means", "moyennes (Student)"), ("ranks", "rangs (Mann-Whitney)"), ("cdfs", "cumuls (Kolmogorov)")]),
           Param("n", "Mesures de chaque", 30, "int", 2, 2000), Param("alpha", "Fausse alerte", 0.05, min=1e-6, max=0.5),
           Param("goal", "Puissance voulue", 0.9, min=0.01, max=0.999), METHOD],
          inputs=[("A", ANY), ("B", ANY)], output="puissance",
          help="Avec n mesures de A et n de B, quelle chance de voir qu'elles diffèrent ?"),

    Block("input", "Entrée", EDGE, lambda i, p: TRIALS[p["trial"]][1],
          [Param("trial", "Loi d'essai", "normal", "choice", choices=[(k, label) for k, (label, _) in TRIALS.items()])], output="X",
          help="Une entrée du bloc composé. La loi d'essai ne sert qu'ici, pour voir le résultat pendant que tu construis."),
    Block("output", "Sortie", EDGE, lambda i, p: i[0], inputs=[("X", ANY)],
          help="Une sortie du bloc composé : son nom sera affiché sur le bloc."),
]}

# L'interface réunit toutes les sources en un seul bloc : ces lois sont ses choix.
LAWS = {
    "Continues": ["normal", "uniform", "exponential", "gamma", "beta", "lognormal", "student", "weibull", "rayleigh", "rice", "nakagami", "k_law"],
    "Complexes": ["complex_normal", "modulus"],
    "Discrètes": ["die", "bernoulli", "binomial", "poisson", "table", "constant"],
    "Vecteurs": ["vector"],
}


def _with_dim(block):
    """Toute source simple peut aussi donner un vecteur de tirages indépendants."""
    one = block.code
    if block.type != "lognormal":       # la sienne se place avant l'exponentielle
        block.code = lambda i, p: one(i, p) + _vec(p["dim"])
    block.params.append(Param("dim", "dim", 1, "int", 1, 256))


for _b in BLOCKS.values():
    if not _b.inputs and _b.type not in ("constant", "vector", "input"):
        _with_dim(_b)


def catalog():
    law = {t: family for family, types in LAWS.items() for t in types}
    return [{
        "type": b.type, "label": b.label, "group": b.group, "help": b.help, "law": law.get(b.type),
        "inputs": [{"name": n, "accepts": a} for n, a in b.inputs], "output": b.output, "fallback": b.fallback, "variadic": b.variadic,
        "params": [{"name": p.name, "label": p.label, "default": p.default, "kind": p.kind,
                    "min": p.min, "max": p.max, "choices": p.choices} for p in b.params],
    } for b in BLOCKS.values()]
