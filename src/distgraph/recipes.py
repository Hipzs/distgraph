"""Comment refaire un bloc de niveau plus élevé avec des blocs de base.

`build(projet, bloc)` rend un nouveau projet : le bloc et ce qui y entre, la construction équivalente en dessous, et un
Scope qui superpose les deux. `tests/test_recipes.py` vérifie que chaque construction redonne la même loi.
"""
from __future__ import annotations

import math
import re

from . import planning
from .blocks import BLOCKS
from .composite import PANELS, is_custom
from .graph import Graph
from .units import quantity

MOST = 6                # au-delà, on montre le principe avec moins de tirages
TRIAL = {"normal": "normal", "uniform": "uniform", "complex": "complex_normal", "event": "bernoulli"}

# Des calculs qu'aucun petit assemblage de blocs ne reproduit : on dit ce qu'ils font.
WORDS = {
    "regression": "Il cherche la droite (ou le plan) qui passe au plus près des données : celle qui rend la somme des écarts au carré la plus petite. Les écarts restants disent à combien près il faut croire la prévision.",
    "logistic": "Il cherche la courbe en S, de 0 à 100 %, qui rend les réponses du tableau les plus vraisemblables, puis lit la chance du nouveau cas sur cette courbe.",
    "naive_bayes": "Il part de la fréquence de chaque réponse, puis la multiplie par la chance de voir chaque indice avec cette réponse. Le total est ramené à 1 : c'est la formule de Bayes.",
    "groups": "Il devine des groupes, calcule la chance que chaque ligne vienne de chacun, corrige les groupes avec ces chances, et recommence jusqu'à ce que plus rien ne bouge (algorithme EM).",
    "bootstrap": "Il fabrique des milliers de faux tableaux en retirant des lignes du tien, avec remise, refait le calcul sur chacun, et regarde de combien le résultat bouge.",
    "quality": "Il partage les lignes en cinq groupes. Il apprend sur quatre, prédit le cinquième, et recommence pour chaque groupe. Il compare ensuite les prédictions aux vraies réponses.",
    "losses": "Il tire un nombre N, puis additionne N tirages du montant. Le nombre de blocs à additionner changerait à chaque tirage : aucun montage fixe ne peut le faire.",
    "queue": "Il suit les clients un par un : l'attente du suivant vaut l'attente du précédent, plus son service, moins le temps entre les deux arrivées, sans descendre sous 0. Il répète cela jusqu'à ce que la loi ne bouge plus.",
    "chain": "À chaque pas, il tire le nouvel état dans la ligne du tableau qui correspond à l'état présent, puis recommence.",
    "linked": "Il tire des gaussiennes corrélées, lit le rang de chacune, puis prend dans chaque loi la valeur de ce rang. Les lois ne changent pas : seul leur lien change.",
    "learned": "Il multiplie la loi de départ par la vraisemblance des mesures, puis ramène le total à 1 : c'est la formule de Bayes, appliquée à toute la courbe.",
    "precision": "Pour la moyenne, c'est l'écart-type d'une mesure divisé par √n, multiplié par le quantile de Student au niveau de confiance choisi : l'écart-type est estimé avec les mêmes mesures.",
    "zone": "Il calcule les moyennes, les écarts-types et la corrélation de X et de Y, puis agrandit l'ellipse jusqu'à ce qu'elle contienne la part voulue.",
    "check": "Il cherche le rang de chaque mesure dans la loi prévue. Si la prévision est juste, ces rangs sont répartis uniformément entre 0 et 1.",
    "interim": "Il calcule la chance de franchir le seuil à au moins un des regards, en tenant compte du fait que chaque regard réutilise les mesures d'avant.",
    "accelerated": "Il ajuste une loi de durée de vie à chaque niveau d'essai, trace une droite entre les niveaux, puis la prolonge jusqu'au niveau normal.",
    "likelihood": "Il lit la hauteur de la densité de A et de celle de B au point x, puis applique la formule de Bayes avec la probabilité de départ.",
    "power": "Il répète l'expérience : n mesures de A, n mesures de B, puis le test. La puissance est la part des fois où le test voit une différence.",
    "symbols": "Il applique la formule du taux d'erreur de la modulation pour chaque valeur du SNR, puis en fait la moyenne.",
    "uptime": "Il divise la durée moyenne de marche par la somme des durées moyennes de marche et de réparation, puis combine les machines comme des pièces indépendantes.",
}


class _Plan:
    """Pose des blocs sous l'original, une colonne par étape."""

    def __init__(self, data, node_id):
        self.data, self.graph = data, Graph(data)
        self.node = next(n for n in data["nodes"] if n["id"] == node_id)
        self.block, self.names = BLOCKS[self.node["type"]], set(self.graph.variables)
        self.nodes, self.edges, self.depth, self.rows, self.changed = [], [], {}, {}, {}
        self.count = max((int(n["id"][1:]) for n in data["nodes"] if re.fullmatch(r"n\d+", n["id"])), default=0)
        self.given = []

    def raw(self, name):
        p = next(p for p in self.block.params if p.name == name)
        return self.changed.get(name, self.node.get("params", {}).get(name, p.default))

    def val(self, name):
        p = next(p for p in self.block.params if p.name == name)
        x = p.read(self.raw(name), self.graph.variables)
        return x if isinstance(x, str) else int(x) if p.kind == "int" else float(x)

    def text(self, name):
        """Le réglage à recopier dans un autre : l'expression avec les variables quand il y en a une, sinon le nombre."""
        raw = self.raw(name)
        if isinstance(raw, str) and not quantity(raw) and self.names & set(re.findall(r"[^\W\d]\w*", raw)):
            return raw
        return self.val(name)

    def calc(self, model, **names):
        """« {a}*2 » avec les réglages : une expression si l'un d'eux contient une variable, sinon un nombre."""
        parts = {k: self.text(v) for k, v in names.items()}
        if any(isinstance(v, str) for v in parts.values()):
            return model.format(**{k: f"({v})" for k, v in parts.items()})
        from .variables import parse
        return float(parse(model.format(**{k: f"({v!r})" for k, v in parts.items()}), {}))

    def limit(self, name, most, least=1):
        """Baisse un réglage trop grand pour être dessiné ; l'original de la démonstration change aussi."""
        if not least <= self.val(name) <= most:
            self.changed[name] = min(most, max(least, self.val(name)))
        return self.val(name)

    def put(self, type, name, *inputs, **params):
        self.count += 1
        i, depth = f"n{self.count}", 1 + max((self.depth.get(s, -1) for port in inputs for s in (port if isinstance(port, list) else [port])), default=-1)
        self.depth[i] = depth
        self.nodes.append({"id": i, "type": type, "name": name, "params": params, "col": depth})
        for port, sources in enumerate(inputs):
            for s in sources if isinstance(sources, list) else [sources]:
                self.edges.append(_edge(s, i, port))
        return i

    def is_complex(self, *ids):
        """Une entrée libre, remplacée par une loi d'essai, est réelle."""
        given = {g["id"] for g in self.given}
        return any(i not in given and self.graph.variable(i).is_complex for i in ids)

    def input(self, port):
        """Ce qui est branché sur une entrée ; une entrée libre reçoit une loi d'essai."""
        port_name, accepts = self.block.inputs[port]
        found = [e["from"] + (f":{e['out']}" if e.get("out") else "") for e in self.data.get("edges", []) if e["to"] == self.node["id"] and e.get("port", 0) == port]
        if not found:
            law, params = ("bernoulli", {"p": 0.5}) if accepts == "0 ou 1" else ("exponential", {"mean": 1 + port}) if "durée" in port_name else ("normal", {"mu": port, "sigma": 1})
            for k in range(2 if self.block.variadic else 1):
                self.count += 1
                i = f"n{self.count}"
                self.given.append({"id": i, "type": law, "name": f"{port_name[:1].upper()}{port_name[1:]}" + (f" {k + 1}" if self.block.variadic else ""), "params": params})
                self.edges.append(_edge(i, self.node["id"], port))
                found.append(i)
        return found if self.block.variadic else found[0]


def _edge(source, to, port):
    i, _, out = source.partition(":")
    return {"from": i, "to": to, "port": port, **({"out": int(out)} if out else {})}


# --- une recette par bloc : elle rend (bloc final, phrase), et parfois ce qu'il faut comparer --------------------
MEAN = " Sa moyenne 𝔼 est le résultat du bloc."


def _summary(p, items, agg, k):
    n = len(items)
    if agg == "sum":
        return p.put("add", "Leur somme", items), "leur somme"
    if agg == "mean":
        return p.put("affine", "Divisée par n", p.put("add", "Leur somme", items), a=f"1/{n}", b=0), "leur somme, divisée par leur nombre"
    if agg in ("max", "min"):
        return p.put(agg, "Le plus grand" if agg == "max" else "Le plus petit", items), "le plus grand" if agg == "max" else "le plus petit"
    side = "largest" if agg in ("kth_largest", "sum_top") else "smallest"
    if agg.startswith("kth"):
        return p.put("kth", "Le k-ième", items, k=k, side=side), f"celui de rang {k}"
    kept = [p.put("kth", f"Gardé, rang {j}", items, k=j, side=side) for j in range(1, k + 1)]
    return p.put("add", "Somme des gardés", kept), f"les {k} qu'on garde, additionnés"


def _repeat(p):
    x, n = p.input(0), p.limit("n", MOST)
    if p.val("agg") not in ("sum", "mean", "max", "min"):
        p.limit("k", n)
    copies = [p.put("fresh", f"Tirage {j + 1}", x) for j in range(n)]
    end, how = _summary(p, copies, p.val("agg"), p.val("k"))
    return end, f"Un échantillon, c'est {n} copie{'s' * (n > 1)} indépendante{'s' * (n > 1)} de X, puis {how}."


def _logic(p):
    items, op = p.input(0), p.val("op")
    test, value, how = {"and": ("==", len(items), "autant de vraies que de conditions : « et »"), "or": (">=", 1, "au moins une vraie : « ou »"), "not": ("==", 0, "aucune vraie : « non »"),
                        "atleast": (">=", p.text("k"), "au moins k vraies")}[op]
    return p.put("compare", "Assez de vraies ?", p.put("add", "Combien sont vraies", items), op=test, value=value), f"Une condition vaut 1 ou 0 : leur somme compte celles qui sont vraies. On compare ensuite ce compte : {how}."


def _choose(p, c, a, b):
    other = p.put("affine", "Condition contraire (1 − C)", c, a=-1, b=1)
    return p.put("add", "L'un ou l'autre", [p.put("mul", "Gardé si vraie", [c, a]), p.put("mul", "Gardé si fausse", [other, b])])


def _where(p):
    return _choose(p, p.input(0), p.input(1), p.input(2)), "La condition vaut 1 ou 0. Multiplier par elle garde la première valeur ou l'efface ; multiplier par 1 − C fait l'inverse. La somme laisse la bonne."


def _mixture(p):
    a, b = p.input(0), p.input(1)
    return _choose(p, p.put("bernoulli", "On prend A ?", p=p.text("p")), a, b), "Un tirage oui ou non choisit la loi : A s'il vaut 1, B s'il vaut 0. C'est une « Valeur selon un événement »."


def _db(p):
    x = p.input(0)
    if p.val("kind") == "amplitude":
        return p.put("formula", "20·log₁₀", p.put("apply", "Module", x, f="abs"), formula="20*log10(A)"), "Le module de X, puis la formule 20·log₁₀."
    return p.put("formula", "10·log₁₀", x, formula="10*log10(A)"), "Une « Formule libre » suffit : 10·log₁₀(X)."


def _convert(p):
    x = p.input(0)
    if p.is_complex(x):
        raise ValueError("Pour une valeur complexe, le bloc convertit séparément la partie réelle et la partie imaginaire. Branche une valeur réelle pour voir la construction.")
    if p.val("mode") == "clip":
        top, y, what = p.calc("{a}", a="full"), x, "Au moins −A, puis au plus A : un maximum et un minimum bloquent la valeur entre les deux limites."
        low = p.calc("-{a}", a="full")
    else:
        width = p.calc("2*{a}/2^{b}", a="full", b="bits")
        y = p.put("affine", "Milieu de la tranche", p.put("apply", "Numéro de la tranche", p.put("affine", "Compté en tranches", x, a=p.calc("2^{b}/(2*{a})", a="full", b="bits"), b=0), f="floor"), a=width, b=p.calc("{a}/2^{b}", a="full", b="bits"))
        top, low = p.calc("{a}-{a}/2^{b}", a="full", b="bits"), p.calc("{a}/2^{b}-{a}", a="full", b="bits")
        what = "On compte X en tranches, on arrondit vers le bas, puis on revient au milieu de la tranche. Un maximum et un minimum bloquent ce qui dépasse."
    up = p.put("max", "Pas plus bas que la limite", [y, p.put("constant", "Limite basse", value=low)])
    return p.put("min", "Pas plus haut que la limite", [up, p.put("constant", "Limite haute", value=top)]), what


def _detect(p):
    h0, h1 = p.input(0), p.input(1)
    s = p.put("threshold", "Seuil réglé sur le bruit", h0, side="above", p=p.text("pfa"))
    return p.put("compare", "Signal au-dessus du seuil", h1, s, op=">"), "Le seuil est un quantile du bruit seul : il n'est dépassé que par la fausse alarme voulue. On compare ensuite le signal à ce seuil."


def _best_order(p):
    return p.put("threshold", "Quantile de la demande", p.input(0), side="above", p=p.calc("{o}/({u}+{o})", u="under", o="over")), "La meilleure quantité est un quantile de la demande : on accepte de manquer avec la probabilité « coût d'un reste ÷ (coût d'un manque + coût d'un reste) »."


def _shortfall(p):
    x, above = p.input(0), p.val("side") == "above"
    s = p.put("threshold", "Limite des pires cas", x, side="above" if above else "below", p=p.text("p"))
    bad = p.put("compare", "Est-ce un pire cas ?", x, s, op=">" if above else "<")
    return p.put("given", "X dans les pires cas", x, bad), "Un quantile donne la limite des pires cas, un événement dit si X la passe, et la loi conditionnelle ne garde que ces cas." + MEAN, "mean"


def _conditional(p):
    wired = {e.get("port", 0) for e in p.data.get("edges", []) if e["to"] == p.node["id"]}
    x, op = p.input(0), p.val("op")
    on = p.input(1) if 1 in wired else x
    high = {"high": p.text("high")} if op in ("in", "out") else {}
    test = p.put("compare", "Condition", on, *([p.input(2)] if 2 in wired else []), op=op, value=p.text("value"), **high)
    return p.put("given", "X sachant la condition", x, test), "Un événement pose la condition, et la loi conditionnelle ne garde que les cas où il est vrai. Les deux fils partent du même X : c'est le même tirage."


def _rare(p):
    a, linked = p.input(0), any(e["to"] == p.node["id"] and e.get("port") == 1 for e in p.data.get("edges", []))
    end = p.put("compare", "A dépasse B ?", a, p.input(1), op=">") if linked else p.put("compare", "A dépasse B ?", a, op=">", value=p.text("limit"))
    return end, "C'est l'événement « A > B »." + MEAN + " Le bloc d'origine guide en plus la simulation vers les cas rares, là où des tirages ordinaires n'en verraient aucun.", "mean"


def _return_level(p):
    return p.put("threshold", "Dépassé une fois sur T", p.input(0), side="above", p=p.calc("1/{t}", t="years")), "La crue du siècle est un quantile : la valeur dépassée avec la probabilité 1 ÷ 100 chaque année."


def _roc(p):
    a, b = p.input(0), p.input(1)
    if p.is_complex(a, b):
        raise ValueError("Pour des valeurs complexes, le bloc compare les deux lois dans tout le plan. Branche des valeurs réelles pour voir la construction.")
    return p.put("compare", "B dépasse A ?", p.put("fresh", "Un tirage de B, à part", b), a, op=">"), "L'aire sous la courbe ROC est la chance qu'un tirage de B dépasse un tirage indépendant de A." + MEAN, "mean"


def _path(p):
    x, n, memory = p.input(0), p.limit("n", 4, 2), p.val("kind") == "memory"
    y = None
    for j in range(n):
        step = p.put("fresh", f"Pas {j + 1}", x)
        if y is None:
            y = p.put("affine", "Position 1", step, a=1, b=p.calc("{k}*{s}", k="keep", s="start") if memory else p.text("start"))
        else:
            y = p.put("add", f"Position {j + 1}", [p.put("affine", f"Part gardée {j}", y, a=p.text("keep"), b=0) if memory else y, step])
    say = "Chaque position est la précédente" + (", réduite à la part gardée," if memory else "") + " plus un nouveau tirage du pas."
    return y, say + f" Montré jusqu'à la position {n}.", "last"


def _tolerance(p):
    x = p.input(0)
    return p.put("add", "Hors limites", [p.put("compare", "Trop petit ?", x, op="<", value=p.text("low")), p.put("compare", "Trop grand ?", x, op=">", value=p.text("high"))]), "Deux événements : X sous la limite basse, X au-dessus de la limite haute. Ils ne peuvent pas arriver ensemble, donc leur somme vaut 0 ou 1."


def _strength(p):
    r, s = p.input(0), p.input(1)
    return p.put("compare", "La marge est négative ?", p.put("sub", "Marge", r, s), op="<", value=0), "La marge est la résistance moins la charge. Il y a échec quand elle passe sous 0."


def _system(p):
    lives, kind = p.input(0), p.val("kind")
    if kind == "k":
        return p.put("kth", "La k-ième à durer", lives, k=p.text("k"), side="largest"), "Le système tient tant que k pièces marchent : sa durée de vie est la k-ième plus longue."
    return (p.put("min", "La première panne", lives), "En série, la première panne arrête tout : c'est le minimum des durées de vie.") if kind == "series" else \
        (p.put("max", "La dernière panne", lives), "En parallèle, il faut que tout soit en panne : c'est le maximum des durées de vie.")


def _signal(p, target):
    """Un écho d'une impulsion, bruit de puissance 1 : sa puissance."""
    noise = p.put("complex_normal", "Bruit", var=1)
    if target == "none":
        z = noise
    else:
        snr = p.calc("10^({s}/10)", s="snr")
        if target == "0":
            wave = p.put("modulus", "Écho stable", radius=p.calc("10^({s}/20)", s="snr"))
        elif target in "12":
            wave = p.put("complex_normal", "Écho qui scintille", var=snr)
        else:
            wave = p.put("mul", "Écho", [p.put("nakagami", "Amplitude qui scintille", shape=2, power=snr), p.put("modulus", "Phase au hasard", radius=1)])
        z = p.put("add", "Écho + bruit", [wave, noise])
    return p.put("apply", "Puissance reçue", z, f="abs2")


def _echo(p):
    p.limit("pulses", 1)
    return _signal(p, p.val("target")), "Un écho complexe, dont l'amplitude dépend de la cible, plus un bruit gaussien complexe ; puis le module carré. Pour plusieurs impulsions, on additionne les puissances."


def _cfar(p):
    p.limit("pulses", 1)
    p.changed["way"] = "ca"
    cell = p.put("exponential", "Puissance d'une case de bruit", mean=1)
    mean = p.put("repeat", "Moyenne des cases voisines", cell, n=p.text("cells"), agg="mean", k=1)
    s = p.put("affine", "Seuil", mean, a=p.calc("{n}*({f}^(-1/{n})-1)", n="cells", f="pfa"), b=0)
    return p.put("compare", "Détection", _signal(p, p.val("target")), s, op=">"), "Le bruit est estimé par la moyenne des cases voisines. Un facteur en fait le seuil, réglé pour tenir la fausse alarme, et on y compare l'écho." + MEAN, "mean"


def _project(p):
    tasks, ends = planning.parse(p.val("tasks")), {}
    if len(tasks) > 8:
        raise ValueError("Ce planning a plus de 8 tâches : la construction serait illisible. Garde les principales pour la voir.")
    cost, days = p.val("what") == "cost", {}
    for key, (name, low, mode, high, price, after) in tasks.items():
        days[key] = p.put("expert", name, low=low, mode=mode, high=high, kind="pert") if high > low else p.put("constant", name, value=low)
        if cost:
            ends[key] = p.put("affine", f"Coût : {name}", days[key], a=price, b=0)
        elif after:
            start = p.put("max", f"Début : {name}", [ends[a] for a in after]) if len(after) > 1 else ends[after[0]]
            ends[key] = p.put("add", f"Fin : {name}", [start, days[key]])
        else:
            ends[key] = days[key]
    if cost:
        return p.put("add", "Coût total", list(ends.values())), "Chaque tâche a sa durée incertaine, multipliée par son prix par jour ; puis tout s'additionne."
    last = [k for k in tasks if not any(k in t[5] for t in tasks.values())]
    end = p.put("max", "Fin du projet", [ends[k] for k in last]) if len(last) > 1 else ends[last[0]]
    return end, "Une tâche finit à son début plus sa durée. Elle commence quand la dernière de celles qu'elle attend est finie : c'est un maximum."


def _binomial(p):
    one = p.put("bernoulli", "Un essai", p=p.text("p"))
    return p.put("repeat", "Somme des essais", one, n=p.text("n"), agg="sum", k=1), "Compter les succès, c'est additionner n essais indépendants qui valent 1 (succès) ou 0."


def _lognormal(p):
    return p.put("apply", "Exponentielle", p.put("normal", "Le logarithme", mu=p.text("mu"), sigma=p.text("sigma")), f="exp"), "On tire une normale, puis on prend son exponentielle."


def _rayleigh(p):
    return p.put("apply", "Module", p.put("complex_normal", "Bruit complexe", var=p.text("power")), f="abs"), "C'est le module d'une gaussienne complexe : la longueur d'une flèche dont les deux parties sont normales."


def _rice(p):
    z = p.put("add", "Signal + bruit", [p.put("modulus", "Signal", radius=p.text("amplitude")), p.put("complex_normal", "Bruit", var=p.text("var"))])
    return p.put("apply", "Module", z, f="abs"), "Un signal d'amplitude fixe, plus un bruit gaussien complexe, puis le module de la somme."


RECIPES = {"repeat": _repeat, "logic": _logic, "where": _where, "mixture": _mixture, "db": _db, "convert": _convert, "detect": _detect, "best_order": _best_order, "shortfall": _shortfall, "rare": _rare, "conditional": _conditional,
           "return_level": _return_level, "roc": _roc, "path": _path, "tolerance": _tolerance, "strength": _strength, "system": _system, "echo": _echo, "cfar": _cfar, "project": _project,
           "binomial": _binomial, "lognormal": _lognormal, "rayleigh": _rayleigh, "rice": _rice}


def made(type):
    """Pour l'interface : "blocks" si le bloc se refait avec des blocs de base, une phrase si non, None pour une brique de base."""
    return "blocks" if type in RECIPES else WORDS.get(type)


def _upstream(data, node_id):
    keep, todo = {node_id}, [node_id]
    while todo:
        i = todo.pop()
        for e in data.get("edges", []):
            if e["to"] == i and e["from"] not in keep:
                keep.add(e["from"])
                todo.append(e["from"])
    return keep


def build(data, node_id):
    node = next((n for n in data["nodes"] if n["id"] == node_id), None)
    if node is None or node["type"] not in RECIPES:
        raise ValueError("Ce bloc n'a pas de construction en blocs de base.")
    keep = _upstream(data, node_id)
    data = {**data, "nodes": [_plain(n) for n in data["nodes"] if n["id"] in keep and n["type"] not in PANELS], "edges": [e for e in data.get("edges", []) if e["from"] in keep and e["to"] in keep]}
    p = _Plan(data, node_id)
    end, say, *rest = RECIPES[node["type"]](p)
    how = rest[0] if rest else "law"
    if any(p.changed.get(k) is not None for k in ("n", "k", "pulses")):
        say += " Ici, le bloc d'origine est réglé avec moins de tirages, pour que la construction reste lisible."
    front = [{**n, "params": {**n.get("params", {}), **p.changed}} if n["id"] == node_id else n for n in data["nodes"]]
    x0, y0 = node.get("x", 0), node.get("y", 0)
    front += [{**g, "x": x0 - 320, "y": y0 + 380 * k} for k, g in enumerate(p.given)]
    rows, base = {}, max(n.get("y", 0) for n in front) + 480
    for n in p.nodes:
        col = n.pop("col")
        n["x"], n["y"] = x0 + 310 * col, base + 380 * rows.setdefault(col, 0)
        rows[col] += 1
    nodes, edges = front + p.nodes, [*data["edges"], *p.edges]
    seen = node_id
    if how == "last":
        p.count += 1
        seen = f"n{p.count}"
        nodes.append({"id": seen, "type": "reduce", "name": "Dernière position du bloc", "x": x0 + 310, "y": y0, "params": {"agg": "element", "i": p.val("n"), "k": 1}})
        edges.append(_edge(node_id, seen, 0))
    if how != "mean":
        p.count += 1
        nodes.append({"id": f"n{p.count}", "type": "scope", "name": "Le bloc et sa construction", "x": x0 + 660, "y": y0, "params": {"view": "y"}})
        edges += [{**_edge(s, f"n{p.count}", 0), "slot": k} for k, s in enumerate((seen, end))]
    names = {}
    for n in nodes:         # deux blocs ne portent jamais le même nom
        base_name, k = n["name"], 2
        while n["name"] in names:
            n["name"], k = f"{base_name} {k}", k + 1
        names[n["name"]] = 1
    used = {n["type"] for n in nodes if is_custom(n)}
    return {"graph": {"nodes": nodes, "edges": edges, "variables": data.get("variables", []), **({"custom": data["custom"]} if used else {}), **({"matrices": data["matrices"]} if data.get("matrices") else {})},
            "original": seen, "end": end, "compare": "mean" if how == "mean" else "law", "say": say, "title": f"🧩 {BLOCKS[node['type']].label}"}


def _plain(n):
    """Une entrée de bloc composé devient sa loi d'essai : la démonstration s'ouvre hors du bloc."""
    return {**n, "type": TRIAL[n.get("params", {}).get("trial", "normal")], "params": {}} if n["type"] == "input" else {**n}
