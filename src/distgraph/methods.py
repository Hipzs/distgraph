"""« Comment c'est calculé » : la règle de calcul derrière chaque résultat exact (intégrale, Bayes, convolution…).

Chaque étape a un titre, une phrase et des lignes LaTeX. Rien n'est recalculé ici : on dit ce que le moteur a fait.
"""
from __future__ import annotations

import math
import re

import numpy as np

from .engine import NotExact, _is_event, _reaches
from .formulas import _chance_at, _equals, _interval, _over, _same_components, _signed, condition, describe, fixed_in, num, scaled, undo
from .laws import Continuous, Discrete

KNOWN = "Ici, cette intégrale donne une loi connue."
NUMERIC = "Cette intégrale n'a pas de forme simple connue du site : elle est calculée numériquement."


def step(title, text="", *lines):
    return {"title": title, "text": text, "lines": list(lines)}


class Digits:
    """Sans variable dans le projet, tout s'écrit en chiffres. Avec des variables, `literal.Letters` prend cette place."""

    def __init__(self, solver):
        self.read = fixed_in(solver)

    def _none(self, *_):
        return None
    param = size = result = threshold = alarm = undo = area = seen = mean = count = mass = rest = _none

    def sense(self, *_):
        return []
    extra = sense

    def moments(self, *_):
        return None, None
    gap = moments


def method(node, solver, ink=None):
    """Étapes du calcul d'un résultat exact ; liste vide pour une loi de départ ou une règle non décrite."""
    ink = ink or Digits(solver)
    try:
        if solver.iid(node):
            return method(node[0], solver, ink)
        law = solver.law(node)
        if node in solver.meshed:
            return _cells(node, solver)
        if node.op == "versus":
            return _likelihood(node)
        if node.dim or not isinstance(law, (Continuous, Discrete)):
            return []
        rule = RULES.get(node.op)
        return rule(node, law, solver, ink) if rule else []
    except NotExact:
        return []


def _cells(node, solver):
    n = len(solver.meshed[node])
    return [step("Retour aux tirages de départ", "Les entrées partagent un même tirage : on ne peut pas multiplier leurs probabilités. On repart donc "
                 + ("du tirage dont tout dépend." if n == 1 else f"des {n} tirages dont tout dépend, qui sont indépendants entre eux.")),
            step("Découpage en cases", "On découpe leurs valeurs possibles en petites cases, et on calcule le résultat dans chacune. Une case qui contient un saut est recoupée."),
            step("Addition", "On additionne les probabilités des cases où le résultat vaut y ou moins. Deux découpages de finesses différentes doivent s'accorder ; les probabilités sont justes à 0,002 près.")]


def _closed(law):
    return bool(law.normal or law.gamma or law.family or getattr(law, "rule", None))


def _linked(node):
    seen = set()
    for n in node.inputs:
        sources = _reaches(n, ())[0]
        if seen & sources:
            return True
        seen |= sources
    return False


def _between(a, b):
    return rf"\int_{{{num(a) if np.isfinite(a) else r'-\infty'}}}^{{{num(b) if np.isfinite(b) else r'+\infty'}}}"


def _letter(text, value):
    """« = k + 1 ≈ 12 » avec une lettre, « = 12 » sans."""
    return (f" = {text}" if text else "") + _equals(value)


def _area(region, law, f="f_X(x)"):
    """∫ sur chaque intervalle, et sa valeur avec Φ pour une loi normale."""
    region = [(max(a, law.lo), min(b, law.hi)) if not law.normal else (a, b) for a, b in region]
    parts = [(a, b) for a, b in region if a < b]
    out = " + ".join(rf"{_between(a, b)} {f} \, dx" for a, b in parts)
    if law.normal and len(parts) == 1:
        (a, b), (mu, s) = parts[0], law.normal
        phi = lambda v: rf"\Phi\left({_over(num(v) + (_signed(mu) if mu else ''), s)}\right)"
        if np.isfinite(a) or np.isfinite(b):
            out += " = " + (f"{phi(b)}-{phi(a)}" if np.isfinite(a) and np.isfinite(b) else f"1-{phi(a)}" if np.isfinite(a) else phi(b))
    return out


def _seen(c, rest):
    return [rf"P({c} \mid X=x) = {rest[0]}", *rest[1:]] if rest else []


# --- loi conditionnelle ------------------------------------------------------
def _given(node, law, solver, ink):
    x, cond = node.inputs
    c, long = condition(node, solver, ink.read)
    legend = [long] if long else []
    how, region, p = solver.how.get((x, cond), (None, None, None))
    chance = lambda value: "" if value is None else _equals(value)
    if cond.op == "eq" and solver._given_equal(x, cond) is not None:
        if isinstance(law, Discrete):
            return [step("Égalité", "La condition fixe la valeur : il n'y a plus de hasard.")]
        mu, var = ink.moments(node)
        end = (_letter(mu, law.mean), _letter(var, law.normal[1] ** 2)) if law.normal else ("", "")
        return [step("Densité conditionnelle", "X et l'écart D entre les deux côtés de l'égalité sont gaussiens ensemble. On divise la densité du couple par celle de D, en D = 0.",
                     rf"f(x \mid {c}) = \frac{{f_{{X,D}}(x,\, 0)}}{{f_D(0)}}", *legend),
                step("Moyenne et variance", "Le quotient est encore une loi normale.",
                     r"\mu = E[X] - \frac{\text{Cov}(X,D)}{\text{Var}(D)} \, E[D]" + end[0], r"\sigma^2 = \text{Var}(X) - \frac{\text{Cov}(X,D)^2}{\text{Var}(D)}" + end[1])]
    if how == "free":
        return [step("Indépendance", "La condition n'a aucun tirage en commun avec X : la formule de Bayes redonne la loi de départ.",
                     rf"P({c} \mid X=x) = P({c})", *legend)]
    if isinstance(law, Discrete):
        try:
            p = p if how == "tail" else float(sum(q for v, q in zip(solver.law(cond).values, solver.law(cond).probs) if v))
        except NotExact:
            p = None
        count = ink.count(node)
        mass, rest = (count.mass(), None) if count else (ink.mass(node), ink.rest(node))
        general, (body, notes) = rf"E[X \mid {c}] = \sum_x x \, P(X=x \mid {c})", ink.mean(node, law, c) or ("", [])
        mean = step("Moyenne", "", general, rf"E[X \mid {c}] = {body}" + _equals(law.mean), *notes) if body else step("Moyenne", "", general + _equals(law.mean))
        return [step("Probabilité de la condition", "On additionne sur toutes les valeurs de X : c'est la formule des probabilités totales.",
                     rf"P({c}) = \sum_x P({c} \mid X=x) \, P(X=x)" + ("" if mass else chance(p)), *([rf"P({c}) = {mass}" + chance(p)] if mass else []), *legend),
                step("Formule de Bayes", "On garde les valeurs possibles avec la condition, puis on divise pour que la somme fasse 1.",
                     rf"P(X=x \mid {c}) = \frac{{P({c} \mid X=x) \, P(X=x)}}{{P({c})}}", *_seen(c, rest)),
                *([step("Résultat", "Seules les valeurs gardées comptent encore.", ink.result(node))] if count and c != "C" else []), mean]
    mean, mass = [], ink.mass(node) if how != "region" else None
    spelled = [rf"P({c}) = {mass}" + chance(p)] if mass else []
    if not np.isnan(law.mean):
        general, (body, notes) = rf"E[X \mid {c}] = \int x \, f(x \mid {c}) \, dx", ink.mean(node, law, c) or ("", [])
        mean = [step("Moyenne", "", general, rf"E[X \mid {c}] = {body}" + _equals(law.mean), *notes) if body else step("Moyenne", "", general + _equals(law.mean))]
    if how in ("swap", "through"):
        s = solver.pivots.get((x, cond))
        name = solver.names.get(s)
        return [step("Formule de Bayes sur S", f"X et la condition dépendent du même tirage S{f' (« {name} »)' if name else ''} : on corrige d'abord la loi de S.",
                     rf"f_S(s \mid {c}) = \frac{{P({c} \mid S=s) \, f_S(s)}}{{P({c})}}", rf"P({c}) = \int P({c} \mid S=s) \, f_S(s) \, ds" + ("" if mass else chance(p)), *spelled, *legend),
                step("Probabilités totales", "On revient à X en intégrant sur toutes les valeurs de S.",
                     rf"P(X \le x \mid {c}) = \int P(X \le x \mid S=s) \, f_S(s \mid {c}) \, ds")] + mean
    if p is not None and p >= 1:
        return [step("Condition toujours vraie", "Elle n'écarte aucune valeur : la loi de X ne change pas.", rf"P({c}) = 1", *legend)]
    base = solver.law(x)
    bayes = rf"f(x \mid {c}) = \frac{{P({c} \mid X=x) \, f_X(x)}}{{P({c})}}"
    if how == "region":
        inside = _interval([(max(a, base.lo), min(b, base.hi)) for a, b in region if max(a, base.lo) < min(b, base.hi)], base)
        own = c.replace("X", "x") if re.search(r"(?<![A-Za-z])X(?![A-Za-z])", c) and not re.search(r"\\text\{(?! ou | et )", c) else inside
        area = ink.area(x, cond, region, "f_X(x)")
        return [step("Probabilité de la condition", "C'est l'aire sous la densité de X, là où la condition est vraie : une intégrale.", rf"P({c}) = {area or _area(region, base)}" + chance(p), *ink.sense(x, area), *legend),
                step("Formule de Bayes", "Quand X vaut x, la condition est vraie ou fausse à coup sûr : sa probabilité vaut 1 ou 0.", bayes,
                     rf"P({c} \mid X=x) = 1 \text{{ si }} {own} \text{{, 0 sinon}}"),
                step("Résultat", "On garde la densité de X à cet endroit, et on la divise par la probabilité de la condition : l'aire refait 1.", ink.result(node) or describe(node, solver)[0], *ink.extra(node))] + mean
    if how != "weight":
        return []
    seen = ink.seen(x, cond) or _chance_at(x, cond, solver)
    rest = None if seen else ink.rest(node)
    return [step("Probabilité de la condition", "On intègre sur toutes les valeurs de X : c'est la formule des probabilités totales.",
                 rf"P({c}) = \int P({c} \mid X=x) \, f_X(x) \, dx" + ("" if mass else chance(p)), *spelled, *legend),
            step("Formule de Bayes", "Chaque valeur de X compte plus ou moins, selon la chance qu'elle donne à la condition.", bayes,
                 *([rf"P({c} \mid X=x) = {seen}"] if seen else _seen(c, rest)))] + mean


# --- opérations --------------------------------------------------------------
def _by_cases(node, law, solver, ink):
    """Entrées liées : tout est calculé pour chaque valeur du tirage commun S."""
    s = solver._shared(node, {})
    name = solver.names.get(s)
    who = f"Les entrées dépendent du même tirage S{f' (« {name} »)' if name else ''} : elles ne sont pas indépendantes."
    known = solver.law(s)
    if isinstance(known, Continuous) and _is_event(node):
        region = solver._region(node, s)
        if region is not None:
            area = ink.area(s, node, region, "f_S(x)")
            return [step("Intégrale", who + " On intègre la densité de S là où l'événement est vrai.", "P = " + (area or _area(region, known, "f_S(x)")) + _equals(law.mean), *ink.sense(s, area))]
    one = "P(Z=z" if isinstance(law, Discrete) else r"P(Z \le z"
    return [step("Probabilités totales", who + " On calcule pour chaque valeur de S, puis on additionne.", rf"{one}) = \sum_s P(S=s) \, {one} \mid S=s)")]


def _arithmetic(node, law, solver, ink):
    line = scaled(node, ink.read)
    if isinstance(law, Discrete) and law.is_point:
        return []
    if line:
        x, a, b, text = line
        back, front = ink.undo(node, x) or undo(a, b)
        if isinstance(law, Discrete):
            return [step("Changement de variable", "Chaque valeur de X donne une seule valeur de Y : les probabilités ne changent pas.", rf"P(Y=y) = P\left(X={back}\right)")]
        return [step("Changement de variable", "On écrit la condition sur Y comme une condition sur X.", rf"F_Y(y) = P\left({text} \le y\right) = " + (rf"F_X\left({back}\right)" if a > 0 else rf"1-F_X\left({back}\right)")),
                step("Dérivée", "La densité est la dérivée de la répartition.", rf"f_Y(y) = {front}f_X\left({back}\right)")]
    laws, n, op = [], len(node.inputs), node.op
    linked = _linked(node)
    if not linked or isinstance(law, Continuous) and law.normal:
        laws = [solver.law(i) for i in node.inputs]
    if isinstance(law, Continuous) and law.normal and op in ("add", "sub") and all(isinstance(l, Continuous) and l.normal for l in laws):
        sign, (mu, var) = "+" if op == "add" else "-", ink.moments(node)
        if n > 2:
            both = r"\mu = \sum_i \mu_i" + _letter(mu, law.mean), r"\sigma^2 = \sum_i \sigma_i^2" + (r" + 2 \sum_{i<j} \text{Cov}(X_i, X_j)" if linked else "") + _letter(var, law.normal[1] ** 2)
        else:
            both = rf"\mu = \mu_X {sign} \mu_Y" + _letter(mu, law.mean), r"\sigma^2 = \sigma_X^2 + \sigma_Y^2" + (rf" {sign} 2 \, \text{{Cov}}(X,Y)" if linked else "") + _letter(var, law.normal[1] ** 2)
        if linked:
            return [step("Combinaison de lois normales", "Les entrées ont un tirage en commun : leur covariance compte. Le résultat reste une loi normale.", *both)]
        return [step("Convolution", "Les entrées sont indépendantes : on intègre sur tous les couples qui donnent z.", _convolution(op, n)),
                step("Résultat de l'intégrale", "Avec des lois normales, elle donne encore une loi normale.", *both)]
    if linked:
        return _by_cases(node, law, solver, ink)
    discrete = [isinstance(l, Discrete) for l in laws]
    if all(discrete):
        back = {"add": "Y=z-x", "sub": "Y=x-z", "mul": r"x \cdot Y=z", "div": r"x/Y=z"}[op]
        text = "Les entrées sont indépendantes : on additionne les probabilités de tous les couples qui donnent z."
        return [step("Convolution" if op in ("add", "sub") else "Probabilités totales", text + (" On ajoute les entrées une par une." if n > 2 else ""), rf"P(Z=z) = \sum_x P(X=x) \, P({back})")]
    if any(discrete):
        if n == 2 and discrete[0] and laws[0].is_point:          # c / X
            c = (ink.read(node.inputs[0]) or [num(laws[0].values[0])])[0]
            return [step("Changement de variable", "Y = c / X : on passe de X à Y, puis on dérive.", rf"f_Y(y) = f_X\left(\frac{{{c}}}{{y}}\right) \left|\frac{{d}}{{dy}} \frac{{{c}}}{{y}}\right|")]
        return [step("Probabilités totales", "Une entrée prend des valeurs séparées : on calcule pour chacune, puis on additionne.", r"P(Z \le z) = \sum_d P(D=d) \, P(Z \le z \mid D=d)")]
    title = {"add": "Convolution", "sub": "Convolution", "mul": "Intégrale du produit", "div": "Intégrale du quotient"}[op]
    return [step(title, "Les entrées sont indépendantes : on intègre sur tous les couples qui donnent z. " + (KNOWN if _closed(law) else NUMERIC), _convolution(op, n))]


def _convolution(op, n):
    if n > 2:
        return r"(f * g)(z) = \int f(x) \, g(z-x) \, dx \text{, une entrée après l'autre}"
    return r"f_Z(z) = \int " + {"add": r"f_X(x) \, f_Y(z-x) \, dx", "sub": r"f_X(x) \, f_Y(x-z) \, dx", "mul": r"\frac{1}{|x|} \, f_X(x) \, f_Y\left(\frac{z}{x}\right) dx", "div": r"|y| \, f_X(z y) \, f_Y(y) \, dy"}[op]


def _compare(node, law, solver, ink):
    if law.is_point:
        return []
    if _linked(node):
        a, b = (solver._linear(i) for i in node.inputs)
        if a and b and node.op != "eq":
            return [step("Loi de la différence", "A et B ont un tirage en commun, et leur différence D est une loi normale. L'intégrale de sa densité s'écrit avec Φ.",
                         r"P = \int_0^{+\infty} f_D(x) \, dx = \Phi\left(\frac{\mu_D}{\sigma_D}\right)" + _equals(law.mean), "D = A-B")]
        return _by_cases(node, law, solver, ink)
    laws = [solver.law(i) for i in node.inputs]
    if node.op == "eq" or all(isinstance(l, Discrete) for l in laws):
        return [step("Somme", "On additionne les probabilités de tous les cas où c'est vrai.")]
    rel = {"gt": ">", "ge": r"\ge"}[node.op]
    for i, l in enumerate(laws):
        if isinstance(l, Discrete) and l.is_point:
            c, name = float(l.values[0]), "BA"[i]
            region = [(-np.inf, c)] if i == 0 else [(c, np.inf)]
            area = ink.area(node.inputs[1 - i], node, region, f"f_{name}(x)")
            return [step("Intégrale", f"C'est l'aire sous la densité de {name}, du bon côté du seuil.", "P = " + (area or _area(region, laws[1 - i], f"f_{name}(x)")) + _equals(law.mean), *ink.sense(node.inputs[1 - i], area))]
    if all(isinstance(l, Continuous) and l.normal for l in laws):
        (ma, sa), (mb, sb), (mu, var) = laws[0].normal, laws[1].normal, ink.gap(*node.inputs)
        return [step("Loi de la différence", "A et B sont indépendantes et normales : leur différence D l'est aussi.", "D = A-B", r"\mu_D = \mu_A-\mu_B" + _letter(mu, ma - mb), r"\sigma_D^2 = \sigma_A^2+\sigma_B^2" + _letter(var, sa ** 2 + sb ** 2)),
                step("Intégrale", "C'est l'aire sous la densité de D, au-dessus de 0.", r"P = \int_0^{+\infty} f_D(x) \, dx = \Phi\left(\frac{\mu_D}{\sigma_D}\right)" + _equals(law.mean))]
    if any(isinstance(l, Discrete) for l in laws):
        return [step("Probabilités totales", "Une entrée prend des valeurs séparées : on calcule pour chacune, puis on additionne.")]
    return [step("Probabilités totales", "Pour chaque valeur x de B, on prend la chance que A la dépasse, puis on intègre.", rf"P(A {rel} B) = \int P(A {rel} x) \, f_B(x) \, dx" + _equals(law.mean))]


def _order(node, law, solver, ink):
    if isinstance(law, Discrete) and law.is_point:
        return []
    if getattr(law, "pair", None):
        (_, _), (va, vb, c), most = law.pair
        sign = r"\le" if most else r"\ge"
        if abs(c) >= (1 - 1e-12) * math.sqrt(va * vb):
            return [step("Un seul tirage", "Les deux entrées viennent du même tirage : l'une se déduit de l'autre. On cherche pour quelles valeurs de ce tirage le résultat reste sous x.", r"F(x) = P(A \le x \text{ %s } B \le x)" % ("et" if most else "ou"))]
        return [step("Deux lois normales liées", f"Les deux entrées partagent un tirage. Soit A vaut x et B est plus {'petit' if most else 'grand'}, soit c'est l'inverse : on additionne les deux cas.",
                     rf"f(x) = f_A(x) \, P(B {sign} x \mid A = x) + f_B(x) \, P(A {sign} x \mid B = x)")]
    if _linked(node):
        return _by_cases(node, law, solver, ink)
    n, k = len(node.inputs), node.params["k"]
    if _is_event(node) and k in (1, n):
        return [step("Événements indépendants", "Toutes vraies : on multiplie les probabilités." if k == n else "Au moins une vraie : c'est le contraire de « aucune ».",
                     (r"P = \prod_i P(C_i)" if k == n else r"P = 1 - \prod_i \left(1-P(C_i)\right)") + _equals(law.mean), r"C_i \text{ : la condition de l'entrée } i")]
    return [_extreme(n, k, "F_i", law, n)]


def _extreme(n, k, f, law, count):
    each = rf"\prod_i {f}(x)" if f == "F_i" else rf"{f}(x)^{{{count}}}"
    none = rf"1-\prod_i \left(1-{f}(x)\right)" if f == "F_i" else rf"1-\left(1-{f}(x)\right)^{{{count}}}"
    tail = [r"f(x) = \frac{d}{dx} F(x)"] if isinstance(law, Continuous) else []
    if k == 1:
        return step("Tirages indépendants", "Le plus grand est sous x si tous le sont : on multiplie les répartitions.", f"F(x) = {each}", *tail)
    if k == n:
        return step("Tirages indépendants", "Le plus petit dépasse x si tous le dépassent : on multiplie, puis on prend le contraire.", f"F(x) = {none}", *tail)
    return step("Loi binomiale", f"On compte les tirages sous x : il en faut au moins {n - k + 1} sur {n}.", *tail)


def _repeat(node, law, solver, ink):
    if node.op == "reduce" and not _same_components(node.inputs[0], solver):
        return []
    x, p = (node.inputs[0][0], {"n": node.inputs[0].dim, **node.params}) if node.op == "reduce" else (node.inputs[0], node.params)
    n, agg = p["n"], p["agg"]
    if n == 1 or isinstance(law, Discrete) and law.is_point:
        return []
    count = ink.size(node) or n
    if agg.startswith("kth"):
        return [_extreme(n, p["k"] if agg == "kth_largest" else n - p["k"] + 1, "F_X", law, count)]
    if agg not in ("sum", "mean") or node.op == "reduce" and not solver.iid(node.inputs[0]):
        return []
    one = solver.law(x)
    out = [step("Convolution", f"Les {n} tirages sont indépendants : on les ajoute un par un." + ("" if isinstance(law, Discrete) else " " + (KNOWN if _closed(law) else NUMERIC)),
                r"P(S=s) = \sum_x P(X=x) \, P(S'=s-x)" if isinstance(law, Discrete) else r"f_S(s) = \int f_X(x) \, f_{S'}(s-x) \, dx", r"S' \text{ : la somme des tirages précédents}")]
    if agg == "mean":
        out.append(step("Division", f"La moyenne est cette somme divisée par {n} : un changement de variable.", rf"M = \frac{{S}}{{{count}}}"))
    if isinstance(law, Continuous) and law.normal and one.normal:
        mu, var = ink.moments(node)
        out.append(step("Résultat de l'intégrale", "", rf"\mu = {f'{count} ' if agg == 'sum' else ''}\mu_X" + _letter(mu, law.mean), (rf"\sigma^2 = {count} \, \sigma_X^2" if agg == "sum" else rf"\sigma^2 = \frac{{\sigma_X^2}}{{{count}}}") + _letter(var, law.normal[1] ** 2)))
    return out


def _apply(node, law, solver, ink):
    if isinstance(law, Discrete):
        return [] if law.is_point else [step("Changement de variable", "On additionne les probabilités de toutes les valeurs de X qui donnent y.")]
    f, x = node.params["f"], node.inputs[0]
    if x.is_complex:
        line = {"abs": r"f_R(r) = \int_0^{2\pi} f_Z\left(r e^{i\theta}\right) r \, d\theta", "abs2": r"f_Y(y) = \frac{1}{2} \int_0^{2\pi} f_Z\left(\sqrt{y} \, e^{i\theta}\right) d\theta",
                "phase": r"f(\theta) = \int_0^{+\infty} f_Z\left(r e^{i\theta}\right) r \, dr", "real": r"f(x) = \int f_Z(x+iy) \, dy", "imag": r"f(y) = \int f_Z(x+iy) \, dx"}.get(f)
        if not line:
            return []
        return [step("Densité marginale", "On intègre la densité de Z sur l'autre partie.", line) if f in ("real", "imag") else
                step("Intégrale en coordonnées polaires", "On intègre la densité de Z sur " + ("tous les modules." if f == "phase" else "tout le cercle de même module."), line)]
    line = {"square": r"F_Y(y) = P\left(-\sqrt{y} \le X \le \sqrt{y}\right)", "abs2": r"F_Y(y) = P\left(-\sqrt{y} \le X \le \sqrt{y}\right)", "abs": r"F_Y(y) = P(-y \le X \le y)", "exp": r"F_Y(y) = P(X \le \ln y)",
            "log": r"F_Y(y) = P\left(X \le e^y\right)", "sqrt": r"F_Y(y) = P\left(X \le y^2\right)", "db": r"F_Y(y) = P\left(X \le 10^{y/10}\right)", "db20": r"F_Y(y) = P\left(|X| \le 10^{y/20}\right)"}.get(f)
    return [step("Changement de variable", "On écrit la condition sur Y comme une condition sur X.", line), step("Dérivée", "La densité est la dérivée de la répartition.", r"f_Y(y) = \frac{d}{dy} F_Y(y)")] if line else []


def _choice(node, law, solver, ink):
    if _linked(node) or isinstance(law, Discrete) and law.is_point:
        return [] if isinstance(law, Discrete) and law.is_point else _by_cases(node, law, solver, ink)
    c = solver.law(node.inputs[0])
    p = float(c.probs[c.values != 0].sum()) if isinstance(c, Discrete) else 1.0
    return [step("Probabilités totales", "Deux cas : la condition est vraie, ou elle est fausse. Chacun compte selon sa probabilité.",
                 r"P(Y \le y) = P(C) \, P(A \le y) + \left(1-P(C)\right) P(B \le y)", "P(C) = " + num(p), r"C \text{ : la condition},\; A \text{ : si vraie},\; B \text{ : si fausse}")]


def _threshold(node, law, solver, ink):
    p, above = ink.param(node) or num(node.params["p"]), node.params["side"] == "above"
    if isinstance(solver.law(node.inputs[0]), Discrete):
        return [step("Quantile", "On additionne les probabilités jusqu'à atteindre celle demandée.")]
    return [step("Intégrale à inverser", "On cherche le seuil s qui laisse la bonne aire sous la densité.", (r"\int_s^{+\infty} f_X(x) \, dx" if above else r"\int_{-\infty}^s f_X(x) \, dx") + f" = {p}", "s" + _letter(ink.threshold(node), law.mean))]


def _detect(node, law, solver, ink):
    if any(isinstance(solver.law(i), Discrete) for i in node.inputs):
        return []
    s = float(solver.law(node.inputs[0]).quantile(1 - node.params["pfa"]))
    return [step("Seuil", "Sans cible, on cherche le seuil s qui laisse la probabilité de fausse alarme demandée.", rf"\int_s^{{+\infty}} f_0(x) \, dx = {ink.param(node) or num(node.params['pfa'])}", "s" + _letter(ink.alarm(node), s)),
            step("Probabilité de détection", "Avec une cible, on prend l'aire au-dessus du même seuil.", r"P_D = \int_s^{+\infty} f_1(x) \, dx" + _equals(law.mean))]


def _compound(node, law, solver, ink):
    return [step("Probabilités totales", "On calcule la somme pour chaque nombre de termes, puis on additionne.", r"P(S \le s) = \sum_n P(N=n) \, P(S \le s \mid N=n)")]


def _likelihood(node):
    if node.params["kind"] != "likelihood":
        return []
    return [step("Formule de Bayes", "On compare la chance d'observer x avec A et avec B, en tenant compte de la probabilité de départ p.",
                 r"P(A \mid x) = \frac{p \, f_A(x)}{p \, f_A(x) + (1-p) \, f_B(x)}")]


RULES = {"given": _given, **dict.fromkeys(("add", "sub", "mul", "div"), _arithmetic), **dict.fromkeys(("gt", "ge", "eq"), _compare), "kth": _order, "repeat": _repeat, "reduce": _repeat,
         "apply": _apply, "where": _choice, "threshold": _threshold, "detect": _detect, "compound": _compound}
