"""Chaque réponse est recalculée ici sans distgraph (énumération, scipy, intégration), puis comparée au montage proposé."""
from itertools import product
from math import exp, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

from distgraph.blocks import BLOCKS
from distgraph.examples import _graph
from distgraph.blocks import EDGE
from distgraph.exercises import EXERCISES, LAWS, LEVELS
from distgraph.graph import Graph

N, two, three = stats.norm.cdf, list(product(range(1, 7), repeat=2)), list(product(range(1, 7), repeat=3))
share = lambda draws, ok: sum(map(ok, draws)) / len(draws)
cylinder = np.random.default_rng(1).normal([5, 10], [.2, .5], (4_000_000, 2))
OUTSIDE = {
    "premiers-pas": 4 / 6, "cinq-ou-six": 2 / 6, "trois-des": share(three, lambda d: sum(d) > 14), "produit": np.mean([a * b for a, b in two]), "au-moins-un-six": share(two, lambda d: 6 in d),
    "pieces": stats.binom.sf(8, 12, .5), "tailles": stats.norm.sf(185, 175, 7), "ecart-des": share(two, lambda d: d[0] - d[1] >= 3), "appels": stats.poisson.pmf(0, 4),
    "trajet": integrate.quad(lambda m: exp(-(20 - m) / 6) / 5, 5, 10)[0], "fahrenheit": 1.8 * 3, "taxi": integrate.quad(lambda k: np.interp(k, [0, 10, 30], [3, 23, 43]) / 30, 0, 30, points=[10])[0],
    "sachant": np.mean([a + b for a, b in two if a + b > 8]),  "bus-en-retard": stats.uniform(0, 15).expect(lb=10, ub=15, conditional=True),
    "fournisseurs": .7 * N(-3) + .3 * N(-5 / 8), "franchise": integrate.quad(lambda x: (x - 500) * exp(-x / 1000) / 1000, 500, 40_000)[0], "energie": 2 * stats.norm.sf(sqrt(10) / 2),
    "deux-signaux": integrate.quad(lambda y: exp(-11 * y), 0, np.inf)[0], "deuxieme-panne": integrate.quad(lambda x: exp(-3 * x), 0, np.inf)[0],
    "cylindre": (np.pi * cylinder[:, 0] ** 2 * cylinder[:, 1]).std(),
}


def _outside_more():
    """Les autres chapitres. Les tirages servent là où il n'y a ni formule ni intégrale simple."""
    r, norm, ex = np.random.default_rng(2), stats.norm, stats.expon
    q = lambda f, a, b: integrate.quad(f, a, b)[0]
    low = lambda x: max(0, 1 - x / 20) ** 2 * min(1, (20 - x) / 15) ** 2
    span = 1 - 10 * q(lambda x: norm.pdf(x) * (N(x + 4) - N(x)) ** 9, -10, 10)
    grid = np.linspace(100, 130, 300_001)
    cost = .95 * 20 * norm.sf(grid, 100, 10) + .05 * 300 * norm.cdf(grid, 130, 15)
    a, b = .3 * norm.pdf(12, 10, 3), .7 * norm.pdf(12, 15, 4)
    limit, shift = stats.t.ppf(.975, 78), 5 / (10 * sqrt(2 / 40))
    looks = np.cumsum(r.normal(size=(2_000_000, 4)), 1) / np.sqrt(np.arange(1, 5))
    x = np.linspace(0, 20, 200_001)
    rain = np.linalg.matrix_power([[.7, .3], [.2, .8]], 3)[0, 1]
    pert = lambda lo, mid, hi: lo + (hi - lo) * r.beta(1 + 4 * (mid - lo) / (hi - lo), 1 + 4 * (hi - mid) / (hi - lo), 4_000_000)
    up = 400 / 420
    data = {100: (800, 1100, 1500), 125: (300, 420, 600), 150: (120, 190, 260)}
    heat = np.array([1 / (8.617333e-5 * (t + 273.15)) for t, v in data.items() for _ in v])
    hours = np.log([h for v in data.values() for h in v])
    middle = heat.mean()

    def unlikely(p):
        z = (hours - p[0] - p[1] * (heat - middle)) * exp(p[2])
        return -(p[2] + z - np.exp(z)).sum()
    fit = optimize.minimize(unlikely, [6, .7, 1], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 9000}).x
    life = exp(fit[0] + fit[1] * (1 / (8.617333e-5 * 323.15) - middle)) * special.gamma(1 + exp(-fit[2]))
    snr, tail = 10 ** 1.6, lambda v: norm.sf(v)
    p16 = 1.5 * tail(sqrt(3 * snr / 15))
    return {
        "trois-pieces": share(list(product((0, 1), repeat=3)), lambda c: sum(c) == 2), "deux-des-sachant": np.mean([a + b >= 10 for a, b in two if a >= 5]), "rapport-sans-moyenne": optimize.brentq(lambda v: 1 / (1 + v) - .25, 0, 99),
        "plus-grand-de": np.mean([max(d) for d in three]), "troisieme-de": stats.binom.sf(2, 5, 1 / 3), "bouteilles": norm.cdf(497, 500, 2), "premiere-panne": q(lambda t: exp(-t * (1 / 1000 + 1 / 2000 + 1 / 3000)), 0, np.inf),
        "trois-meilleures": 45 - q(low, 0, 20), "etendue": span, "de-et-total": np.corrcoef([a for a, _ in two], [a + b for a, b in two])[0, 1], "deux-placements": sqrt(40 ** 2 + 30 ** 2 + 2 * .5 * 40 * 30),
        "deux-crues": stats.multivariate_normal([0, 0], [[1, .5], [.5, 1]]).cdf([norm.ppf(exp(-2))] * 2), "cube": 3 / sqrt(15),
        "dix-pour-cent": norm.isf(.1, 175, 7), "boulanger": norm.ppf(.6, 200, 30), "fausse-alarme": norm.sf(norm.isf(.01, 0, 2), 5, 2), "depistage": grid[cost.argmin()],
        "aire-roc": q(lambda v: norm.pdf(v, 10, 3) * norm.sf(v, 15, 4), -30, 50), "quelle-machine": a / (a + b), "assez-de-mesures": stats.nct.sf(limit, 78, shift) + stats.nct.cdf(-limit, 78, shift),
        "regarder-trop-tot": (np.abs(looks) > norm.isf(.025)).any(1).mean(), "ecart-max": np.abs(ex.cdf(x, scale=2) - ex.cdf(x, scale=3)).max(), "droite-des-quantiles": q(lambda u: norm.ppf(u) * u, 0, 1) * sqrt(12),
        "trois-sur-quatre": stats.beta(4, 2).mean(), "sondage-precis": stats.t.ppf(.975, 99) * 15 / 10, "ou-est-il": np.pi * 6 * stats.chi2.ppf(.9, 2), "bon-previsionniste": np.mean([abs(v - 50) < 10 * norm.isf(.1) for v in (41, 66, 52, 30, 58, 71, 47, 49)]),
        "temperature-suit": sqrt(sum(4 * .36 ** k for k in range(40))), "pluie-dans-trois-jours": rain, "guichet": .7 / (1 / 7 - 1 / 10),
        "rebut": norm.cdf(-2.5) + norm.sf(2), "cable": norm.sf(150 / 50), "quatre-pompes": q(lambda t: stats.binom.sf(1, 4, exp(-t)), 0, 60) * 1000, "deux-sur-trois": stats.binom.cdf(1, 3, up),
        "sinistres": 200 * sqrt(5 + 5), "pires-annees": q(lambda v: v * exp(-v / 100) / 100, 100 * np.log(10), 9000) / .1, "chantier": (pert(2, 3, 7) + np.maximum(pert(4, 6, 11), pert(3, 5, 13))).mean(), "four": life,
        "un-sur-cent-millions": q(lambda v: exp(-v / 2) * norm.pdf(v, 40, 3), 0, 90), "crue-cinquante-ans": stats.gumbel_r.isf(1 / 50, 100, 20),
        "en-decibels": 10 / np.log(10) * sqrt(special.polygamma(1, 1)), "micro-sature": sqrt(q(lambda v: min(v * v, 2.25) * norm.pdf(v), -12, 12)), "cible-qui-scintille": exp(-9.210340372 / (1 + 10 ** 1.3)),
        "seuil-qui-s-adapte": q(lambda g: exp(-(1e-4 ** (-1 / 24) - 1) * g / (1 + 10 ** 1.8)) * stats.gamma.pdf(g, 24), 0, 200), "symboles-faux": 1 - (1 - p16) ** 2,
    }


OUTSIDE |= _outside_more()


def _outside_learning():
    """Les réponses des exercices d'apprentissage, sans learning.py."""
    from scipy import optimize
    from distgraph.blocks import HOMES
    from distgraph.exercises import FRUITS, PUPILS
    rows = lambda t: [[c.strip() for c in line.split(";")] for line in t.split("\n")[1:]]
    area, price = np.array([[float(r[0]), float(r[2])] for r in rows(HOMES)]).T
    hours, sign = np.array([[float(h), 1 if v == "oui" else -1] for h, v in rows(PUPILS)]).T
    a, b = optimize.minimize(lambda c: np.logaddexp(0, -sign * (c[0] + c[1] * hours)).sum(), [0, 0], tol=1e-12).x
    apple, orange = ([float(w) for w, k in rows(FRUITS) if k == kind] for kind in ("pomme", "orange"))
    score = lambda v: len(v) * stats.norm.pdf(170, np.mean(v), np.std(v, ddof=1))
    return {"prix-au-metre": np.polyval(np.polyfit(area, price, 1), 90), "reussir-l-examen": special.expit(a + 6 * b), "pomme-ou-orange": score(orange) / (score(orange) + score(apple)),
            "deux-guichets": 4 / 12, "prix-moyen-sur": price.std() / sqrt(14), "sans-tricher": 2 / 14}


OUTSIDE |= _outside_learning()
DRAWN = {"cylindre", "regarder-trop-tot", "chantier"}


@pytest.mark.parametrize("e", EXERCISES, ids=lambda e: e["id"])
def test_answer_and_solution(e):
    assert e["answer"] == pytest.approx(OUTSIDE[e["id"]], rel=3e-3 if e["id"] in DRAWN else 1e-3 if e["id"] in {"etendue", "deux-crues", "sondage-precis"} else 1e-4)
    out = Graph(e["graph"]).summaries()
    assert not [r for r in out.values() if "error" in r]
    assert out[e["select"]][e["read"]] == pytest.approx(e["answer"], rel=.015)


def test_the_set_is_ordered_and_complete():
    assert set(OUTSIDE) == {e["id"] for e in EXERCISES} and len(OUTSIDE) == len(EXERCISES)
    levels = [e["level"] for e in EXERCISES]
    assert levels == sorted(levels, key=list(LEVELS).index) and set(levels) == set(LEVELS)
    # Chaque bloc sert au moins une fois, sauf les lois (il en faut une, au choix) et l'intérieur des blocs composés.
    used = {n["type"] for e in EXERCISES for n in e["graph"]["nodes"]} | {"kth"}          # le jumeau de « Statistique d'un vecteur »
    assert {b.type for b in BLOCKS.values() if b.group not in (LAWS, EDGE) and not b.old} <= used


@pytest.mark.parametrize("e", EXERCISES, ids=lambda e: e["id"])
def test_statement_never_names_the_block(e):
    for n in e["graph"]["nodes"]:
        b = BLOCKS[n["type"]]
        if b.group != LAWS:
            assert b.label.lower() not in e["text"].lower()
    assert e["hint"].endswith(".") and e["why"].endswith(".") and e["text"].rstrip().endswith(("?", "."))


def test_traps_are_wrong_answers():
    for e in EXERCISES:
        for value, why in e["traps"]:
            assert abs(value - e["answer"]) > .008 * abs(e["answer"]) and " " in why


# --- défauts trouvés par la première vague (METHODE_TEST.md) ---

def _run(nodes, wires, block):
    return Graph(_graph([(i, t, i, 0, 0, p) for i, t, p in nodes], wires)).summaries()[block]


@pytest.mark.parametrize("kind, wires", [("logic", "a>o b>o"), ("where", "a>o:0 a>o:1 b>o:2"), ("given", "a>o:0 b>o:1")])
def test_a_die_is_not_an_event(kind, wires):
    assert "oui ou non" in _run([("a", "die", {}), ("b", "die", {}), ("o", kind, {})], wires, "o")["error"]


def test_the_gaussian_formula_is_only_for_gaussians():
    laws = lambda kind: _run([("a", kind, {}), ("b", "normal", {}), ("c", "compare", {})], "a>c:0 b>c:1", "c")["formula"][0]
    assert "Phi" in laws("normal") and "Phi" not in laws("exponential")


def test_a_test_reads_in_its_own_direction():
    r = _run([("a", "normal", {}), ("c", "compare", {"op": "<=", "value": 1})], "a>c", "c")
    assert r["formula"][0].startswith(r"P(A \le 1) = F_A(1)") and r"P(A \le B)" in r["expectation"]


def test_the_output_has_its_own_name():
    r = _run([("a", "normal", {}), ("f", "affine", {"a": 2, "b": 1})], "a>f", "f")
    assert r["formula"][0].startswith(r"Y = 2 X + 1 \sim") and r["expectation"].startswith("E[Y]")
    assert _run([("a", "exponential", {}), ("f", "affine", {"b": -3})], "a>f", "f")["formula"][0] == "Y = X - 3"


def test_a_ratio_without_mean_says_so():
    wild = _run([("a", "exponential", {}), ("b", "exponential", {}), ("q", "div", {})], "a>q:0 b>q:1", "q")
    assert wild["no_mean"] and wild["mean"] is None and wild["quantiles"][2][1] == pytest.approx(1, rel=.02)
    calm = _run([("a", "exponential", {}), ("b", "uniform", {"a": 1, "b": 2}), ("q", "div", {})], "a>q:0 b>q:1", "q")
    assert "no_mean" not in calm and calm["mean"] is not None


def test_zero_is_zero():
    assert _run([("a", "die", {}), ("b", "die", {}), ("d", "sub", {})], "a>d:0 b>d:1", "d")["mean"] == 0


def test_a_formula_is_written_as_on_paper():
    r = _run([("r", "constant", {"value": 2}), ("v", "formula", {"formula": "π*A²"})], "r>v:0", "v")
    assert r["mean"] == pytest.approx(4 * np.pi)


# --- vague 2 ---

@pytest.mark.parametrize("kind, params, law, x", [
    ("normal", {}, stats.norm(), 9), ("exponential", {"mean": 1}, stats.expon(), 60), ("gamma", {}, None, 80), ("weibull", {}, None, 45), ("rayleigh", {}, None, 7), ("student", {}, None, 1e4)])
def test_a_tiny_right_tail_is_exact(kind, params, law, x):
    r = _run([("a", kind, params), ("c", "compare", {"value": x})], "a>c", "c")
    assert r["exact"]
    if law:
        assert r["mean"] == pytest.approx(law.sf(x), rel=1e-6) and r["mean"] > 0


def test_a_tail_that_cannot_be_computed_is_not_called_zero():
    r = _run([("a", "uniform", {}), ("b", "normal", {}), ("s", "add", {}), ("c", "compare", {"value": 12})], "a>s b>s s>c", "c")
    assert not r["exact"] or r["mean"] > 0


def test_the_same_wire_on_both_sides():
    for op, p in ((">", 0), ("<", 0), (">=", 1), ("<=", 1), ("==", 1)):
        r = _run([("a", "normal", {}), ("c", "compare", {"op": op})], "a>c:0 a>c:1", "c")
        assert r["exact"] and r["mean"] == p


def test_a_wild_density_keeps_its_peak():
    r = _run([("a", "exponential", {}), ("b", "exponential", {}), ("q", "div", {})], "a>q:0 b>q:1", "q")
    assert max(r["plot"]["y"]) > .7 and 0 < r["plot"]["cut"] < .1       # la densité 1/(1+r)² vaut 1 en 0
    assert "cut" not in _run([("a", "exponential", {})], "", "a")["plot"]


def test_no_search_for_a_mean_that_does_not_exist():
    from distgraph.solve import solve
    g = _graph([("a", "exponential", "a", 0, 0, {}), ("b", "exponential", "b", 0, 0, {}), ("q", "div", "q", 0, 0, {})], "a>q:0 b>q:1")
    with pytest.raises(ValueError, match="pas de moyenne"):
        solve(Graph(g), "q", "a/mean", 2)


def test_the_derivation_says_which_letter_is_which():
    from distgraph.api import derive
    g = _graph([("a", "normal", "Un", 0, 0, {}), ("b", "normal", "Deux", 0, 0, {}), ("c", "compare", "c", 0, 0, {"op": "<"})], "a>c:0 b>c:1")
    assert derive({"graph": g, "node": "c"})["steps"][0]["text"] == "X est l'entrée B (« Deux »), Y est l'entrée A (« Un »)."


# --- vague 3 ---

RATIO = [("a", "exponential", {}), ("b", "exponential", {}), ("q", "div", {})]


@pytest.mark.parametrize("nodes, wires, last, mean, std", [
    (RATIO + [("c", "exponential", {}), ("s", "add", {})], "a>q:0 b>q:1 q>s c>s", "s", False, False),
    (RATIO + [("c", "exponential", {}), ("s", "max", {})], "a>q:0 b>q:1 q>s c>s", "s", False, False),
    (RATIO + [("c", "exponential", {}), ("s", "min", {})], "a>q:0 b>q:1 q>s c>s", "s", True, True),        # borné par l'exponentielle
    (RATIO + [("s", "mul", {})], "a>q:0 b>q:1 q>s b>s", "s", True, True),                                  # (A/B)·B = A
    (RATIO + [("s", "sub", {})], "a>q:0 b>q:1 q>s:0 q>s:1", "s", True, True),                              # X − X = 0
    ([("a", "exponential", {}), ("b", "exponential", {}), ("f", "formula", {"formula": "A/B + A"})], "a>f:0 b>f:1", "f", False, False),
    ([("a", "student", {"df": 1}), ("r", "repeat", {"agg": "mean", "n": 4})], "a>r", "r", False, False),
    ([("a", "exponential", {}), ("b", "gamma", {"shape": 2, "scale": 1}), ("q", "div", {})], "a>q:0 b>q:1", "q", True, False),
    ([("a", "exponential", {}), ("b", "gamma", {"shape": 3, "scale": 1}), ("q", "div", {})], "a>q:0 b>q:1", "q", True, True)])
def test_a_missing_mean_follows_the_wires(nodes, wires, last, mean, std):
    r = _run(nodes, wires, last)
    assert (r["mean"] is not None, r["std"] is not None) == (mean, std)


def test_a_possible_event_is_never_rounded_to_zero_or_one():
    p = lambda kind, value, op=">", **params: _run([("a", kind, params), ("c", "compare", {"op": op, "value": value})], "a>c", "c")
    assert p("poisson", 26, lam=3)["mean"] == pytest.approx(stats.poisson.sf(26, 3), rel=1e-6)
    assert p("poisson", 26, ">=", lam=3)["mean"] == pytest.approx(stats.poisson.sf(25, 3), rel=1e-6)
    assert p("binomial", 0, "<=", n=60, p=.5)["mean"] == pytest.approx(.5 ** 60, rel=1e-6)
    assert 0 < p("normal", 40)["mean"] < 1e-299 and len(p("normal", -9)["plot"]["x"]) == 2
    assert p("binomial", 10, n=10, p=.5)["mean"] == 0 and p("exponential", -1)["mean"] == 1         # vraiment impossible, vraiment sûr


def test_a_copula_says_the_correlation_it_gives():
    r = lambda kind: dict(_run([("a", kind, {}), ("b", kind, {}), ("l", "linked", {"rho": -.9})], "a>l b>l", "l")["report"][0]["stats"])["Corrélation obtenue"]
    assert r("normal") == -.9 and r("exponential") == pytest.approx(-.59, abs=.02)


def test_a_correlation_that_does_not_exist_is_refused():
    r = lambda df, **p: _run([("x", "student", {"df": df}), ("y", "formula", {"formula": "A^3"}), ("j", "joint", p)], "x>y x>j:0 y>j:1", "j")
    assert "variance infinie" in r(4)["error"] and "error" not in r(4, measure="spearman") and "error" not in r(8)
    y = _run([("x", "student", {"df": 4}), ("y", "formula", {"formula": "A^3"})], "x>y", "y")
    assert y["std"] is None and y["mean"] is not None


def test_simulated_quantiles_and_correlations_know_their_error():
    exact = _run(RATIO + [("t", "threshold", {"p": 1e-4})], "a>q:0 b>q:1 q>t", "t")
    assert exact["exact"] and exact["mean"] == pytest.approx(9999)
    q = _run([("a", "student", {"df": 1}), ("r", "repeat", {"agg": "sum_top", "k": 1, "n": 4}), ("t", "threshold", {"p": 1e-4})], "a>r r>t", "t")          # le plus grand de quatre
    assert not q["exact"] and 400 < q["stderr"] < 9000 and abs(q["mean"] - 12732) < 4 * q["stderr"]
    j = _run([("x", "normal", {}), ("y", "formula", {"formula": "A^3"}), ("j", "joint", {})], "x>y x>j:0 y>j:1", "j")["versus"]
    assert .0015 < j["stderr"] < .003 and j["explained"][0] > .999


# --- vague 4 ---

def _learn(prior, params, data, **p):
    return _run([("a", prior, params), ("l", "learned", {"data": data, **p})], "a>l", "l")


def test_bayes_far_from_the_first_idea():
    r = _learn("normal", {}, "100 ; 101 ; 99")
    assert r["mean"] == pytest.approx(75) and r["std"] == pytest.approx(.5)
    # Gamma et Poisson : après n mesures de somme s, une gamma (k + s, 1/(1/t + n)).
    r = _learn("gamma", {"shape": 2, "scale": .1}, "60 ; 61 ; 59", about="rate")
    assert r["mean"] == pytest.approx(182 / 13, rel=1e-3) and r["std"] == pytest.approx(sqrt(182) / 13, rel=5e-3)
    assert _learn("uniform", {}, "", about="share")["mean"] == pytest.approx(.5)


def test_quantile_correlation_is_the_true_one():
    r = lambda a, b: _run([("a", a, {}), ("b", b, {}), ("q", "qq", {})], "a>q:0 b>q:1", "q")
    assert r("normal", "uniform")["mean"] == pytest.approx(sqrt(3 / np.pi), rel=1e-6)
    assert r("exponential", "uniform")["mean"] == pytest.approx(sqrt(3) / 2, rel=1e-6)
    assert "n'existe pas" in _run([("a", "student", {"df": 1}), ("b", "uniform", {}), ("q", "qq", {})], "a>q:0 b>q:1", "q")["error"]


def test_the_cheapest_cut_knows_its_side():
    r = lambda m, s: _run([("a", "normal", {}), ("b", "normal", {"mu": m, "sigma": s}), ("c", "best_cut", {})], "a>c:0 b>c:1", "c")
    up, down = r(3, 1), r(-3, 1)
    say = lambda r: " ".join(p["text"] for p in r["report"] if "text" in p)
    assert down["mean"] == pytest.approx(-up["mean"], abs=1e-3) and "En dessous du seuil" in say(down) and "Au-dessus" in say(up)
    assert "un seul seuil ne suffit pas" in say(r(0, 3)) and "un seul seuil" not in say(up)


def test_an_interval_admits_when_it_fails():
    say = lambda kind, p, n: " ".join(q["text"] for q in _run([("a", kind, p), ("c", "precision", {"n": n})], "a>c", "c")["report"] if "text" in q)
    assert "Attention" in say("lognormal", {"sigma": 3}, 5) and "Attention" not in say("normal", {}, 5) and "Attention" not in say("uniform", {}, 30)


def test_small_chances_keep_their_digits():
    from scipy import stats
    from distgraph.engine import evaluate, from_scipy
    law, = evaluate([from_scipy(stats.poisson(3))])
    assert law.sf_ge(27) == pytest.approx(stats.poisson(3).sf(26), rel=1e-9)
    same, = evaluate([from_scipy(stats.poisson(3)).eq(26)]) if hasattr(from_scipy(stats.poisson(3)), "eq") else (None,)
    assert same is None or same.mean == pytest.approx(stats.poisson(3).pmf(26), rel=1e-9)
    die = _run([("a", "die", {}), ("b", "die", {}), ("c", "detect", {"pfa": .01})], "a>c:0 b>c:1", "c")
    assert die["mean"] == 0 and die["detection"]["pfa"] == 0


def test_lists_with_decimal_commas():
    from distgraph.processes import _measures
    read = lambda t: [v for v, _ in _measures(t)]
    assert read("41,5, 66,2, 52,1") == [41.5, 66.2, 52.1] == read("41,5 ; 66,2 ; 52,1") == read("41.5,66.2,52.1") == read("41,5 66,2 52,1")
    assert read("41, 66, 52") == [41, 66, 52] == read("41,66,52") and read("1,5") == [1.5]


def test_a_goal_that_cannot_be_reached_is_refused():
    from distgraph.solve import solve
    g = Graph(_graph([("a", "normal", "a", 0, 0, {}), ("k", "constant", "k", 0, 0, {"value": 1}), ("c", "compare", "c", 0, 0, {})], "a>c:0 k>c:1"))
    with pytest.raises(ValueError, match="strictement entre 0"):
        solve(g, "c", "k/value", 0)


# --- vague 5 ---

def test_a_queue_close_to_saturation():
    from distgraph.processes import erlang
    r = lambda b, c=1: _run([("a", "exponential", {"mean": 10}), ("b", "exponential", {"mean": b}), ("q", "queue", {"servers": c})], "a>q:0 b>q:1", "q")
    for b, c in ((9.9, 1), (9.99, 1), (28.5, 3)):
        true = erlang(c, b / 10) * b / (c - b / 10)
        assert r(b, c)["mean"] == pytest.approx(true, rel=.05)
    assert "sans fin" in r(11)["error"] and "sans fin" not in r(9.999)["error"]


def test_the_long_run_depends_on_the_start():
    def far(table, start):
        r = _run([("m", "chain", {"table": table, "start": start, "n": 3})], "", "m")
        return [row[2]["p"] for part in r["report"] if "table" in part for row in part["table"]["rows"]]
    assert far("1;0\n0;1", 2) == pytest.approx([0, 1])
    assert far("1;0;0\n0,8;0;0,2\n0;0;1", 2) == pytest.approx([.8, 0, .2])
    assert far("0;1\n1;0", 1) == pytest.approx([.5, .5])
    assert far("0,7, 0,3\n0,4, 0,6", 1) == pytest.approx([4 / 7, 3 / 7])


def test_two_tasks_before_one():
    for after in ("A, B", "A ; B"):
        assert _run([("p", "project", {"tasks": f"A;2;2;2;0\nB;9;9;9;0\nC;3;3;3;0;{after}"})], "", "p")["mean"] == pytest.approx(12)


def test_bayes_with_awkward_first_ideas():
    r = _learn("gamma", {"shape": 2, "scale": 1}, "1", about="share")          # la gamma sort de 0 et 1
    assert r["mean"] == pytest.approx((6 - 16 / np.e) / (2 - 5 / np.e), rel=2e-4)
    r = _learn("gamma", {"shape": 2, "scale": 1}, "100000", about="rate")
    assert r["mean"] == pytest.approx(50001) and r["std"] == pytest.approx(sqrt(100002) / 2)
    r = _learn("student", {"df": 4}, "30")
    assert r["mean"] == pytest.approx(29.83, abs=.02)


def test_rare_events_stay_probabilities():
    same = _run([("a", "normal", {}), ("r", "rare", {})], "a>r:0 a>r:1", "r")
    assert same["mean"] == 0 and "jamais" in same["report"][1]["text"]
    q = lambda v: _run([("a", "exponential", {}), ("b", "exponential", {}), ("d", "div", {}), ("k", "constant", {"value": v}), ("r", "rare", {})], "a>d:0 b>d:1 d>r:0 k>r:1", "r")["mean"]
    assert q(0) == 1 and q(1) == pytest.approx(.5, abs=.01) and q(100_000) == pytest.approx(1e-5, rel=.05)
    assert _run([("a", "uniform", {}), ("k", "constant", {"value": 6}), ("r", "rare", {})], "a>r:0 k>r:1", "r")["mean"] == 0


def test_life_tests_refuse_what_they_cannot_tell():
    life = lambda d: _run([("a", "accelerated", {"data": d})], "", "a")
    assert "deux niveaux" in life("100 : 800+ ; 1100+ ; 1500+\n125 : 300 ; 420 ; 600 ; 700")["error"]
    assert "égales" in life("100 : 1000 ; 1000 ; 1000\n150 : 100 ; 100 ; 100")["error"]
    assert "après le nombre" in life("100 : +1500 ; 900\n150 : 100 ; 120 ; 150")["error"]
    a, b = life("100 : 1 000 ; 1 200 ; 1 500\n150 : 100 ; 130 ; 160"), life("100 : 1000 ; 1200 ; 1500\n150 : 100 ; 130 ; 160")
    assert a["mean"] == b["mean"]


def test_a_very_strong_echo():
    from distgraph.radar import _echo, echo_report
    law = _echo("0", 1e8, 256)
    assert law.cdf(law.mean + 3 * law.std) == pytest.approx(stats.norm.cdf(3), abs=1e-4)
    rows = echo_report("0", -2, 256, 1e-12)[4]["table"]["rows"]
    s = stats.gamma(256).isf(1e-12)
    assert stats.ncx2(512, 512 * 10 ** (rows[0][1] / 10), scale=.5).sf(s) == pytest.approx(.9, abs=1e-3)


def test_losses_without_a_mean():
    n = [("c", "poisson", {}), ("m", "extreme", {"loc": 100, "scale": 20, "shape": 1.2}), ("s", "losses", {}), ("w", "shortfall", {})]
    r = Graph(_graph([(i, t, i, 0, 0, p) for i, t, p in n], "c>s:0 m>s:1 s>w")).summaries()
    assert r["s"].get("no_mean") and "Attention" in r["s"]["report"][-1]["text"] and "pas de moyenne" in r["w"]["error"]


def test_return_level_of_a_discrete_law():
    r = lambda kind, p: _run([("a", kind, p), ("t", "return_level", {"years": 50})], "a>t", "t")
    parts = r("die", {})["report"]
    assert parts[0]["stats"][1][1]["p"] == 0 and any("jamais dépassée" in p.get("text", "") for p in parts)
    assert not any("Attention" in p.get("text", "") for p in r("normal", {})["report"])


# --- demandes des essais ---

def test_between_and_outside():
    q = lambda kind, p, op, lo, hi: _run([("a", kind, p), ("c", "compare", {"op": op, "value": lo, "high": hi})], "a>c", "c")
    assert q("die", {}, "in", 2, 4)["mean"] == pytest.approx(1 / 2) and q("die", {}, "out", 2, 4)["mean"] == pytest.approx(1 / 2)
    r = q("normal", {}, "in", -1, 1)
    assert r["exact"] and r["mean"] == pytest.approx(stats.norm.cdf(1) - stats.norm.cdf(-1)) and r.get("cut") is None
    assert q("die", {}, "in", 3, 3)["mean"] == pytest.approx(1 / 6)
    assert "limite basse" in q("die", {}, "in", 4, 2)["error"]


def test_a_chain_with_names():
    r = _run([("m", "chain", {"values": "soleil ; pluie", "n": 3})], "", "m")
    first, rows = r["report"][0]["stats"], next(p["table"]["rows"] for p in r["report"] if "table" in p)
    assert first[0][0].startswith("soleil") and first[0][1]["p"] == pytest.approx(.825) and [w[0] for w in rows] == ["soleil", "pluie"]
    assert "2 attendus" in _run([("m", "chain", {"values": "soleil ; pluie ; neige"})], "", "m")["error"]
    assert _run([("m", "chain", {"values": "0 ; 10"})], "", "m")["report"][0]["stats"][0][0] == "Valeur à la fin"


def test_shared_draws_are_named():
    n = [("a", "die", {}), ("b", "die", {}), ("s", "add", {}), ("m", "max", {})]
    r = Graph(_graph([(i, t, i, 0, 0, p) for i, t, p in n], "a>s b>s s>m a>m")).summaries()
    assert r["s"]["shared"] == [] and r["m"]["shared"] == ["a"]


def test_range_of_a_sample():
    r = _run([("x", "uniform", {"dim": 5}), ("e", "reduce", {"agg": "range"})], "x>e", "e")
    assert r["mean"] == pytest.approx(4 / 6, abs=.01)
