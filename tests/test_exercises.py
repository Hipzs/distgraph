"""Chaque réponse est recalculée ici sans distgraph (énumération, scipy, intégration), puis comparée au montage proposé."""
from itertools import product
from math import exp, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

from distgraph.blocks import BLOCKS
from distgraph.examples import _graph
from distgraph.exercises import EVENTS, EXERCISES, LEVELS, OPERATIONS
from distgraph.graph import Graph

N, two, three = stats.norm.cdf, list(product(range(1, 7), repeat=2)), list(product(range(1, 7), repeat=3))
share = lambda draws, ok: sum(map(ok, draws)) / len(draws)
cylinder = np.random.default_rng(1).normal([5, 10], [.2, .5], (4_000_000, 2))
OUTSIDE = {
    "premiers-pas": 4 / 6, "cinq-ou-six": 2 / 6, "trois-des": share(three, lambda d: sum(d) > 14), "produit": np.mean([a * b for a, b in two]), "au-moins-un-six": share(two, lambda d: 6 in d),
    "pieces": stats.binom.sf(8, 12, .5), "tailles": stats.norm.sf(185, 175, 7), "ecart-des": share(two, lambda d: d[0] - d[1] >= 3), "appels": stats.poisson.pmf(0, 4),
    "trajet": integrate.quad(lambda m: exp(-(20 - m) / 6) / 5, 5, 10)[0], "fahrenheit": 1.8 * 3, "taxi": integrate.quad(lambda k: np.interp(k, [0, 10, 30], [3, 23, 43]) / 30, 0, 30, points=[10])[0],
    "sachant": np.mean([a + b for a, b in two if a + b > 8]),
    "fournisseurs": .7 * N(-3) + .3 * N(-5 / 8), "franchise": integrate.quad(lambda x: (x - 500) * exp(-x / 1000) / 1000, 500, 40_000)[0], "energie": 2 * stats.norm.sf(sqrt(10) / 2),
    "deux-signaux": integrate.quad(lambda y: exp(-11 * y), 0, np.inf)[0], "deuxieme-panne": integrate.quad(lambda x: exp(-3 * x), 0, np.inf)[0],
    "cylindre": (np.pi * cylinder[:, 0] ** 2 * cylinder[:, 1]).std(),
}


@pytest.mark.parametrize("e", EXERCISES, ids=lambda e: e["id"])
def test_answer_and_solution(e):
    assert e["answer"] == pytest.approx(OUTSIDE[e["id"]], rel=2e-3 if e["id"] == "cylindre" else 1e-5)
    out = Graph(e["graph"]).summaries()
    assert not [r for r in out.values() if "error" in r]
    assert out[e["select"]][e["read"]] == pytest.approx(e["answer"], rel=.015)


def test_the_set_is_ordered_and_complete():
    assert set(OUTSIDE) == {e["id"] for e in EXERCISES} and len(OUTSIDE) == len(EXERCISES)
    levels = [e["level"] for e in EXERCISES]
    assert levels == sorted(levels, key=list(LEVELS).index) and set(levels) == set(LEVELS)
    # La série pilote passe par chaque bloc de ses deux chapitres d'opérations.
    used = {n["type"] for e in EXERCISES for n in e["graph"]["nodes"]}
    assert {b.type for b in BLOCKS.values() if b.group in (OPERATIONS, EVENTS) and not b.old} <= used


@pytest.mark.parametrize("e", EXERCISES, ids=lambda e: e["id"])
def test_statement_never_names_the_block(e):
    for n in e["graph"]["nodes"]:
        b = BLOCKS[n["type"]]
        if b.group in (OPERATIONS, EVENTS):
            assert b.label.lower() not in e["text"].lower()
    assert e["hint"].endswith(".") and e["why"].endswith(".") and e["text"].rstrip().endswith(("?", "."))


def test_traps_are_wrong_answers():
    for e in EXERCISES:
        for value, why in e["traps"]:
            assert abs(value - e["answer"]) > .03 * abs(e["answer"]) and " " in why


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
    assert r["formula"][0].startswith(r"Y \sim") and r["expectation"].startswith("E[Y]")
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
