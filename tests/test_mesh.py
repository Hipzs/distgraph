"""Entrées liées, quelles que soient les lois : le découpage en cases contre des réponses connues, et ce qu'il refuse."""
import numpy as np
import pytest
from scipy import integrate, stats

from distgraph import die, exponential, gamma, normal, prob, threshold, uniform
from distgraph.engine import maximum, minimum, normal_vector, where
from distgraph.graph import Graph

AT = np.linspace(.01, .99, 25)


def close(rv, cdf, tol=2e-3):
    law = rv.law()
    q = law.quantile(AT)
    assert law.exact and np.abs(np.array([cdf(v) for v in q]) - AT).max() < tol


def test_known_answers():
    x, y, z, w = exponential(2), exponential(2), normal(0, 1), uniform(0, 1)
    close(minimum(x, x + w), stats.expon(scale=2).cdf)
    close(x / (x + y), lambda q: q)
    close(z * abs(z), lambda q: stats.norm.cdf(np.sign(q) * abs(q) ** .5))
    close(maximum(x, x + z), lambda q: integrate.quad(lambda u: stats.expon.pdf(u, scale=2) * stats.norm.cdf(q - u), 0, max(q, 0))[0])
    close(z / (z + normal(0, 1)), stats.cauchy(.5, .5).cdf, 3e-3)


def test_a_jump_hidden_inside_a_cell():
    x, w = normal(1, 2), uniform(0, 1)
    n = stats.norm(1, 2).cdf
    close(where(x > 0, x + w, -x), lambda y: n(0) - n(-y) + integrate.quad(lambda u: max(n(y - u) - n(0), 0), 0, 1, points=[min(y, 1)])[0])


def test_events_and_discrete_draws():
    x, w, d = exponential(2), uniform(0, 1), die()
    seen = np.random.default_rng(3)
    X, W, D = seen.exponential(2, 10 ** 6), seen.uniform(0, 1, 10 ** 6), seen.integers(1, 7, 10 ** 6)
    assert prob(x * x > x + w) == pytest.approx((X * X > X + W).mean(), abs=3e-3)
    assert maximum(x, d * w - x).mean() == pytest.approx(np.maximum(X, D * W - X).mean(), abs=6e-3)


def test_what_it_refuses():
    a = normal_vector([0, 0, 0], [[1, .6, .6], [.6, 1, .6], [.6, .6, 1]])
    assert maximum(*a).mean() == pytest.approx(3 / (2 * np.pi ** .5) * .4 ** .5, abs=.01)          # éléments liés d'un même vecteur : trois tirages différents
    x = normal(0, 1)
    rare = maximum(x, x * normal(0, 1)) > 6          # trop rare pour être lu sur des cases
    assert not rare.law().exact
    assert gamma(2, 1).exact and not threshold(x * normal(0, 1) + x, 1e-4).exact


def test_the_block_says_how():
    nodes = [{"id": i, "type": t, "name": i, "params": p} for i, t, p in [("X", "exponential", {"mean": "m"}), ("Z", "normal", {}), ("S", "add", {}), ("M", "max", {}), ("C", "compare", {"value": 3})]]
    edges = [{"from": a, "to": b, "port": 0} for a, b in ["XS", "ZS", "XM", "SM", "MC"]]
    r = Graph({"nodes": nodes, "edges": edges, "variables": [{"name": "m", "value": 2}]}).summaries()
    assert r["M"]["exact"] and r["M"]["numeric"] and "numeric" not in r["S"] and r["C"]["numeric"]
    assert r["M"]["formula"][0].startswith(r"P(Y \le y) = \int_{g(s_{1},\, s_{2}) \le y} f_{1}(s_{1})") and "literal" not in r["M"]
    said = {g["name"]: g for g in r["M"]["glossary"]}
    assert {"f_{1}", "f_{2}"} <= set(said) and any(r"\frac{1}{m}" in t for g in said.values() for t in g["tex"])
