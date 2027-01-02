"""Comparer deux lois : valeurs de référence, accord exact / simulé, cas limites."""
import numpy as np
import pytest
from scipy import integrate, stats

import distgraph as dg
from distgraph.engine import evaluate
from distgraph.graph import Graph

N = dg.normal
PAIRS = {
    "normales": (lambda: (N(0, 1), N(1, 2)), stats.norm(0, 1), stats.norm(1, 2)),
    "gamma": (lambda: (dg.exponential(1), dg.gamma(3, 1)), stats.expon(), stats.gamma(3)),
    "uniforme": (lambda: (dg.uniform(0, 1), dg.uniform(0.2, 1.5)), stats.uniform(0, 1), stats.uniform(.2, 1.3)),
}


def reference(measure, p, q):
    x = np.linspace(-15, 40, 2_200_002)       # sans tomber sur 0, où une densité s'annule
    f, g, F, G = p.pdf(x), q.pdf(x), p.cdf(x), q.cdf(x)
    if measure == "ks":
        return np.abs(F - G).max()
    if measure == "tv":
        return integrate.trapezoid(np.abs(f - g), x) / 2
    if measure == "w1":
        return integrate.trapezoid(np.abs(F - G), x)
    return integrate.trapezoid(np.where(f > 0, f * (p.logpdf(x) - np.where(f > 0, q.logpdf(x), 0)), 0), x) if measure == "kl" else None


@pytest.mark.parametrize("name", PAIRS)
@pytest.mark.parametrize("measure", ["ks", "tv", "w1", "kl"])
def test_distance(name, measure):
    make, p, q = PAIRS[name]
    a, b = make()
    if name == "uniforme" and measure == "kl":
        with pytest.raises(ValueError, match="infini"):
            dg.law_distance(a, b, "kl").mean()
        return
    with np.errstate(all="ignore"):
        want = reference(measure, p, q)
    d = dg.law_distance(a, b, measure)
    assert d.exact and d.mean() == pytest.approx(want, rel=2e-4)
    s = dg.law_distance(a, b, measure, method="simulation")
    assert not s.exact and s.mean() == pytest.approx(want, abs=.02, rel=.06)


def test_discrete_distances():
    a, b = dg.die(6), dg.die(4)
    assert dg.law_distance(a, b, "ks").mean() == pytest.approx(1 / 3)
    assert dg.law_distance(a, b, "tv").mean() == pytest.approx(1 / 3)
    assert dg.law_distance(a, b, "w1").mean() == pytest.approx(1)
    assert dg.law_distance(b, a, "kl").mean() == pytest.approx(np.log(1.5))
    with pytest.raises(ValueError, match="infini"):
        dg.law_distance(a, b, "kl").mean()


def test_same_law_is_zero_and_dependence_does_not_matter():
    x = N(0, 1)
    for m in ("ks", "tv", "w1", "kl"):
        assert dg.law_distance(x, N(0, 1), m).mean() == pytest.approx(0, abs=1e-9)
        assert dg.law_distance(x, -x, m).mean() == pytest.approx(0, abs=1e-9)


def test_far_normals():
    assert dg.law_distance(N(10, 1), N(0, 1), "kl").mean() == pytest.approx(50)
    assert dg.law_distance(N(10, 1), N(0, 1), "ks").mean() == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("name", PAIRS)
def test_roc(name):
    make, p, q = PAIRS[name]
    a, b = make()
    rng = np.random.default_rng(0)
    want = (q.rvs(2_000_000, random_state=rng) > p.rvs(2_000_000, random_state=rng)).mean()
    r = dg.roc_area(a, b)
    assert r.exact and r.mean() == pytest.approx(want, abs=.002)
    d = r.detail[1]
    assert np.trapezoid(d["y"], d["x"]) == pytest.approx(r.mean(), abs=2e-3)
    assert (d["x"][0], d["y"][0], d["x"][-1], d["y"][-1]) == (0, 0, 1, 1)
    assert dg.roc_area(a, b, method="simulation").mean() == pytest.approx(want, abs=.005)
    assert dg.roc_area(b, a).mean() == pytest.approx(1 - r.mean(), abs=1e-9)


def test_roc_best_rule():
    d = (r := dg.roc_area(N(0, 1), N(2, 1)), r.mean())[0].detail[1]
    assert d["best"]["above"] and d["best"]["s"] == pytest.approx(1, abs=.02)
    assert d["error"] == pytest.approx(stats.norm.sf(1), abs=1e-5)
    d = (r := dg.roc_area(N(2, 1), N(0, 1)), r.mean())[0].detail[1]
    assert not d["best"]["above"] and d["best"]["right"] == pytest.approx(stats.norm.cdf(1), abs=.01)
    assert dg.roc_area(dg.die(6), dg.die(6)).mean() == pytest.approx(.5)


def test_quantiles():
    r = dg.quantile_match(N(1, 2), N(5, 6))
    assert r.mean() == pytest.approx(1)
    assert (r.detail[1]["slope"], r.detail[1]["shift"]) == pytest.approx((3, 2))
    assert dg.quantile_match(N(0, 1), dg.exponential(1)).mean() < .95
    with pytest.raises(ValueError, match="confondus"):
        dg.quantile_match(N(0, 1), dg.constant(3)).mean()


@pytest.mark.parametrize("method", ["auto", "simulation"])
def test_likelihood(method):
    a, b = N(0, 1), N(2, 1)
    tol = 1e-6 if method == "auto" else .03
    for x, prior in ((1, .5), (0, .5), (1.5, .8)):
        f, g = prior * stats.norm.pdf(x), (1 - prior) * stats.norm.pdf(x, 2)
        assert dg.likely_first(a, b, x, prior, method).mean() == pytest.approx(f / (f + g), abs=tol)
    r = dg.likely_first(a, b, 1, method=method)
    r.mean()
    assert r.detail[1]["error"] == pytest.approx(stats.norm.sf(1), abs=1e-4 if method == "auto" else .01)


def test_likelihood_discrete_mixed_and_far():
    assert dg.likely_first(dg.die(4), dg.die(12), 3).mean() == pytest.approx(.75)
    assert dg.likely_first(dg.die(4), dg.die(12), 7).mean() == 0
    assert dg.likely_first(dg.die(4), N(0, 1), 3).mean() == 1
    assert dg.likely_first(N(0, 1), N(1, 1), 60).mean() == pytest.approx(0, abs=1e-20)
    assert dg.likely_first(dg.uniform(0, 1), dg.uniform(0, 4), 0).mean() == pytest.approx(.8)
    with pytest.raises(ValueError, match="Ni A ni B"):
        dg.likely_first(dg.die(4), dg.die(6), 2.5).mean()


def test_power_exact_matches_simulation():
    a, b = N(0, 1), N(.5, 1)
    r = dg.test_power(a, b, 64)
    assert r.exact and r.mean() == pytest.approx(.8015, abs=1e-3)          # valeur classique des tables
    assert r.detail[1]["need"] == 86
    s = dg.test_power(a, b, 64, method="simulation")
    assert not s.exact and s.mean() == pytest.approx(.8015, abs=.03)
    assert s.detail[1]["need"] == pytest.approx(86, rel=.2)


@pytest.mark.parametrize("test", ["means", "ranks", "cdfs"])
@pytest.mark.parametrize("law", [lambda: N(0, 1), lambda: dg.exponential(1), lambda: dg.die(6)])
def test_false_alarm_is_held(test, law):
    r = dg.test_power(law(), law(), 40, .05, test, method="simulation")
    assert r.mean() <= .05 + 4 * np.sqrt(.05 * .95 / 4000)
    assert r.detail[1]["need"] is None


def test_kolmogorov_limit_and_power_agree_with_scipy():
    from distgraph.versus import _ks_limit
    for n in (5, 20, 63):
        h = _ks_limit(n, .05)
        x = np.arange(n) + 0.
        p = lambda k: stats.ks_2samp(x, x + k - .5, method="exact").pvalue
        assert p(h) <= .05 < p(h - 1)
    a, b = N(0, 1), N(0, 3)          # même moyenne : seul le test des cumuls voit la différence
    assert dg.test_power(a, b, 100, test="cdfs").mean() > .9 > .2 > dg.test_power(a, b, 100, test="means").mean()


def test_simulated_inputs_and_result_is_a_number():
    x, y = N(0, 1), N(0, 1)
    hard = dg.maximum(x * y, x * N(0, 1), x * N(0, 1))
    d = dg.law_distance(hard, N(0, 1))
    assert not d.exact and 0 < d.mean() < 1 and d.std() == pytest.approx(0, abs=1e-12)
    assert (d + 1).mean() == pytest.approx(d.mean() + 1)


def test_refuses_vectors_and_complex():
    with pytest.raises(ValueError, match="deux nombres"):
        dg.law_distance(dg.normal_vector([0, 0], [[1, 0], [0, 1]]), N(0, 1))
    with pytest.raises(ValueError, match="complexes"):
        dg.roc_area(dg.complex_normal(1), N(0, 1))


KINDS = ["distance", "roc", "qq", "likelihood", "power"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("method", ["auto", "simulation"])
def test_block_and_exported_script(kind, method):
    import json
    g = Graph({"variables": [{"name": "m", "value": 1}],
               "nodes": [{"id": "a", "type": "normal", "name": "A", "params": {"mu": "m"}}, {"id": "b", "type": "normal", "name": "B", "params": {}},
                         {"id": "c", "type": kind, "name": "C", "params": {"method": method}}],
               "edges": [{"from": "a", "to": "c", "port": 0}, {"from": "b", "to": "c", "port": 1}]})
    r = g.summaries(n_samples=20_000)["c"]
    assert r["exact"] == (method == "auto") and r["versus"]["kind"] == kind
    json.dumps(r, allow_nan=False)
    space = {}
    exec(g.to_python().rsplit("print(", 1)[0].split("print(")[0], space)
    assert space["c"].mean() == pytest.approx(r["mean"], abs=.03)


def test_solve_for_an_area():
    from distgraph.solve import solve
    g = Graph({"variables": [{"name": "m", "value": 1}],
               "nodes": [{"id": "a", "type": "normal", "name": "A", "params": {}}, {"id": "b", "type": "normal", "name": "B", "params": {"mu": "m"}},
                         {"id": "c", "type": "roc", "name": "C", "params": {}}],
               "edges": [{"from": "a", "to": "c", "port": 0}, {"from": "b", "to": "c", "port": 1}]})
    assert solve(g, "c", "m", .9)["value"] == pytest.approx(np.sqrt(2) * stats.norm.ppf(.9), abs=1e-4)
