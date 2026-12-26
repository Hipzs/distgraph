"""Les blocs de métier, comparés à des formules connues ou à des tables."""
import json
import math

import numpy as np
import pytest
from scipy import integrate, special, stats

import distgraph as d
from distgraph.blocks import BLOCKS
from distgraph.graph import Graph


def mean(rv):
    return rv.law().mean


@pytest.mark.parametrize("target", "01234")
def test_echo_follows_its_law(target):
    for pulses in (1, 3, 10):
        rv = d.radar_echo(target, 6, pulses)
        x = rv.sample(40_000, seed=1)
        assert stats.ks_1samp(x, rv.law().cdf).statistic < .01
        assert rv.law().mean == pytest.approx(x.mean(), rel=.03)


def test_radar_and_link():
    a = 16 * (1e-4 ** (-1 / 16) - 1)
    assert mean(d.adaptive_threshold("ca", 16, 1e-4, "1", 15)) == pytest.approx((1 + a / (16 * (1 + 10 ** 1.5)) * 1) ** -16, rel=1e-6)
    assert mean(d.symbol_errors(d.exponential(10).db(), "bpsk")) == pytest.approx(.5 * (1 - math.sqrt(10 / 11)), rel=1e-4)


def test_queues():
    assert mean(d.queue_time(d.exponential(1), d.exponential(.8))) == pytest.approx(3.2, rel=.05)
    assert mean(d.queue_time(d.exponential(1), d.exponential(2.4), 3)) == pytest.approx(2.589, rel=.05)
    with pytest.raises(ValueError, match="sans fin"):
        d.queue_time(d.exponential(1), d.exponential(1.2)).law()


def test_time():
    path = d.random_path(d.normal(0, 1), 10)
    assert path[9].law().exact and path[9].law().std == pytest.approx(math.sqrt(10))
    chain = d.state_chain([[.9, .1], [.3, .7]], None, 1, 60)
    assert chain[59].law().mean == pytest.approx(1.25, abs=1e-6)


def test_linked_inputs_keep_their_laws():
    v = d.linked(d.exponential(1), d.uniform(0, 1), rho=.6, kind="low").sample(40_000, seed=2)
    assert v.mean(0) == pytest.approx([1, .5], abs=.03)
    assert stats.spearmanr(v).statistic > .4
    assert d.linked(d.normal(0, 1), d.normal(0, 2), rho=.5).law().exact


def test_learning():
    assert mean(d.learned(d.uniform(0, 1), "1;1;0;1", "share")) == pytest.approx(4 / 6, rel=1e-6)
    l = d.learned(d.normal(0, 10), "1;2;3", "mean", 1).law()
    assert l.mean == pytest.approx(6 / 3.01, rel=1e-6) and l.std == pytest.approx(3.01 ** -.5, rel=1e-6)


def test_rare_events():
    a, m = d.exponential(1), d.normal(0, 1)
    assert mean(d.rare_event(d.normal(0, 1), 6)) == pytest.approx(stats.norm.sf(6), rel=1e-6)
    ref = integrate.quad(lambda x: special.k0(x) / np.pi, 20, 60)[0]
    assert mean(d.rare_event(d.normal(0, 1) * m, 20)) == pytest.approx(ref, rel=.15)
    ref = integrate.quad(lambda z: stats.norm.pdf(z) * min(1, np.exp(-(60 - z ** 3) / 2)), -8, 8, points=[3.9], limit=500)[0]
    assert mean(d.rare_event(a * 2 + m * m * m, 60)) == pytest.approx(ref, rel=.15)


def test_interim_boundaries_match_the_tables():
    for rule, last in (("pocock", 2.413), ("obf", 2.040)):
        assert mean(d.interim_risk(5, .05, rule)) == pytest.approx(.05, abs=1e-4)
    assert mean(d.interim_risk(5, .05, "none")) == pytest.approx(.142, abs=.001)


def test_decisions_and_risk():
    assert mean(d.expected_shortfall(d.normal(0, 1), .05)) == pytest.approx(2.0627, abs=1e-4)
    assert mean(d.best_order(d.normal(100, 20), 5, 1)) == pytest.approx(stats.norm(100, 20).ppf(5 / 6), abs=.01)
    assert mean(d.best_cut(d.normal(0, 1), d.normal(2, 1), .1, 1, 10)) == pytest.approx(1 + math.log(.9) / 2, abs=.01)
    assert mean(d.return_level(d.extreme_law(100, 20, .1), 100)) == pytest.approx(stats.genextreme(-.1, 100, 20).ppf(.99), rel=1e-6)
    assert mean(d.uptime(d.exponential(9), d.exponential(1), 2, 1)) == pytest.approx(.99)
    x = d.normal(0, 1)
    assert mean(d.any_of(x > 1, x < -1)) == pytest.approx(2 * stats.norm.sf(1), rel=1e-6)
    assert mean(d.none_of(x > 1, x < -1)) == pytest.approx(1 - 2 * stats.norm.sf(1), rel=1e-6)


def test_drawn_law():
    l = d.drawn_law([(0, 0), (1, 1), (2, 0)]).law()
    assert (l.mean, l.std) == pytest.approx((1, math.sqrt(1 / 6)))
    p = np.linspace(.001, .999, 50)
    assert l.cdf(l.quantile(p)) == pytest.approx(p)
    two = d.drawn_law([(0, 1), (1, 1), (1.5, 0), (3, 0), (4, 2)])
    assert two.sample(100_000).mean() == pytest.approx(two.law().mean, rel=.02)
    with pytest.raises(ValueError):
        d.drawn_law([(0, 0), (1, 0)])


def test_expert_and_extremes():
    q = d.expert_law(2, 3, 7, "quantiles").law().quantile(np.array([.1, .5, .9]))
    assert q == pytest.approx([2, 3, 7], rel=1e-4)
    assert d.extreme_law(0, 1, 0).law().std == pytest.approx(math.pi / math.sqrt(6), rel=1e-4)


def graph(type, params, *sources, variables=()):
    nodes = [{"id": f"s{i}", "type": t, "name": f"s{i}", "params": p} for i, (t, p) in enumerate(sources)] + [{"id": "x", "type": type, "name": "x", "params": params}]
    return Graph({"nodes": nodes, "variables": list(variables), "edges": [{"from": f"s{i}", "to": "x", "port": 0 if BLOCKS[type].variadic else i} for i in range(len(sources))]})


def stat(r, name):
    v = next(v for p in r["report"] for k, v in p.get("stats", []) if k == name)
    return v["p"] if isinstance(v, dict) else v


def test_formula():
    die, two = ("normal", {"mu": 3, "sigma": 1}), ("normal", {"mu": 1, "sigma": 2})
    law = lambda text, *s, **k: graph("formula", {"formula": text}, *s, **k).evaluate()["x"]
    assert law("2*A - B/2 + k", die, two, variables=[{"name": "k", "value": 4}]).mean == pytest.approx(9.5)
    assert law("2*A - B/2", die, two).exact
    assert law("A - A", die).std == 0
    assert law("si(A > 3; 10; 0)", die).mean == pytest.approx(5)
    assert law("sqrt(A^2 + B^2)", ("normal", {}), ("normal", {})).mean == pytest.approx(math.sqrt(math.pi / 2), rel=.01)
    for bad in ("A +", "Z + A", "__import__('os')", "A.b", "2"):
        assert isinstance(law(bad, die), ValueError), bad
    assert isinstance(law("A + B", die), ValueError)


def test_formula_inside_a_composite_uses_its_settings():
    inner = {"label": "Bloc", "help": "", "variables": [{"name": "g", "value": 2}], "inputs": ["i"], "outputs": ["o"],
             "nodes": [{"id": "i", "type": "input", "name": "e", "params": {}}, {"id": "f", "type": "formula", "name": "f", "params": {"formula": "g*A"}}, {"id": "o", "type": "output", "name": "s"}],
             "edges": [{"from": "i", "to": "f", "port": 0}, {"from": "f", "to": "o", "port": 0}]}
    g = Graph({"custom": {"bloc:a": inner}, "nodes": [{"id": "n", "type": "normal", "name": "n", "params": {"mu": 5}}, {"id": "c", "type": "bloc:a", "name": "c", "params": {"g": 3}}], "edges": [{"from": "n", "to": "c", "port": 0}]})
    assert g.summaries()["c"]["mean"] == pytest.approx(15)


def test_tolerance_report():
    r = graph("tolerance", {"low": -3, "high": 3}, ("normal", {"mu": 1})).summaries()["x"]
    assert stat(r, "Rebut") == pytest.approx(stats.norm.sf(2) + stats.norm.cdf(-4), rel=1e-6)
    assert stat(r, "Cpk") == pytest.approx(2 / 3) and stat(r, "Cp") == pytest.approx(1)


def test_strength_and_system():
    r = graph("strength", {}, ("normal", {"mu": 10}), ("normal", {"mu": 5})).summaries()["x"]
    assert stat(r, "Indice β") == pytest.approx(5 / math.sqrt(2), rel=1e-6)
    units = [("exponential", {"mean": 2})] * 3
    for kind, alive in (("series", math.exp(-1.5)), ("parallel", 1 - (1 - math.exp(-.5)) ** 3), ("k", stats.binom(3, math.exp(-.5)).sf(1))):
        r = graph("system", {"kind": kind, "k": 2, "mission": 1}, *units).summaries()["x"]
        assert stat(r, "Marche encore à 1") == pytest.approx(alive, rel=1e-4), kind
    assert "error" in graph("system", {"kind": "k", "k": 4}, *units).summaries()["x"]


def test_reports_are_json_and_match_the_block():
    g = graph("losses", {}, ("poisson", {"lambda_": 3}), ("exponential", {"mean": 2}))
    r = g.summaries()["x"]
    json.dumps(r, allow_nan=False)
    assert r["mean"] == pytest.approx(2 * next(iter(g.laws.values())).mean, rel=.02)


def test_planning_shares_its_draws():
    from distgraph.planning import SAMPLE
    time, cost = d.schedule(SAMPLE, "time"), d.schedule(SAMPLE, "cost")
    assert time.law().std > 0 and cost.law().std > 0
    with pytest.raises(ValueError):
        d.schedule("a ; 1 ; 2 ; 3 ; 0 ; b", "time")
