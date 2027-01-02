"""Variables littérales : les formules doivent redonner le calcul numérique."""
import numpy as np
import pytest
from scipy import stats
from test_formulas import latex_value

from distgraph import complex_normal, constant_modulus, detect, exponential, normal, sample, uniform, variable
from distgraph.api import DETECTION
from distgraph.graph import Graph
from distgraph.literal import LiteralSolver, moments, values_of
from distgraph.engine import ExactSolver

A, S, N = variable("A", 1.5), variable("sigma", 0.7), variable("n", 6)
noise = complex_normal(0, S ** 2)
signal = constant_modulus(A) + noise
G1 = normal(A, S)


@pytest.mark.parametrize("rv", [
    noise, signal, noise.abs2(), abs(noise), signal.abs2(), abs(signal), G1, G1 * 2 + A, G1 - G1 / 2, G1.apply("exp"),
    normal(0, S).apply("square"), noise.abs2().repeat(N), noise.abs2().repeat(N, "mean"), signal.abs2().repeat(N, "sum"),
    signal.abs2().repeat(N, "mean"), G1.repeat(N, "mean"), uniform(A, A + 2) * 3, exponential(1 / S), noise.real(),
    complex_normal(A, S ** 2).abs2(), noise * constant_modulus(A), G1 + normal(1, 2 * S)])
def test_literal_law(rv):
    law = LiteralSolver(ExactSolver()).law(rv)
    assert law, "loi littérale attendue"
    mean, var = (complex(m.subs(values_of(rv))) for m in moments(law))
    assert mean == pytest.approx(complex(rv.mean())) and var.real == pytest.approx(rv.std() ** 2)
    text = rv.literal_formula()
    assert any(r"\sigma" in t or "A" in t for t in text)
    if rv.is_complex or "f(x)" not in "".join(text) or "I_" in "".join(text):
        return
    x = float(rv.quantile(0.4))
    env = {"x": x, "e": np.e, r"\pi": np.pi, "A": 1.5, r"\sigma": 0.7, "n": 6}
    h = 1e-4 * rv.std()
    slope = float(rv.cdf(x + h) - rv.cdf(x - h)) / (2 * h)
    line = text[1].split("=", 1)[1].split(r",\;")[0]
    assert latex_value(line, env) == pytest.approx(slope, rel=2e-3)


def test_order_statistic_and_shared_draw():
    y = noise.abs2().repeat(N, "kth_largest", 2)
    assert r"\sum_{j=2}^{n} \frac{1}{j}" in y.literal_formula()[-1]
    small = noise.abs2().repeat(N, "min")
    assert r"\sum_{j=n}^{n}" in small.literal_formula()[-1]
    assert small.mean() == pytest.approx(0.49 / 6)
    assert (noise.abs2() + noise.abs2()).literal_formula() is None      # même tirage
    assert normal(0, 1).literal_formula() is None                       # aucune variable


@pytest.mark.parametrize("k", [1, 4])
@pytest.mark.parametrize("pfa", [1e-6, 1e-3, 0.1])
def test_detection_constant_modulus(k, pfa):
    """Seuil et Pd de référence : khi-deux centré et décentré."""
    d = detect(noise.abs2().repeat(k), signal.abs2().repeat(k), pfa)
    s = 0.49 / 2 * stats.chi2(2 * k).isf(pfa)
    assert d.exact and d.mean() == pytest.approx(stats.ncx2(2 * k, 2 * k * 2.25 / 0.49).sf(2 * s / 0.49), rel=1e-6)


def test_noisy_circle_matches_simulation():
    p, q = sample(300_000, signal.abs2(), signal.abs2().repeat(3), seed=0)
    for rv, x in ((signal.abs2(), p), (signal.abs2().repeat(3), q)):
        assert rv.exact and stats.kstest(x, rv.cdf).statistic < 0.004


def test_detection_fluctuating_target_closed_form():
    P = variable("P", 0.01)
    h1 = (complex_normal(0, A ** 2) + noise).abs2()
    d = detect(noise.abs2(), h1, P)
    assert d.mean() == pytest.approx(0.01 ** (0.49 / (0.49 + 2.25)))
    pd, s = d.literal_formula()
    env = {"e": np.e, "A": 1.5, r"\sigma": 0.7, "P": 0.01}
    assert latex_value(s.split("= ")[1], env) == pytest.approx(-0.49 * np.log(0.01))
    assert latex_value(pd.split("= ")[-1], env) == pytest.approx(d.mean())


def test_detection_gaussian_discrete_and_simulated():
    assert detect(normal(0, 1), normal(2, 1), 0.01).mean() == pytest.approx(stats.norm.sf(stats.norm.isf(0.01) - 2))
    from distgraph import die
    assert detect(die(), die() + 1, 0.2).mean() == pytest.approx(2 / 6)       # seuil 5 : P(6) = 1/6 <= 0.2
    x, y = exponential(), exponential()
    h0, h1 = (x * exponential() + x * exponential() + x * exponential(), (y * exponential() + y * exponential() + y * exponential()) * 3)
    d = detect(h0, h1, 0.01)
    assert not d.exact and 0.01 < d.mean() < 0.2
    with pytest.raises(ValueError, match="trop faible"):
        detect(h0, h1, 1e-6).mean()
    with pytest.raises(ValueError):
        detect(h0, h1, 0)


def test_example_project():
    g = Graph(DETECTION)
    r = g.summaries()
    d = r["n6"]["detection"]
    assert d["pfa"] == pytest.approx(1e-3) and d["threshold"] == pytest.approx(-np.log(1e-3))
    assert d["pd"] == pytest.approx(stats.ncx2(2, 8).sf(2 * d["threshold"]))
    y = d["roc"]["y"]
    assert np.all(np.diff(y) >= -1e-12) and np.interp(1e-3, d["roc"]["x"], y) == pytest.approx(d["pd"])
    assert "Q_{1}" in r["n6"]["literal"]["lines"][0] and r"\text{Pfa}" in r["n6"]["literal"]["lines"][1]
    scope = {}
    exec(g.to_python(), scope)
    assert scope["detection"].mean() == pytest.approx(d["pd"]) and "variable('sigma', 1.0)" in g.to_python()


def one(params, variables, type="normal"):
    return Graph({"variables": [{"name": n, "value": v} for n, v in variables.items()],
                  "nodes": [{"id": "a", "type": type, "name": "a", "params": params}], "edges": []})


def test_expression_keeps_its_parentheses():
    g = Graph({"variables": [{"name": "m", "value": 4}],
               "nodes": [{"id": "x", "type": "constant", "name": "c", "params": {"value": "m-1"}},
                         {"id": "y", "type": "affine", "name": "y", "params": {"a": "m+1", "b": "-m"}}],
               "edges": [{"from": "x", "to": "y"}]})
    scope = {}
    exec(g.to_python(), scope)
    assert g.variable("y").mean() == scope["y"].mean() == 3 * 5 - 4


def test_expressions():
    assert one({"mu": "2*(m+1)^2", "sigma": "sqrt(m)"}, {"m": 4}).variable("a").mean() == 50
    assert one({"sides": "2*n"}, {"n": 3}, "die").variable("a").mean() == 3.5
    for bad in ("m.__class__", "__import__('os')", "10^10^10", "1/0", "(-1)^0.5", "[1]", "m if m else 1", "q", "sqrt()"):
        with pytest.raises(ValueError):
            one({"mu": bad}, {"m": 4}).variable("a")
    for name in ("x", "normal", "a b", "é", "lambda", "_0", "range"):
        with pytest.raises(ValueError):
            one({}, {name: 1})


def test_the_largest_of_a_single_value_keeps_its_letters():
    from distgraph.graph import Graph
    normal = lambda i, s: {"id": i, "type": "normal", "name": i, "params": {"mu": 0, "sigma": s}}
    for kind in ("max", "min"):
        r = Graph({"nodes": [normal("x", "a"), normal("y", "b"), {"id": "s", "type": "add", "name": "s", "params": {}}, {"id": "m", "type": kind, "name": "m", "params": {}}],
                   "edges": [{"from": f, "to": t, "port": 0} for f, t in ("xs", "ys", "sm")],
                   "variables": [{"name": "a", "value": 2}, {"name": "b", "value": 3}]}).summaries()
        assert r["m"]["literal"]["lines"] == r["s"]["literal"]["lines"] and "a^{2} + b^{2}" in r["m"]["literal"]["lines"][0]
