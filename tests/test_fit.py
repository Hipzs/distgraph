"""Import de mesures : lecture du CSV et choix de la loi."""
import numpy as np
import pytest

from distgraph.blocks import BLOCKS
from distgraph.fit import fit, read_columns
from distgraph.graph import Graph

R = np.random.default_rng(1)


@pytest.mark.parametrize("text, want", [
    ("a;b\n1,5;2\n2,5;3\n", {"a": [1.5, 2.5], "b": [2, 3]}),
    ("a,b\n1.5,2\n2.5,3\n", {"a": [1.5, 2.5], "b": [2, 3]}),
    ("1.5\n2.5\n3\n", {"Colonne 1": [1.5, 2.5, 3]}),
    ("mesure\n1,5\n2,5\n", {"mesure": [1.5, 2.5]}),
    ("\ufeffx\ty\r\n1\t2\r\n3\t4\r\n", {"x": [1, 3], "y": [2, 4]}),
    ("jour,x\nlundi,1\nmardi,2\n", {"x": [1, 2]}),
    ("x,x\n1,2\n3,4\n", {"x": [1, 3], "x (bis)": [2, 4]}),
])
def test_reading(text, want):
    assert read_columns(text)[0] == want


def test_missing_cells_are_counted():
    columns, lost = read_columns("x\n1\nN/A\n2\n\n3\n")
    assert columns == {"x": [1, 2, 3]} and lost == {"x": 1}


@pytest.mark.parametrize("kind, values, near", [
    ("normal", R.normal(3, 2, 4000), {"mu": 3, "sigma": 2}),
    ("exponential", R.exponential(4, 4000), {"mean": 4}),
    ("gamma", R.gamma(5, 2, 4000), {"shape": 5, "scale": 2}),
    ("lognormal", R.lognormal(1, .6, 4000), {"mu": 1, "sigma": .6}),
    ("student", 2 + R.standard_t(3, 4000), {"df": 3, "loc": 2, "scale": 1}),
    ("weibull", 3 * R.weibull(3.5, 4000), {"shape": 3.5, "scale": 3}),
    ("rayleigh", R.rayleigh(2, 4000), {"power": 8}),
    ("uniform", R.uniform(-1, 4, 4000), {"a": -1, "b": 4}),
    ("beta", R.beta(2, 5, 4000), {"a": 2, "b": 5}),
    ("poisson", R.poisson(6, 4000), {"lam": 6}),
    ("binomial", R.binomial(12, .4, 4000), {"n": 12, "p": .4}),
    ("die", R.integers(1, 9, 4000), {"sides": 8}),
    ("bernoulli", R.integers(0, 2, 4000), {"p": .5}),
])
def test_finds_the_law(kind, values, near):
    out = fit("x\n" + "\n".join(map(repr, values.tolist())))
    best = out["fits"][0]
    assert best["type"] == kind and best["gap"] < out["chance"]
    for k, v in near.items():
        assert best["params"][k] == pytest.approx(v, rel=.12)
    for f in out["fits"]:           # chaque proposition fait un bloc valide
        assert set(f["params"]) <= {p.name for p in BLOCKS[f["type"]].params}
        Graph({"nodes": [{"id": "n1", "type": f["type"], "name": "x", "params": f["params"]}]})["x"].mean()


def test_table_keeps_the_measures():
    out = fit("3\n5\n5\n8\n5\n")
    g = Graph({"nodes": [{"id": "n1", "type": "table", "name": "x", "params": {"table": out["table"]}}]})
    assert g["x"].mean() == pytest.approx(5.2)


@pytest.mark.parametrize("text, message", [("", "vide"), ("a,b\nx,y\n", "Aucune colonne"), ("1\n2\n3\n", "au moins 5")])
def test_clear_refusals(text, message):
    with pytest.raises(ValueError, match=message):
        fit(text)


def test_constant_and_bad_fit():
    assert fit("7\n" * 6)["fits"][0]["type"] == "constant"
    two = np.concatenate([R.normal(-10, 1, 1000), R.normal(10, 1, 1000)])
    out = fit("\n".join(map(repr, two.tolist())))
    assert min(f["gap"] for f in out["fits"]) > out["chance"]


def test_lives_still_running_count():
    x = 100 * R.weibull(2, 400)
    out = fit("\n".join(f"{v:.6g}" if v < 90 else "90+" for v in x))
    best = next(f for f in out["fits"] if f["type"] == "weibull")
    assert out["late"] > 100 and best["params"]["scale"] == pytest.approx(100, rel=.1) and best["params"]["shape"] == pytest.approx(2, rel=.2)
    assert out["fits"][0]["gap"] < out["chance"] and sum(out["hist"]["y"]) * out["hist"]["width"] < .7


def test_yearly_maxima():
    x = R.gumbel(100, 20, 4000)
    best = fit("\n".join(map(repr, x.tolist())))["fits"][0]
    assert best["type"] == "extreme" and best["params"]["loc"] == pytest.approx(100, rel=.03) and abs(best["params"]["shape"]) < .05


def test_big_files_are_summed_up():
    x = R.normal(5, 2, 3000)
    out = fit("\n".join(map(repr, x.tolist())))
    g = Graph({"nodes": [{"id": "n1", "type": "table", "name": "x", "params": {"table": out["table"]}}]})
    assert out["summary"] == 1000 and g["x"].mean() == pytest.approx(x.mean(), rel=.01)
