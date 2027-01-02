"""Règles apprises (rules.py) et calcul développé (derivation.py)."""
import json

import numpy as np
import pytest

from distgraph import (complex_normal, constant_modulus, detect, die, exponential, gamma, maximum, normal, uniform, variable)
from distgraph import rules
from distgraph.api import handle_json
from distgraph.derivation import NoDerivation, derive
from distgraph.engine import sample


def exact_and_right(rv):
    law = rv.law()
    assert law.exact
    x = np.sort(sample(200_000, rv, seed=4)[0])
    assert np.abs(law.cdf(x) - np.arange(1, len(x) + 1) / len(x)).max() < 0.0056
    assert law.mean == pytest.approx(x.mean(), abs=5 * x.std() / 447)
    assert law.std == pytest.approx(x.std(), rel=0.02)
    assert rv.formula() and rv.mean_formula()


@pytest.mark.parametrize("rv", [
    uniform(0, 1) + uniform(0, 1),
    uniform(-1, 3) + uniform(2, 2.5),
    uniform(0, 1) - uniform(0, 2),
    uniform(0, 1) + uniform(0, 1) + uniform(0, 1),
    uniform(0, 1).repeat(4, "sum"),
    uniform(0, 5) + uniform(0, 2) - uniform(0, 3),
    exponential(1) + exponential(3),
    exponential(1) - exponential(1),
    uniform(0, 1) + exponential(2),
    5 - uniform(0, 1) - exponential(2),
    gamma(2, 1) + exponential(3),
    2 * (uniform(0, 1) + exponential(2)) + 1,
    uniform(0, 2) * uniform(0, 3),
    uniform(1, 2) * uniform(1, 3),
    uniform(1, 2) * uniform(0, 1),
])
def test_shipped_rules(rv):
    exact_and_right(rv)


def test_comparison_uses_the_difference():
    assert (exponential(1) > exponential(3)).law().mean == pytest.approx(0.25)
    assert (uniform(0, 1) > exponential(1)).law().mean == pytest.approx(np.exp(-1))


def test_rules_need_independence():
    x = uniform(0, 1)
    linked = x + x * uniform(0, 1)
    assert linked.formula() is None and linked.mean() == pytest.approx(.75, abs=.001)
    y = exponential(1)
    twice = (y + exponential(2)) + y
    assert twice.formula() is None and twice.mean() == pytest.approx(4, abs=.002)


def test_close_parameters_are_not_trusted():
    law = (exponential(1) + exponential(1 + 1e-9)).law()
    assert not law.exact or law.cdf(2) == pytest.approx(1 - 3 * np.exp(-2), abs=1e-4)


def test_conditions_and_unsafe_text():
    rule = next(r for r in rules.table()["U U"] if ["a - b", 1] in r["conditions"])
    assert rules.holds(rule, {"a": 2, "b": 1}) and not rules.holds(rule, {"a": 1, "b": 1})
    for text in ("__import__('os')", "a.real", "(lambda: 1)()", "exp.__class__", "[1][0]"):
        with pytest.raises(ValueError):
            rules.compute(text, {"a": 1.0})


def test_learning_is_kept_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(rules, "store", None)
    monkeypatch.setattr(rules, "failed", set())
    monkeypatch.setattr(rules, "_rules", {})
    path = tmp_path / "sub" / "regles.json"
    rules.load(path)
    rv = uniform(0, 1) + exponential(2)
    assert rv.law().exact and rv.law().rule is None          # une intégrale, en attendant la densité écrite
    body = {"key": "U G1", "values": [1, 2]}
    assert json.loads(handle_json("/api/learn", json.dumps(body))) == {"ok": {"learned": True, "push": False}}
    exact_and_right(uniform(0, 1) + exponential(2))
    assert (uniform(0, 1) + exponential(2)).law().rule
    monkeypatch.setattr(rules, "_rules", {})
    rules.load(path)
    assert (uniform(0, 1) + exponential(2)).law().rule
    path.write_text("abîmé")
    rules.load(path)


@pytest.mark.parametrize("rule", rules._read(rules.SHIPPED), ids=lambda r: r["key"].replace(" ", "_"))
def test_every_shipped_rule(rule):
    """Aussi pour les règles apprises en local puis poussées : le site n'est publié que si elles sont justes."""
    assert rules.holds(rule, dict(zip(rules.LETTERS, rule["example"])))
    assert rules.verified(rule, rule["example"])


def test_checkout_receives_the_rules(tmp_path, monkeypatch):
    shipped, home = tmp_path / "src" / "distgraph" / "regles.json", tmp_path / "home.json"
    old, new, waiting = rules._read(rules.SHIPPED)[:3]
    rules.write(shipped, [old])
    rules.write(home, [old, waiting])
    monkeypatch.setattr(rules, "store", None)
    monkeypatch.setattr(rules, "_rules", {})
    monkeypatch.setattr(rules, "SHIPPED", shipped)
    rules.open_store(home)
    assert rules.store is None or rules.store == home       # pas un dépôt git : dossier personnel
    (tmp_path / ".git").mkdir()
    (tmp_path / "pyproject.toml").touch()
    rules.open_store(home)
    rules.keep(new)
    rules.keep(new)
    assert rules._read(shipped) == [old, waiting, new]


@pytest.mark.parametrize("body", [{"key": "Z", "values": [1]}, {"key": "U U", "values": [1]}, {"key": "U U", "values": [1, -1]},
                                  {"key": "U", "values": [1, 2]}, {"key": "U U", "values": ["x", 1]}])
def test_learn_refuses_nonsense(body):
    assert "error" in json.loads(handle_json("/api/learn", json.dumps(body)))


s, a = variable("sigma", 0.7), variable("A", 1.5)


@pytest.mark.parametrize("rv, part", [
    (uniform(0, 1) + uniform(0, 1), "2 - z"),
    (exponential(s) + exponential(a), r"A + \sigma"),
    (exponential(s) > exponential(a), r"\frac{\sigma}{A + \sigma}"),
    (uniform(0, 1) * uniform(0, 1), r"\frac{7}{144}"),
    (complex_normal(0, s ** 2).abs2(), r"\frac{e^{- \frac{z}{\sigma^{2}}}}{\sigma^{2}}"),
    (detect(complex_normal(0, s ** 2).abs2(), complex_normal(0, s ** 2 + a ** 2).abs2(), 0.001), r"1000^{- \frac{\sigma^{2}}{A^{2} + \sigma^{2}}}"),
    (detect(complex_normal(0, s ** 2).abs2(), (constant_modulus(a) + complex_normal(0, s ** 2)).abs2(), 0.001), r"Q_1\left(\frac{\sqrt{2} A}{\sigma}"),
    ((constant_modulus(a) + complex_normal(0, s ** 2)).abs2(), r"A^{2} + \sigma^{2}"),
    (abs(constant_modulus(a) + complex_normal(0, 1) + complex_normal(0, 2)), "loi de Rice"),
    (abs(complex_normal(2, 1)), "loi de Rice"),
    (die().repeat(4, "sum_top", 3), r"\frac{15869}{1296}"),
    (normal(1, 2).apply("square"), r"\text{Var}"),
])
def test_derivation(rv, part):
    out = derive(rv)
    assert part in json.dumps(out["steps"], ensure_ascii=False).replace("\\\\", "\\")
    assert "accord" in out["check"]


def test_derivation_refusals():
    x = uniform(0, 1)
    for rv in (exponential(1) * exponential(1), x + maximum(x, uniform(0, 1))):
        with pytest.raises(NoDerivation):
            rv.derivation()


def test_api_marks_what_can_be_learned():
    def node(i, kind, **params):
        return {"id": i, "type": kind, "name": i, "params": params}
    four = [node(f"u{k}", "uniform", a=0, b=k) for k in (1, 2.2, 3.1, 4.7)]
    graph = {"nodes": [*four, node("s", "add")], "edges": [{"from": n["id"], "to": "s", "port": 0} for n in four]}
    r = json.loads(handle_json("/api/evaluate", json.dumps({"graph": graph})))["ok"]["results"]["s"]
    assert r["exact"] and r["learn"] == {"key": "U U U U", "values": [4.7, 3.1, 2.2, 1]}
    graph["edges"] = graph["edges"][:2]
    out = json.loads(handle_json("/api/derive", json.dumps({"graph": graph, "node": "s"})))["ok"]
    assert out["steps"][0]["title"] == "Lois de départ"
