"""Tableaux de données et modèles (learning.py), face à SciPy et à des calculs refaits ici."""
import numpy as np
import pytest
from scipy import optimize, stats
from scipy.special import expit

from distgraph import bayes_class, bootstrap, data_table, from_scipy, gamma, hidden_groups, linear_fit, logistic_fit, model_quality
from distgraph.graph import Graph

R = np.random.default_rng(3)


def table(names, *columns):
    return data_table(" ; ".join(names) + "\n" + "\n".join(" ; ".join(str(v) for v in row) for row in zip(*columns)))


def run(type, params, data=None):
    g = {"nodes": [{"id": "d", "type": "dataset", "name": "d", "params": {} if data is None else {"data": data}}, {"id": "x", "type": type, "name": "x", "params": params}], "edges": [{"from": "d", "to": "x", "port": 0}]}
    return Graph(g).summaries()["x"]


def test_reading_a_table():
    t = data_table("Nom,Âge,Note\nLéa,12,1.5\nTom,13,\nZoé,14,2.5\n").params["spec"]
    assert [c.name for c in t.columns] == ["Nom", "Âge", "Note"] and t.n == 2 and t.lost == 1
    assert data_table("a;b\n1,5;x\n2,5;y").params["spec"].columns[0].x.tolist() == [1.5, 2.5]
    one = data_table("Taille\n1,5\n2\n4")
    assert one.dim == 1 and one[0].mean() == pytest.approx(2.5)
    for bad in ("", "a;b", "a;b\n1;", "a\n" + "\n".join("1" * 5001)):
        with pytest.raises(ValueError):
            data_table(bad)


def test_a_table_is_a_random_row():
    t = data_table("x;y\n1;10\n2;20\n3;30")
    assert t[0].exact and t[1].mean() == pytest.approx(20)
    x, y = t[0], t[1]
    assert (y - 10 * x).std() == pytest.approx(0, abs=1e-12)          # la même ligne des deux côtés


def test_line_matches_the_textbook():
    a, b = R.normal(0, 2, 40), R.uniform(0, 5, 40)
    y = 3 + 2 * a - b + R.normal(0, .7, 40)
    t = table(["a", "b", "y"], a, b, y)
    X = np.column_stack([np.ones(40), a, b])
    beta, inner = np.linalg.lstsq(X, y, rcond=None)[0], np.linalg.inv(X.T @ X)
    s, x = np.sqrt(((y - X @ beta) ** 2).sum() / 37), np.array([1, .5, 2])
    for give, extra in (("next", 1), ("mean", 0)):
        law = linear_fit(t, "y", at=["0,5", 2], give=give)
        assert law.exact and law.mean() == pytest.approx(x @ beta)
        assert law.quantile(.975) == pytest.approx(x @ beta + stats.t.ppf(.975, 37) * s * np.sqrt(extra + x @ inner @ x), rel=1e-6)
    simple = linear_fit(t, "y", using="a", at=[1]).params["spec"].report([], None)
    fit = stats.linregress(a, y)
    assert next(p["table"]["rows"] for p in simple if "table" in p)[1][1] == f"{fit.slope:.4g}".replace(".", ",")


def test_the_interval_keeps_its_promise():
    inside = 0
    for _ in range(300):
        x = R.uniform(0, 10, 12)
        law = linear_fit(table(["x", "y"], x, 1 + 2 * x + R.normal(0, 3, 12)), "y", at=[4])
        lo, hi = law.quantile(.1), law.quantile(.9)
        inside += lo <= 9 + R.normal(0, 3) <= hi
    assert inside / 300 == pytest.approx(.8, abs=.07)


def test_words_become_columns():
    t = data_table("ville;prix\nA;10\nA;12\nB;20\nB;22\nC;31\nC;29\nA;11")
    assert linear_fit(t, "prix", at=["B"]).mean() == pytest.approx(21)
    with pytest.raises(ValueError, match="n'a jamais valu"):
        linear_fit(t, "prix", at=["Paris"])


def test_logistic_is_the_most_likely_curve():
    x = R.normal(0, 1, 80)
    y = R.random(80) < expit(.5 + 1.5 * x)
    t = table(["x", "ok"], x, np.where(y, "oui", "non"))
    a, b = optimize.minimize(lambda c: np.logaddexp(0, np.where(y, -1, 1) * (c[0] + c[1] * x)).sum(), [0, 0], tol=1e-12).x
    law = logistic_fit(t, at=[.7])
    assert law.exact and law.mean() == pytest.approx(expit(a + .7 * b), rel=1e-4)
    assert logistic_fit(t, at=[.7], wanted="non").mean() == pytest.approx(1 - law.mean())


def test_separated_answers_stay_modest():
    r = run("logistic", {"at": "9"}, "x;ok\n" + "\n".join(f"{k};{'oui' if k > 5 else 'non'}" for k in range(1, 11)))
    assert .8 < r["mean"] < .9999 and any("sépare parfaitement" in p.get("text", "") for p in r["report"])


def test_naive_bayes_by_hand():
    rows = [("oui", "spam")] * 6 + [("non", "spam")] * 2 + [("oui", "ok")] * 1 + [("non", "ok")] * 11
    t = table(["promo", "type"], *zip(*rows))
    spam, ok = 8 / 20 * 7 / 10, 12 / 20 * 2 / 14          # chaque mot est compté une fois de plus
    assert bayes_class(t, at=["oui"], wanted="spam").mean() == pytest.approx(spam / (spam + ok))
    three = data_table("p;f\n" + "\n".join(f"{v};{k}" for k, m in (("a", 1), ("b", 5), ("c", 9)) for v in (m - .5, m, m + .5)))
    total = sum(bayes_class(three, at=[4], wanted=k).mean() for k in "abc")
    assert total == pytest.approx(1) and bayes_class(three, at=[5], wanted="b").mean() > .99


def test_hidden_groups_are_found():
    x = np.concatenate([R.normal(0, 1, 300), R.normal(8, 2, 100)])
    spec = hidden_groups(table(["v"], x)).params["spec"]
    assert len(spec.w) == 2 and spec.w[0] == pytest.approx(.75, abs=.04) and spec.m == pytest.approx([0, 8], abs=.6)
    law = hidden_groups(table(["v"], x))
    assert law.mean() == pytest.approx(x.mean(), abs=1e-3) and law.std() == pytest.approx(x.std(), rel=.01)
    assert len(hidden_groups(table(["v"], R.normal(0, 1, 300))).params["spec"].w) == 1
    assert len(hidden_groups(table(["v"], x), groups=3).params["spec"].w) == 3


def test_bootstrap_spread():
    x, z = R.exponential(2, 60), R.normal(0, 1, 60)
    t = table(["x", "z"], x, z)
    b = bootstrap(t, "x")
    assert not b.exact and b.mean() == pytest.approx(x.mean(), rel=.01) and b.std() == pytest.approx(x.std() / 60 ** .5, rel=.02)
    ours, theirs = bootstrap(t, "x", "median"), stats.bootstrap((x,), np.median, n_resamples=9999, random_state=1).standard_error
    assert ours.std() == pytest.approx(theirs, rel=.05)
    assert abs(bootstrap(t, "x", "corr", "z").mean() - np.corrcoef(x, z)[0, 1]) < .03


def test_quality_does_not_cheat():
    # Des réponses au hasard : un modèle honnête ne fait pas mieux que le hasard.
    t = table(["a", "b", "c", "ok"], *R.normal(0, 1, (3, 200)), R.choice(["oui", "non"], 200))
    for model in ("logistic", "bayes"):
        assert model_quality(t, model=model).mean() == pytest.approx(.5, abs=.12)
    x = R.uniform(0, 10, 200)
    y = 2 * x + R.normal(0, 1, 200)
    q = model_quality(table(["x", "y"], x, y))
    assert q.exact and q.mean() == pytest.approx(np.sqrt(2 / np.pi), abs=.12)          # E|N(0, 1)|
    noise = run("quality", {}, "a;b\n" + "\n".join(f"{u};{v}" for u, v in R.normal(0, 1, (30, 2))))
    assert any("n'apprend rien" in p.get("text", "") for p in noise["report"])


def test_the_roc_area_is_a_count_of_pairs():
    x = np.round(R.normal(0, 1, 60), 1)
    y = R.random(60) < expit(x)
    spec = model_quality(table(["x", "ok"], x, np.where(y, "oui", "non"))).params["spec"]
    p, real = spec.chance[:, spec.kinds.index("oui")], spec.words == "oui"
    pairs = (p[real, None] > p[~real]).mean() + (p[real, None] == p[~real]).mean() / 2
    text = next(q["text"] for q in spec.report([], None) if q.get("text", "").startswith("Aire"))
    assert f"{pairs:.4g}".replace(".", ",") in text


@pytest.mark.parametrize("type, params, says", [
    ("regression", {"target": "Prx"}, "Colonnes : Surface"), ("regression", {"target": "Vendu vite"}, "il faut des nombres"), ("logistic", {"target": "Prix"}, "deux réponses"),
    ("regression", {"at": "90"}, "il en faut 3, dans cet ordre"), ("regression", {"using": "Prix", "target": "Prix"}, "ne peut pas servir"), ("groups", {"groups": 4}, "au moins 20"), ("bootstrap", {"what": "corr", "column": "Prix", "other": "Prix"}, "deuxième colonne")])
def test_mistakes_are_explained(type, params, says):
    assert says in run(type, params)["error"]


def test_twin_columns_are_refused():
    r = run("regression", {"target": "y"}, "a;b;y\n" + "\n".join(f"{k};{2 * k};{k * k % 7}" for k in range(12)))
    assert "la même chose" in r["error"]


def test_only_a_table_can_teach():
    g = Graph({"nodes": [{"id": "a", "type": "die", "name": "a"}, {"id": "x", "type": "regression", "name": "x"}], "edges": [{"from": "a", "to": "x", "port": 0}]})
    assert "Tableau de données" in g.summaries()["x"]["error"]


def test_a_variable_can_be_the_known_value():
    g = {"variables": [{"name": "m2", "value": 90}], "nodes": [{"id": "d", "type": "dataset", "name": "d"}, {"id": "x", "type": "regression", "name": "x", "params": {"target": "Prix", "using": "Surface", "at": "m2"}}], "edges": [{"from": "d", "to": "x", "port": 0}]}
    assert Graph(g).summaries()["x"]["mean"] == pytest.approx(264.3475, abs=1e-3)
    scope = {}
    exec(Graph(g).to_python(), scope)
    assert scope["x"].mean() == pytest.approx(264.3475, abs=1e-3)


def test_the_page_reads_columns_like_python(tmp_path):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    if not shutil.which("node"):
        pytest.skip("node absent")
    from distgraph.blocks import HOMES
    js = (Path(__file__).parent.parent / "src/distgraph/static/table.js").as_uri()
    texts = [HOMES, "a,b\n1.5,x\n2.5,y\n3,x", "v\n1,5\n2,5\n4", 'n;"a;b"\n"x ""y""";2\nz;3', "1;2\n3;4\n5;6", "o\toui\n1\toui\n0\tnon"]
    out = subprocess.run(["node", "--input-type=module", "-e", f"import {{ columnsOf }} from {json.dumps(js)}; console.log(JSON.stringify({json.dumps(texts)}.map(columnsOf)))"], capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    for text, cols in zip(texts, json.loads(out.stdout)):
        ours = data_table(text).params["spec"].columns
        assert [c["name"] for c in cols] == [c.name for c in ours]
        assert [c["words"] for c in cols] == [c.levels for c in ours]


def test_the_three_new_laws():
    for kind, params, law in (("geometric", {"p": .2}, stats.geom(.2)), ("hypergeometric", {"size": 52, "good": 4, "n": 5}, stats.hypergeom(52, 4, 5)), ("chi2", {"df": 3}, stats.chi2(3))):
        r = Graph({"nodes": [{"id": "x", "type": kind, "name": "x", "params": params}, {"id": "c", "type": "compare", "name": "c", "params": {"op": ">=", "value": 3}}], "edges": [{"from": "x", "to": "c", "port": 0}]}).summaries()
        assert r["x"]["exact"] and r["x"]["mean"] == pytest.approx(law.mean()) and r["x"]["std"] == pytest.approx(law.std())
        assert r["c"]["mean"] == pytest.approx(law.sf(2) if kind != "chi2" else law.sf(3))
    assert (from_scipy(stats.geom(.5)) > 60).mean() == pytest.approx(.5 ** 60, rel=1e-6)
    assert gamma(1.5, 2).quantile(.95) == pytest.approx(stats.chi2(3).ppf(.95), rel=1e-6)
    bad = Graph({"nodes": [{"id": "x", "type": "hypergeometric", "name": "x", "params": {"size": 5, "good": 9, "n": 2}}], "edges": []}).summaries()["x"]
    assert "plus de bons" in bad["error"]


def test_a_large_table_says_its_limit():
    r = run("bootstrap", {}, "v\n" + "\n".join(f"{v:.3f}" for v in R.normal(0, 1, 3000)))
    assert any("5000 essais" in p.get("text", "") for p in r["report"])
