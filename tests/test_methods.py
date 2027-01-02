"""La condition écrite en clair, et « Comment c'est calculé » (methods.py)."""
import mpmath
import numpy as np
import pytest

from distgraph.graph import Graph


def run(nodes, wires, block="g"):
    """nodes : {id: (type, nom, réglages)} ; wires : « x>g:0 »."""
    edges = [dict(zip(("from", "to"), w.split(":")[0].split(">")), port=int(w.split(":")[1])) for w in wires.split()]
    return Graph({"nodes": [{"id": i, "type": t, "name": n, "params": p} for i, (t, n, p) in nodes.items()], "edges": edges}).summaries(plain=True)[block]


X, Y = ("normal", "Attente", {"mu": 10, "sigma": 2}), ("normal", "Bruit", {})
titles = lambda r: [s["title"] for s in r.get("method", [])]
text = lambda r: " ".join(line for s in r["method"] for line in s["lines"])


@pytest.mark.parametrize("params, said", [({"op": ">", "value": 11}, "X > 11"), ({"op": "<=", "value": 9}, r"X \le 9"), ({"op": "in", "value": 9, "high": 12}, r"9 \le X \le 12"),
                                          ({"op": "out", "value": 9, "high": 12}, r"X < 9 \text{ ou } X > 12")])
def test_the_condition_is_spelled_out(params, said):
    r = run({"x": X, "g": ("conditional", "g", params)}, "x>g:0")
    assert r["formula"][0].startswith(rf"f(x \mid {said}) = ") and rf"E[X \mid {said}]" in r["expectation"] and not any("C" in f for f in r["formula"])


def test_another_block_is_called_by_its_name():
    r = run({"x": X, "y": Y, "s": ("add", "Total {1}", {}), "g": ("conditional", "g", {"op": ">", "value": 12})}, "x>s:0 y>s:0 x>g:0 s>g:1")
    assert r"\mid \text{Total  1} > 12)" in r["formula"][0]           # une accolade du nom ne casse pas la formule
    assert titles(r) == ["Probabilité de la condition", "Formule de Bayes", "Moyenne"]


def test_a_long_condition_keeps_a_letter_and_its_meaning():
    r = run({"x": X, "a": ("compare", "a", {"op": ">", "value": 8}), "y": ("normal", "Une température très longue", {}), "b": ("compare", "b", {"op": ">", "value": 0}),
             "l": ("logic", "l", {"op": "and"}), "g": ("given", "g", {})}, "x>a:0 y>b:0 a>l:0 b>l:0 x>g:0 l>g:1")
    assert r"\mid C" in r["formula"][0] and r["formula"][-1] == r"C \text{ : } X > 8 \text{ et } \text{Une température très longue} > 0"


def test_bayes_and_the_integral_are_written():
    r = run({"x": X, "g": ("conditional", "g", {"op": ">", "value": 11})}, "x>g:0")
    assert titles(r) == ["Probabilité de la condition", "Formule de Bayes", "Résultat", "Moyenne"]
    assert r"P(X > 11) = \int_{11}^{+\infty} f_X(x) \, dx = 1-\Phi\left(\frac{11-10}{2}\right) \approx 0{,}3085" in text(r)
    assert r"\frac{P(X > 11 \mid X=x) \, f_X(x)}{P(X > 11)}" in text(r)


@pytest.mark.parametrize("nodes, wires, first, piece", [
    ({"x": X, "y": Y, "g": ("add", "g", {})}, "x>g:0 y>g:0", "Convolution", r"\sigma^2 = \sigma_X^2 + \sigma_Y^2 = 5"),
    ({"x": X, "y": ("exponential", "y", {}), "g": ("mul", "g", {})}, "x>g:0 y>g:0", "Intégrale du produit", r"\int \frac{1}{|x|}"),
    ({"x": ("exponential", "x", {}), "g": ("affine", "g", {"a": 3, "b": 1})}, "x>g:0", "Changement de variable", r"f_Y(y) = \frac{1}{3} f_X\left(\frac{y-1}{3}\right)"),
    ({"x": X, "g": ("compare", "g", {"op": "<", "value": 9})}, "x>g:0", "Intégrale", r"\int_{-\infty}^{9} f_A(x) \, dx"),
    ({"x": X, "y": Y, "s": ("add", "s", {}), "g": ("sub", "g", {})}, "x>s:0 y>s:0 s>g:0 x>g:1", "Combinaison de lois normales", r"\text{Cov}(X,Y) = 1"),
    ({"x": X, "g": ("repeat", "g", {"n": 5, "agg": "max"})}, "x>g:0", "Tirages indépendants", "F_X(x)^{5}"),
])
def test_each_operation_names_its_rule(nodes, wires, first, piece):
    r = run(nodes, wires)
    assert titles(r)[0] == first and piece in text(r)


def test_nothing_is_claimed_for_a_starting_law_or_a_simulation():
    assert not titles(run({"g": X}, ""))
    r = run({"x": X, "q": ("apply", "q", {"f": "exp"}), "g": ("add", "g", {})}, "x>q:0 x>g:0 q>g:0")
    assert r["exact"] and r["numeric"] and titles(r) == ["Retour aux tirages de départ", "Découpage en cases", "Addition"]
    many = {c: ("normal", c, {}) for c in "abc"} | {"p" + c: ("mul", "p" + c, {}) for c in "abc"}
    r = run({"x": X, **many, "g": ("add", "g", {})}, " ".join(f"x>p{c}:0 {c}>p{c}:0 p{c}>g:0" for c in "abc"))
    assert not r["exact"] and not titles(r)


# --- très loin dans la queue -------------------------------------------------
@pytest.mark.parametrize("kind, params, op, value, mean, log10", [
    ("normal", {}, ">", 45, 45.0222003283436, -441.7756796), ("normal", {"mu": 10, "sigma": 2}, "<", -90, -90.0399680638, -544.9663359),
    ("exponential", {"mean": 6}, ">", 5000, 5006, -5000 / 6 / np.log(10)), ("weibull", {"shape": 2, "scale": 1}, ">", 100, 100.0049997500375, -4342.944819),
    ("gamma", {"shape": 2.5, "scale": 2}, ">", 3000, 3002.00199933267, -646.8007879),
    ("poisson", {"lam": 4}, ">", 40, None, float(mpmath.log10(mpmath.nsum(lambda n: mpmath.exp(-4) * mpmath.mpf(4) ** n / mpmath.factorial(n), [41, 200])))),
    ("geometric", {"p": .2}, ">", 500, 505, 500 * np.log10(.8))])
def test_a_far_threshold_still_works(kind, params, op, value, mean, log10):
    g = Graph({"nodes": [{"id": "x", "type": kind, "name": "X", "params": params}, {"id": "g", "type": "conditional", "name": "g", "params": {"op": op, "value": value}}], "edges": [{"from": "x", "to": "g", "port": 0}]})
    r = g.summaries(plain=True)["g"]
    assert r["exact"] and (mean is None or r["mean"] == pytest.approx(mean, rel=1e-11)) and "10^{" in r["formula"][0] + " ".join(r["formula"]) + "10^{" * (kind == "exponential")
    p = next(iter(g.solver.how.values()))[2]
    assert getattr(p, "log10", None) or np.log10(p) == pytest.approx(log10, abs=1e-6)
    assert not hasattr(p, "log10") or p.log10 == pytest.approx(log10, abs=1e-6)


@pytest.mark.parametrize("kind, params, value, said", [("uniform", {"a": 0, "b": 15}, 20, "X va de 0 à 15"), ("die", {}, 6, "X va de 1 à 6"), ("binomial", {"n": 10, "p": .5}, 10, "X va de 0 à 10")])
def test_an_impossible_condition_says_why(kind, params, value, said):
    assert said in run({"x": (kind, "x", params), "g": ("conditional", "g", {"op": ">", "value": value})}, "x>g:0")["error"]


# --- avec les lettres des variables ------------------------------------------
def letters(kind, params, op, k=11, high=13):
    data = {"nodes": [{"id": "x", "type": kind, "name": "X", "params": params}, {"id": "g", "type": "conditional", "name": "g", "params": {"op": op, "value": "k", "high": "q"}}],
            "edges": [{"from": "x", "to": "g", "port": 0}], "variables": [{"name": n, "value": v} for n, v in (("m", 10), ("d", 2), ("k", k), ("q", high))]}
    return Graph(data).summaries()["g"]


@pytest.mark.parametrize("kind, params, op, first", [
    ("normal", {"mu": "m", "sigma": "d"}, ">", r"f(x \mid X > k) = \frac{1}{\left(1-\Phi\left(\frac{k-m}{d}\right)\right) \cdot d \sqrt{2\pi}} e^{-\frac{\left(x-m\right)^{2}}{2 d^{2}}},\; x > k"),
    ("normal", {"mu": "m", "sigma": "d"}, "in", r"f(x \mid k \le X \le q) = \frac{1}{\left(\Phi\left(\frac{q-m}{d}\right)-\Phi\left(\frac{k-m}{d}\right)\right) \cdot d \sqrt{2\pi}}"),
    ("exponential", {"mean": "m"}, ">", r"f(x \mid X > k) = \frac{1}{m} e^{-\frac{x-k}{m}},\; x > k"),
    ("uniform", {"a": "d", "b": "q"}, ">", r"X \mid X > k \sim \mathcal{U}\left(k,\, q\right)"),
    ("student", {"df": 3}, ">", r"f(x \mid X > k) = \frac{1}{P(X > k)} \cdot 0{,}3676 \left(1+\frac{x^{2}}{3}\right)^{-2},\; x > k"),
    ("normal", {"mu": "m", "sigma": "d"}, "==", r"X \mid X = k \; = k")])
def test_the_conditional_formula_keeps_the_letters(kind, params, op, first):
    assert letters(kind, params, op)["literal"]["lines"][0].startswith(first)


def test_the_letters_survive_a_far_threshold():
    r = letters("normal", {"mu": "m", "sigma": "d"}, ">", k=200)
    assert r"\approx 7{,}401 \cdot 10^{-1963}" in r["literal"]["lines"][1] and r["expected"]["tex"] and r["expected"]["value"] == pytest.approx(r["mean"], rel=1e-9)


def steps(nodes, wires, k=11):
    data = {"nodes": [{"id": i, "type": t, "name": n, "params": p} for i, (t, n, p) in nodes.items()], "edges": [dict(zip(("from", "to"), w.split(":")[0].split(">")), port=int(w.split(":")[1])) for w in wires.split()],
            "variables": [{"name": n, "value": v} for n, v in (("m", 10), ("d", 2), ("k", k), ("q", 13), ("n", 5), ("p", .05))]}
    return text(Graph(data).summaries()["g"])


Z, W = ("normal", "Attente", {"mu": "m", "sigma": "d"}), ("exponential", "x", {"mean": "m"})


@pytest.mark.parametrize("nodes, wires, piece", [
    ({"x": Z, "g": ("conditional", "g", {"op": ">", "value": "k"})}, "x>g:0", r"P(X > k) = \int_{k}^{+\infty} f_X(x) \, dx = 1-\Phi\left(\frac{k-m}{d}\right) \approx 0{,}3085"),
    ({"x": Z, "g": ("conditional", "g", {"op": "out", "value": "k", "high": "q"})}, "x>g:0", r"\int_{-\infty}^{k} f_X(x) \, dx + \int_{q}^{+\infty} f_X(x) \, dx = 1-\Phi\left(\frac{q-m}{d}\right)+\Phi\left(\frac{k-m}{d}\right) \approx 0{,}7583"),
    ({"x": ("uniform", "x", {"a": "d", "b": "q"}), "g": ("conditional", "g", {"op": ">", "value": "k"})}, "x>g:0", r"\int_{k}^{q} f_X(x) \, dx = \frac{q-k}{q-d}"),
    ({"x": Z, "y": Y, "s": ("add", "Total", {}), "g": ("conditional", "g", {"op": ">", "value": "k"})}, "x>s:0 y>s:0 x>g:0 s>g:1", r"P(\text{Total} > k \mid X=x) = \Phi\left(x-k\right)"),
    ({"x": W, "g": ("affine", "g", {"a": "k", "b": "m"})}, "x>g:0", r"f_Y(y) = \frac{1}{k} f_X\left(\frac{y-m}{k}\right)"),
    ({"x": W, "g": ("affine", "g", {"a": "1/k", "b": 1})}, "x>g:0", r"f_Y(y) = k \, f_X\left(k \left(y-1\right)\right)"),
    ({"x": Z, "y": Y, "g": ("add", "g", {})}, "x>g:0 y>g:0", r"\sigma^2 = \sigma_X^2 + \sigma_Y^2 = d^{2} + 1 = 5"),
    ({"x": W, "g": ("repeat", "g", {"n": "n", "agg": "max"})}, "x>g:0", "F_X(x)^{n}"),
    ({"x": Z, "g": ("threshold", "g", {"p": "p"})}, "x>g:0", r"dx = p s = d \Phi^{-1}\left(1 - p\right) + m \approx 13{,}29"),
    ({"x": W, "g": ("compare", "g", {"op": "<", "value": "k"})}, "x>g:0", r"P = \int_{0}^{k} f_A(x) \, dx = 1-e^{- \frac{k}{m}} \approx 0{,}6671")])
def test_the_steps_keep_the_letters(nodes, wires, piece):
    assert piece in steps(nodes, wires)


def test_swapping_a_and_b_leaves_other_names_alone():
    r = run({"x": X, "g": ("compare", "g", {"op": "<", "value": 9})}, "x>g:0")
    assert "f_A(x)" in text(r)
    from distgraph.formulas import named
    assert named(Y and type("N", (), {"dim": 0, "inputs": (1,), "op": "gt"})(), [r"\mu_A + \text{Bruit} + A_{1}"], flipped=True) == [r"\mu_B + \text{Bruit} + A_{1}"]


# --- la moyenne avec les lettres ----------------------------------------------
B = ("normal", "Bruit", {"mu": 0, "sigma": "n"})
SUM = "x>s:0 y>s:0 x>g:0 s>g:1"


@pytest.mark.parametrize("nodes, wires, op, piece", [
    ({"x": Z}, "x>g:0", ">", r"E[X \mid X > k] = m + d \, \frac{\varphi\left(\frac{k-m}{d}\right)}{P(X > k)} \approx 12{,}28"),
    ({"x": Z}, "x>g:0", "<=", r"= m - d \, \frac{\varphi\left(\frac{k-m}{d}\right)}{P(X \le k)}"),
    ({"x": Z}, "x>g:0", "in", r"= m + d \, \frac{\varphi\left(\frac{k-m}{d}\right)-\varphi\left(\frac{q-m}{d}\right)}{P(k \le X \le q)}"),
    ({"x": Z}, "x>g:0", "out", r"= m + d \, \frac{\varphi\left(\frac{q-m}{d}\right)-\varphi\left(\frac{k-m}{d}\right)}{P("),
    ({"x": W}, "x>g:0", ">", r"= k + m = 21"),
    ({"x": W}, "x>g:0", "in", r"= m + \frac{k e^{- \frac{k}{m}}-q e^{- \frac{q}{m}}}{P("),
    ({"x": ("uniform", "x", {"a": "d", "b": "q"})}, "x>g:0", ">", r"= \frac{k + q}{2} = 12"),
    ({"x": ("gamma", "x", {"shape": "d", "scale": "n"})}, "x>g:0", "in", r"\frac{n}{\Gamma\left(d\right)} \, \frac{\Gamma\left(d + 1,\, \frac{k}{n}\right)-"),
    ({"x": ("weibull", "x", {"shape": "d", "scale": "m"})}, "x>g:0", "out", r"= m \, \frac{\gamma\left("),
    ({"x": ("rayleigh", "x", {"power": "m"})}, "x>g:0", "<=", r"= \sqrt{m} \, \frac{\gamma\left(\frac{3}{2},\, \frac{k^{2}}{m}\right)}{P("),
    ({"x": ("lognormal", "x", {"mu": "d", "sigma": 1})}, "x>g:0", ">", r"= e^{d + \frac{1}{2}} \, \frac{1-\Phi"),
    ({"x": Z, "y": B, "s": ("add", "Total", {})}, SUM, ">", r"= m + \frac{d^{2}}{\sqrt{d^{2} + n^{2}}} \, \frac{\varphi\left(\frac{k-m}{\sqrt{d^{2} + n^{2}}}\right)}{P(\text{Total} > k)}"),
    ({"x": Z, "y": B, "s": ("add", "Total", {})}, SUM, "in", r"{P(k \le \text{Total} \le q)}"),
    ({"x": Z, "y": B, "s": ("sub", "Total", {})}, "y>s:0 x>s:1 x>g:0 s>g:1", "<=", r"= m + \frac{d^{2}}{"),
    ({"x": Z, "y": B, "s": ("add", "Total", {})}, SUM, "==", r"E[D] = \frac{d^{2} k + m n^{2}}{d^{2} + n^{2}}")])
def test_the_conditional_mean_keeps_the_letters(nodes, wires, op, piece):
    nodes = {**nodes, "g": ("conditional", "g", {"op": op, "value": "k", "high": "q"})}
    data = {"nodes": [{"id": i, "type": t, "name": n, "params": p} for i, (t, n, p) in nodes.items()], "edges": [dict(zip(("from", "to"), w.split(":")[0].split(">")), port=int(w.split(":")[1])) for w in wires.split()],
            "variables": [{"name": n, "value": v} for n, v in (("m", 10), ("d", 2), ("k", 11), ("q", 13), ("n", 5))]}
    r = Graph(data).summaries()["g"]
    assert piece in text(r) and r["expected"]["tex"] and r["expected"]["value"] == pytest.approx(r["mean"], rel=1e-6)


def test_a_mean_without_a_known_formula_stays_a_number():
    r = letters("student", {"df": 1}, "in")
    assert r["expected"] == {"tex": None} and r"P(k \le X \le q) = F_{1}" in r["literal"]["lines"][1]


# --- lois à valeurs entières ----------------------------------------------------
def count(kind, params, op, k=3, high=5, **more):
    data = {"nodes": [{"id": "x", "type": kind, "name": "X", "params": params}, {"id": "g", "type": "conditional", "name": "g", "params": {"op": op, "value": "k", "high": "q"}}],
            "edges": [{"from": "x", "to": "g", "port": 0}], "variables": [{"name": n, "value": v} for n, v in {"m": 10, "n": 20, "p": .3, "k": k, "q": high, **more}.items()]}
    return Graph(data).summaries()["g"]


COUNTS = {"poisson": {"lam": "m"}, "binomial": {"n": "n", "p": "p"}, "geometric": {"p": "p"}}


@pytest.mark.parametrize("kind", COUNTS)
@pytest.mark.parametrize("op", [">", ">=", "<", "<=", "in", "out", "=="])
@pytest.mark.parametrize("k", [3, 2.5, 0, 1])
def test_the_mean_of_a_kept_count(kind, op, k):
    if op == "==" and k in (2.5, 0) or kind == "geometric" and (k, op) in ((1, "<"), (0, "<"), (0, "<=")) or op == "<" and k == 0:
        return          # condition impossible, ou hors de ces lois
    r = count(kind, COUNTS[kind], op, k)
    if r["expected"]["tex"] is None:          # la condition ne retire rien
        assert k <= 1 and op in (">", ">=", "in", "out")
    else:
        assert r["expected"]["value"] == pytest.approx(r["mean"], rel=1e-9) and "- i + n" not in str(r) and r"\left\lfloor" not in str(r["literal"])


@pytest.mark.parametrize("kind, op, k, tex, law", [
    ("poisson", ">", 3, r"m \, \frac{P(X \ge k)}{P(X > k)}", r"P(X=x \mid X > k) = \frac{1}{P(X > k)} \cdot \frac{m^{x}}{x!} e^{- m},\; x > k"),
    ("poisson", "in", 3, r"m \, \frac{P(k - 1 \le X \le q - 1)}{P(k \le X \le q)}", r"\sum_{i=k}^{q} \frac{m^{i}}{i!} e^{- m}"),
    ("poisson", ">", 2.5, r"m \, \frac{P(X \ge \lfloor k \rfloor)}{P(X > k)}", r"1-\sum_{i=0}^{\lfloor k \rfloor}"),
    ("binomial", ">", 3, r"n p \, \frac{P(Y \ge k)}{P(X > k)}", r"\sum_{i=k + 1}^{n} \binom{n}{i} p^{i} \cdot \left(1 - p\right)^{n-i}"),
    ("geometric", ">", 3, r"k + \frac{1}{p}", r"P(X=x \mid X > k) = p \cdot \left(1 - p\right)^{x-k-1},\; x > k"),
    ("geometric", "<", 3, r"\frac{1}{p} - \frac{\left(k - 1\right) \left(1 - p\right)^{k - 1}}{1-\left(1 - p\right)^{k - 1}}", r"P(X < k) = 1-\left(1 - p\right)^{k - 1}"),
    ("geometric", "==", 3, "k", r"X \mid X = k \; = k")])
def test_a_kept_count_is_written_with_the_letters(kind, op, k, tex, law):
    r = count(kind, COUNTS[kind], op, k)
    assert r["expected"]["tex"] == tex and law in " ".join(r["literal"]["lines"])
    if op != "==":
        assert r"\sum_x x \, P(X=x" in text(r) and law in text(r)
    assert (r"\lfloor k \rfloor \text{ : partie entière de } k" in r["expected"].get("note", "")) == (k == 2.5)
    assert (r["expected"].get("note") == r"Y \sim \mathcal{B}\left(n - 1,\, p\right)") == (kind == "binomial")


@pytest.mark.parametrize("kind, k, more", [("poisson", 100, {}), ("poisson", 400, {}), ("binomial", 900, {"n": 1000}), ("geometric", 5000, {})])
def test_a_far_count_keeps_its_letters(kind, k, more):
    r = count(kind, COUNTS[kind], ">", k, **more)
    assert r["expected"]["tex"] and r["expected"]["value"] == pytest.approx(r["mean"], rel=1e-9)


@pytest.mark.parametrize("kind, line, mean", [("poisson", r"X \sim \mathcal{P}\left(m\right)", "m"), ("binomial", r"X \sim \mathcal{B}\left(n,\, p\right)", "n p"), ("geometric", r"X \sim \mathcal{G}\left(p\right)", r"\frac{1}{p}")])
def test_a_count_shows_its_letters(kind, line, mean):
    r = Graph({"nodes": [{"id": "x", "type": kind, "name": "X", "params": COUNTS[kind]}], "edges": [], "variables": [{"name": n, "value": v} for n, v in (("m", 10), ("n", 20), ("p", .3))]}).summaries()["x"]
    assert r["literal"]["lines"][0] == line and r["expected"]["tex"] == mean


# --- dé, Student, bêta -------------------------------------------------------------
OTHERS = {"die": {"sides": "n"}, "student": {"df": "v", "loc": "m", "scale": "p"}, "beta": {"a": "m", "b": "v"}}


@pytest.mark.parametrize("op", [">", ">=", "<", "<=", "in", "out"])
@pytest.mark.parametrize("kind, v, k, high", [("die", 3, 3, 5), ("die", 3, 2.5, 5), ("student", 3, 9, 11), ("student", 2, 9, 11), ("student", 4.5, 10.5, 40), ("beta", 3, .3, .6), ("beta", 1, .3, .6)])
def test_the_mean_of_a_die_a_student_and_a_beta(kind, v, k, high, op):
    r = count(kind, OTHERS[kind], op, k, high, v=v)
    assert r["expected"]["tex"] and r["expected"]["value"] == pytest.approx(r["mean"], rel=1e-6)
    assert r["expected"]["tex"].count("(") == r["expected"]["tex"].count(")") and "k" in r["literal"]["lines"][1]


@pytest.mark.parametrize("kind, op, k, high, mean, line", [
    ("die", ">", 3, 5, r"\frac{k + n + 1}{2}", r"P(X=x \mid X > k) = \frac{1}{n-k},\; x > k"),
    ("die", "in", 3, 5, r"\frac{k + q}{2}", r"P(k \le X \le q) = \frac{q+1-k}{n}"),
    ("die", "out", 3, 5, r"\frac{n \left(n + 1\right)-\left(k + q\right) \, \left(q+1-k\right)}{2 \, \left(n+k-q-1\right)}", r"\frac{n+k-q-1}{n}"),
    ("student", ">", 9, 11, r"m + p \, \frac{\left(v+\left(\frac{k-m}{p}\right)^{2}\right) \, f_{v}\left(\frac{k-m}{p}\right)}{\left(v - 1\right) \, \left(1-F_{v}\left(\frac{k-m}{p}\right)\right)}", r"f(x \mid X > k) = \frac{f_{v}\left(\frac{x-m}{p}\right)}{p \, P(X > k)},\; x > k"),
    ("beta", ">", .3, .6, r"\frac{m}{m + v} \, \frac{1-I_{k}\left(m + 1,\, v\right)}{1-I_{k}\left(m,\, v\right)}", r"f(x \mid X > k) = \frac{x^{m - 1} \left(1-x\right)^{v - 1}}{\text{B}\left(m,\, v\right) \, P(X > k)},\; x > k")])
def test_these_laws_are_written_with_the_letters(kind, op, k, high, mean, line):
    r = count(kind, OTHERS[kind], op, k, high, v=3)
    assert r["expected"]["tex"] == mean and line in " ".join(r["literal"]["lines"]) and line in text(r)
    if kind == "beta":
        assert r"\text{B}\left(m,\, v\right) = \frac{" in text(r) and r"\text{B}\left(m,\, v\right) = \frac{" in " ".join(r["literal"]["lines"])
    if kind != "die":
        assert "répartition de" in text(r) and "répartition de" in r["expected"]["note"]


def test_the_density_of_a_student_with_letters():
    data = {"nodes": [{"id": "x", "type": "student", "name": "X", "params": {"df": "v"}}], "edges": [], "variables": [{"name": "v", "value": 5}]}
    assert Graph(data).summaries()["x"]["literal"]["lines"] == [r"X \sim t_{v}", r"f(x) = \frac{\Gamma\left(\frac{v + 1}{2}\right)}{\sqrt{\pi v} \, \Gamma\left(\frac{v}{2}\right)} \left(1+\frac{x^{2}}{v}\right)^{-\frac{v + 1}{2}}"]
