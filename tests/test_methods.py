"""La condition écrite en clair, et « Comment c'est calculé » (methods.py)."""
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
    assert not r["exact"] and not titles(r)
