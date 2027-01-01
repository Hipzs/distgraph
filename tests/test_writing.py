"""Formules lisibles : nombres à virgule plutôt que fractions énormes, et lettres gardées."""
import pytest
import sympy as sp

from distgraph.graph import Graph
from distgraph.writing import latex

k, t = sp.symbols("k t", positive=True)
R = sp.Rational


def lines(sigma, value=2, kind="normal", **params):
    params = params or {"mu": 0, "sigma": sigma}
    r = Graph({"nodes": [{"id": "x", "type": kind, "name": "X", "params": params}], "edges": [], "variables": [{"name": "a", "value": value}]}).summaries()["x"]
    return r["literal"]["lines"]


@pytest.mark.parametrize("value", [2, 2.5])
@pytest.mark.parametrize("sigma, shown", [("1.4142*a", r"1{,}99996 a^{2}"), ("a*1.4142", r"1{,}99996 a^{2}"), ("2**0.5*a", "2 a^{2}"), ("sqrt(2)*a", "2 a^{2}"),
                                          ("a/3", r"\frac{a^{2}}{9}"), ("1.5*a", r"\frac{9 a^{2}}{4}"), ("0.5*2*a", "a^{2}"), ("1.5+a", "a +")])
def test_a_width_keeps_its_letter_and_stays_short(sigma, shown, value):
    first = lines(sigma, value)[0]
    assert shown in first and "00000" not in first


def test_a_number_times_a_whole_variable_keeps_the_letter():
    assert lines("", kind="exponential", mean="0.5*a")[0].count("a") and r"2{,}718 a" in lines("", kind="poisson", lam="2.718*a")[0]


@pytest.mark.parametrize("e, shown", [
    (R(1, 3) * k, r"\frac{k}{3}"), (R(7071, 5000), "1{,}4142"), (R(-7071, 5000) * k, "-1{,}4142 k"), (1 / (R(7071, 5000) * k), r"\frac{0{,}707114}{k}"),
    (t - R(7071, 5000) * k, "-1{,}4142 k + t"), (R(1, 10 ** 7) * k, "10^{-7} k"), (R(137, 100) * k, "1{,}37 k"), (R(1, 5000) * (7071 * k - 41), "1{,}4142 k - 0{,}0082")])
def test_numbers_are_written_with_a_comma(e, shown):
    assert latex(e, {}) == shown


def test_the_printed_number_is_the_right_one():
    """Relu comme une formule, le texte redonne la valeur."""
    e = (R(2500, 7071) * k - R(615, 4714)) / (5000 * t + 7071) * R(7, 3000)
    text = latex(e, {})
    top, bottom = text.removeprefix(r"\frac{").removesuffix("}").replace("{,}", ".").split("}{")
    read = lambda s: eval(s.replace(r" \cdot 10^{", "*10**(").replace("}", ")").replace(" k", "*k").replace(" t", "*t"), {"k": 3, "t": 2})
    assert read(top) / read(bottom) == pytest.approx(float(e.subs({k: 3, t: 2})), rel=1e-4)


def test_an_exact_development_keeps_its_fractions():
    assert latex(R(7, 144), {}, exact=True) == r"\frac{7}{144}" and latex(R(49999041, 25000000), {}, exact=True) == "1{,}99996"
