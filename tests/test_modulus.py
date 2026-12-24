import numpy as np
import pytest
from test_engine import close_to_simulation

from distgraph import complex_normal, complex_normal_vector, constant_modulus


@pytest.mark.parametrize("phases", [None, 2, 3, 4, 8])
def test_modulus_is_constant_and_parts_match(phases):
    z = constant_modulus(2, phases)
    s = z.sample(200_000, seed=0)
    assert np.abs(s) == pytest.approx(2) and abs(s.mean()) < 0.02
    assert (abs(z).mean(), abs(z).std(), z.abs2().mean()) == (2, 0, 4)
    for f in ("real", "imag", "phase"):
        close_to_simulation(z.apply(f))
    if phases:
        assert len(np.unique(np.round(s, 6))) == phases


def test_products_are_exact():
    z, h = constant_modulus(2), complex_normal(0, 3)
    y = z * h
    assert y.exact and y.std() == pytest.approx(12 ** 0.5)
    s = y.sample(200_000, seed=1)
    assert np.abs(s).std() == pytest.approx(abs(y).std(), abs=0.02) and abs((s ** 2).mean()) < 0.15
    p = constant_modulus(1, 4) * constant_modulus(3, 6)
    assert p.law().phases == 12 and len(np.unique(np.round(p.sample(20_000, seed=0), 6))) == 12
    assert not (z * complex_normal(1, 1)).exact          # moyenne non nulle : la phase compte
    assert not (z * h + z).exact                         # même tirage de z


def test_affine_and_square():
    q = constant_modulus(1, 3)
    assert (constant_modulus(1) * -2).law().radius == 2
    assert not (q * -1).exact and len(np.unique(np.round((q * -1).sample(5000, seed=0), 6))) == 3
    assert not (q + 1).exact
    for m in (2, 3, 4, None):
        z = constant_modulus(2, m)
        s = np.unique(np.round(z.apply("square").sample(3000, seed=0), 6))
        law = z.apply("square").law()
        if m:
            assert len(s) == (1 if m == 2 else law.phases)


def test_vector():
    v = constant_modulus(2, dim=64)
    s = v.sample(20_000, seed=0)
    assert s.shape == (20_000, 64) and np.abs(s) == pytest.approx(2)
    assert v[3].exact and abs(v[3]).mean() == 2
    assert v.reduce("sum").std() == pytest.approx(16, rel=0.02)
    assert abs((v[0] * complex_normal()).mean()) == 0
    y = v * complex_normal_vector(0, np.eye(64))
    assert y[5].exact and y.abs2().reduce("max").mean() == pytest.approx(4 * sum(1 / i for i in range(1, 65)), rel=0.01)


def test_errors():
    for bad in (lambda: constant_modulus(0), lambda: constant_modulus(1, 1), lambda: constant_modulus(1, dim=0)):
        with pytest.raises(ValueError):
            bad()
