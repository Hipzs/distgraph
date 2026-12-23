import csv
import io

import numpy as np
import pytest
from test_engine import close_to_simulation

from distgraph import Graph, complex_normal, exponential, gamma, maximum, normal, sample


@pytest.mark.parametrize("mu", [0, 1 - 2j])
@pytest.mark.parametrize("f", ["abs", "abs2", "real", "imag"])
def test_parts_match_simulation(mu, f):
    close_to_simulation(complex_normal(mu, 3).apply(f))


def test_exact_closed_forms():
    z = complex_normal(0, 2)
    close_to_simulation(z.phase())
    # E du k-ième plus grand de n exponentielles : var * (1/k + ... + 1/n)
    assert z.abs2().repeat(8, "kth_largest", 4).mean() == pytest.approx(2 * sum(1 / i for i in range(4, 9)))
    w = z * 3 + complex_normal(1j, 1) - 2
    assert w.exact and w.mean() == -2 + 1j and w.std() == pytest.approx(19 ** 0.5)
    assert z.repeat(4, "mean").std() == pytest.approx(0.5 ** 0.5)
    for r in (z.abs2().repeat(5), z.abs2() + z.fresh().abs2(), normal(0, 2).apply("square").repeat(3),
              gamma(2, 3) + exponential(3)):
        close_to_simulation(r)


def test_product_and_shared_draw_are_simulated():
    z = complex_normal()
    w = z * complex_normal()
    assert not w.exact and w.std() == pytest.approx(1, abs=0.02)
    assert (z.real() - z.imag()).std() == pytest.approx(1, abs=0.02)


def test_order_is_refused_on_complex():
    z = complex_normal()
    for bad in (lambda: maximum(z, 1), lambda: z > 1, lambda: z.repeat(3, "max"),
                lambda: z.apply("log"), lambda: z.quantile(0.5)):
        with pytest.raises(ValueError):
            bad()


def test_joint_sampling():
    z = complex_normal()
    a, b = sample(500, z, z.abs2(), seed=1)
    assert np.iscomplexobj(a) and b == pytest.approx(np.abs(a) ** 2)
    assert (sample(500, z, seed=1)[0] == a).all()


def test_csv():
    g = Graph({"nodes": [{"id": "z", "type": "complex_normal", "name": "h, canal", "params": {"im": 2}},
                         {"id": "p", "type": "apply", "name": "p", "params": {"f": "abs2"}}],
               "edges": [{"from": "z", "to": "p"}]})
    rows = list(csv.reader(io.StringIO(g.sample_csv(["z", "p"], 50, 0))))
    assert rows[0] == ["h, canal (re)", "h, canal (im)", "p"] and len(rows) == 51
    re, im, p = np.array(rows[1:], float).T
    assert p == pytest.approx(re ** 2 + im ** 2)
