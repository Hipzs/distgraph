import numpy as np
import pytest
from scipy import stats
from test_engine import close_to_simulation

from distgraph import (complex_normal, complex_normal_vector, die, kth_largest, load_matrix, maximum,
                       normal, normal_vector, sample, total)

C = np.array([[2, 0.8, 0.1], [0.8, 1, -0.3], [0.1, -0.3, 0.5]])
H = np.array([[2, 0.5 + 0.4j, 0], [0.5 - 0.4j, 1, 0.2j], [0, -0.2j, 1]])


def test_sampled_covariance_uses_the_right_convention():
    for x, cov in ((normal_vector([1, 2, 3], C), C), (complex_normal_vector(1j, H), H)):
        s = x.sample(400_000, seed=0)
        s = s - s.mean(0)
        assert np.abs(s.T @ s.conj() / len(s) - cov).max() < 0.02


def test_linear_combinations_are_exact():
    x = normal_vector([1, 2, 3], C)
    y = x[0] * 2 - x[1] / 4 + 5
    a = np.array([2, -0.25, 0])
    assert y.exact and y.mean() == pytest.approx(6.5) and y.std() == pytest.approx((a @ C @ a) ** 0.5)
    s = x.reduce("sum")
    assert s.exact and s.std() == pytest.approx(C.sum() ** 0.5)
    assert total(*x).std() == pytest.approx(s.std())
    centered = x - x.reduce("mean")
    P = np.eye(3) - 1 / 3
    assert centered.exact and centered.law().cov == pytest.approx(P @ C @ P)
    z = complex_normal_vector(0, H)
    assert z.reduce("sum").std() == pytest.approx(H.sum().real ** 0.5)
    assert x.repeat(4, "mean").law().cov == pytest.approx(C / 4)


def test_shared_scalar_gaussians_are_exact_too():
    x, y = normal(1, 2), normal(0, 1)
    d = (x + y) - (x - y)
    assert d.exact and d.std() == pytest.approx(2)
    zero = x - x
    assert zero.exact and (zero.mean(), zero.std()) == (0, 0)
    z = complex_normal()
    assert (z + z).std() == pytest.approx(2)
    assert not (z + x).exact            # gaussien mais non circulaire


def test_components_keep_exact_marginals():
    z = complex_normal_vector(0, H)
    close_to_simulation(z.abs2()[0])
    assert z.abs2()[0].mean() == pytest.approx(2)
    close_to_simulation((normal_vector(0, C) + die())[1])
    close_to_simulation(normal_vector(0, C).repeat(5, "max")[2])


def test_order_statistics_correlated_vs_independent():
    x = normal_vector(0, C)
    m = x.reduce("max")
    ref = np.random.default_rng(5).multivariate_normal(np.zeros(3), C, 400_000).max(1)
    assert not m.exact and m.mean() == pytest.approx(ref.mean(), abs=0.015)
    assert maximum(*x).mean() == pytest.approx(m.mean())        # mêmes tirages
    iid = complex_normal_vector(0, np.eye(64)).abs2().reduce("kth_largest", 4)
    assert iid.exact and iid.mean() == pytest.approx(sum(1 / i for i in range(4, 65)))
    v = normal_vector([0, 1, 2], np.diag([1, 4, 9]))
    k = v.reduce("kth_smallest", 2)
    close_to_simulation(k)
    assert k.mean() == pytest.approx(kth_largest(2, normal(0, 1), normal(1, 2), normal(2, 3)).mean())
    chi2 = normal_vector(0, np.eye(5)).apply("square").reduce("sum")
    assert chi2.exact and chi2.quantile(0.9) == pytest.approx(stats.chi2(5).ppf(0.9))


def test_singular_covariance_and_fresh():
    x = normal_vector(0, np.ones((2, 2)))
    assert (x[0] - x[1]).std() == 0
    s = x.sample(1000, seed=0)
    assert s[:, 0] == pytest.approx(s[:, 1], abs=1e-6)
    assert (x[0] - x.fresh()[0]).std() == pytest.approx(2 ** 0.5)


def test_joint_samples_and_large_vector():
    i = np.arange(256)
    x = complex_normal_vector(0, 0.7 ** abs(np.subtract.outer(i, i)))
    a, p, m = sample(300, x, x.abs2(), x.abs2().reduce("max"), seed=2)
    assert a.shape == (300, 256) and p == pytest.approx(np.abs(a) ** 2) and m == pytest.approx(p.max(1))


@pytest.mark.parametrize("cov, message", [
    ([[1, 2, 3]], "carrée"), ([[1, 0.5], [0.2, 1]], "symétrique"), ([[1, 2], [2, 1]], "négative"),
    ([[1, 1j], [-1j, 2]], "vecteur complexe"), ([[np.nan]], "manquantes")])
def test_invalid_covariance(cov, message):
    with pytest.raises(ValueError, match=message):
        normal_vector(0, cov)


def test_misuse_is_explained():
    x = normal_vector(0, C)
    for bad in (lambda: maximum(x), lambda: x + normal_vector(0, np.eye(2)), lambda: x.quantile(0.5),
                lambda: normal().reduce("max"), lambda: x[3], lambda: normal_vector([1, 2], C),
                lambda: complex_normal_vector(0, H).reduce("max")):
        with pytest.raises(ValueError):
            bad()


def test_matrix_files(tmp_path):
    np.save(tmp_path / "h.npy", H)
    (tmp_path / "a.csv").write_text("2,0.8\n0.8,1\n")
    (tmp_path / "fr.csv").write_text("2;0,8\n0,8;1\n", encoding="utf-8-sig")
    (tmp_path / "z.txt").write_text("1 0.5+0.1i\n0.5-0.1i 1\n")
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    assert (load_matrix(tmp_path / "h.npy") == H).all()
    assert (load_matrix(tmp_path / "a.csv") == load_matrix(tmp_path / "fr.csv")).all()
    assert load_matrix(tmp_path / "z.txt")[0, 1] == 0.5 + 0.1j
    with pytest.raises(ValueError, match="nombre"):
        load_matrix(tmp_path / "bad.csv")
