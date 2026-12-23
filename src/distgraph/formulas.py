"""Formule analytique (LaTeX) d'un résultat exact.

`describe` suit les mêmes cas que `engine.ExactSolver` : loi connue d'abord,
sinon la formule de l'opération, écrite avec les lois de ses entrées.
"""
from __future__ import annotations

import numpy as np

from .laws import ComplexNormal, Continuous, Discrete, VectorNormal


def num(x):
    """Nombre en LaTeX, virgule décimale, 4 chiffres significatifs."""
    if isinstance(x, complex):
        if x.imag == 0:
            return num(x.real)
        im = num(abs(x.imag)) + "i"
        return ("-" if x.imag < 0 else "") + im if x.real == 0 else \
            f"{num(x.real)}{'-' if x.imag < 0 else '+'}{im}"
    s = f"{float(x) + 0.0:.4g}"
    if "e" in s:
        m, e = s.split("e")
        power = f"10^{{{int(e)}}}"
        return power if m == "1" else m.replace(".", "{,}") + r" \cdot " + power
    return s.replace(".", "{,}")


def _signed(x):
    """« - μ » avec le bon signe, ou rien si μ = 0."""
    return "" if x == 0 else f"{'-' if x > 0 else '+'}{num(abs(x))}"


def _shift(var, mu):
    return var if mu == 0 else rf"\left({var}{_signed(mu)}\right)"


def _over(x, d):
    return x if d == 1 else rf"\frac{{{x}}}{{{num(d)}}}"


# --- lois connues ------------------------------------------------------------
def _family(law):
    """[loi, densité…] si la loi porte un nom, sinon None."""
    if isinstance(law, Discrete):
        if law.is_point:
            return [f"X = {num(law.values[0])}"]
        return _discrete_family(law)
    if isinstance(law, VectorNormal):
        n = law.dim
        if law.is_complex:
            return [rf"\mathbf{{z}} \sim \mathcal{{CN}}_{{{n}}}(\mathbf{{\mu}}, \mathbf{{\Sigma}})",
                    rf"f(\mathbf{{z}}) = \frac{{1}}{{\pi^{{{n}}} \det \mathbf{{\Sigma}}}} "
                    r"e^{-(\mathbf{z}-\mathbf{\mu})^{H} \mathbf{\Sigma}^{-1} (\mathbf{z}-\mathbf{\mu})}"]
        return [rf"\mathbf{{x}} \sim \mathcal{{N}}_{{{n}}}(\mathbf{{\mu}}, \mathbf{{\Sigma}})",
                rf"f(\mathbf{{x}}) = \frac{{1}}{{\sqrt{{(2\pi)^{{{n}}} \det \mathbf{{\Sigma}}}}}} "
                r"e^{-\frac{1}{2} (\mathbf{x}-\mathbf{\mu})^{T} \mathbf{\Sigma}^{-1} (\mathbf{x}-\mathbf{\mu})}"]
    if isinstance(law, ComplexNormal):
        v = law.var
        z = "z" if law.mean == 0 else rf"z-\left({num(law.mean)}\right)"
        return [rf"Z \sim \mathcal{{CN}}\left({num(law.mean)},\, {num(v)}\right)",
                rf"f(z) = \frac{{1}}{{{'' if v == 1 else num(v)}\pi}} e^{{-{_over(f'|{z}|^2', v)}}}"]
    if law.normal:
        mu, s = law.normal
        return [rf"X \sim \mathcal{{N}}\left({num(mu)},\, {num(s * s)}\right)",
                rf"f(x) = \frac{{1}}{{\sqrt{{{num(2 * s * s)}\pi}}}} "
                rf"e^{{-\frac{{{_shift('x', mu)}^2}}{{{num(2 * s * s)}}}}}"]
    if law.gamma:
        k, t = law.gamma
        decay = rf"e^{{-{_over('x', t)}}}"
        if k == 1:
            front = "" if t == 1 else rf"\frac{{1}}{{{num(t)}}} "
            return [rf"X \sim \text{{Exp}}(\text{{moyenne }} {num(t)})", rf"f(x) = {front}{decay},\; x \ge 0"]
        scale = "" if t == 1 else rf" \cdot {num(t)}^{{{num(k)}}}"
        power = "x" if k == 2 else rf"x^{{{num(k - 1)}}}"
        return [rf"X \sim \text{{Gamma}}\left({num(k)},\, {num(t)}\right)",
                rf"f(x) = \frac{{{power} {decay}}}{{\Gamma({num(k)}){scale}}},\; x \ge 0"]
    return _named(law)


def _named(law):
    if law.family is None:
        return None
    name, p = law.family
    if name == "uniform":
        a, b = p
        return [rf"X \sim \mathcal{{U}}\left({num(a)},\, {num(b)}\right)",
                rf"f(x) = \frac{{1}}{{{num(b - a)}}},\; {num(a)} \le x \le {num(b)}"]
    if name == "beta":
        a, b = p
        return [rf"X \sim \text{{Beta}}\left({num(a)},\, {num(b)}\right)",
                rf"f(x) = \frac{{\Gamma({num(a + b)})}}{{\Gamma({num(a)}) \Gamma({num(b)})}} "
                rf"x^{{{num(a - 1)}}} (1-x)^{{{num(b - 1)}}},\; 0 \le x \le 1"]
    if name == "rayleigh":
        v, = p
        return [rf"X \sim \text{{Rayleigh}},\; E[X^2] = {num(v)}",
                rf"f(x) = {_over('2x', v)} e^{{-{_over('x^2', v)}}},\; x \ge 0"]
    if name == "rice":
        m, v = p
        return [rf"X \sim \text{{Rice}},\; |\mu| = {num(m)},\; \sigma^2 = {num(v)}",
                r"f(x) = \frac{2x}{\sigma^2} e^{-\frac{x^2+|\mu|^2}{\sigma^2}} "
                r"I_0\left(\frac{2|\mu|x}{\sigma^2}\right),\; x \ge 0"]
    if name == "rice2":
        m, v = p
        return [rf"X \sim \frac{{\sigma^2}}{{2}} \chi'^2_2,\; |\mu| = {num(m)},\; \sigma^2 = {num(v)}",
                r"f(x) = \frac{1}{\sigma^2} e^{-\frac{x+|\mu|^2}{\sigma^2}} "
                r"I_0\left(\frac{2|\mu|\sqrt{x}}{\sigma^2}\right),\; x \ge 0"]
    if name == "lognormal":
        mu, s = p
        return [rf"\ln X \sim \mathcal{{N}}\left({num(mu)},\, {num(s * s)}\right)",
                rf"f(x) = \frac{{1}}{{x \sqrt{{{num(2 * s * s)}\pi}}}} "
                rf"e^{{-\frac{{{_shift(chr(92) + 'ln x', mu)}^2}}{{{num(2 * s * s)}}}}},\; x > 0"]
    return None


def _discrete_family(law):
    if law.family:
        name, p = law.family
        if name == "binom":
            n, q = p
            return [rf"X \sim \mathcal{{B}}({n},\, {num(q)})",
                    rf"P(X=x) = \binom{{{n}}}{{x}} {num(q)}^x \cdot {num(1 - q)}^{{{n}-x}}"]
        if name == "poisson":
            m, = p
            return [rf"X \sim \mathcal{{P}}({num(m)})", rf"P(X=x) = \frac{{{num(m)}^x}}{{x!}} e^{{-{num(m)}}}"]
    return None


def _table(law, name="X"):
    v, p, n = law.values, law.probs, len(law.values)
    if np.allclose(p, 1 / n, rtol=1e-9):
        values = ",\\, ".join(map(num, v)) if n <= 6 else rf"{num(v[0])},\, {num(v[1])},\, \ldots,\, {num(v[-1])}"
        return [rf"P({name}=x) = \frac{{1}}{{{n}}},\; x \in \{{{values}\}}"]
    if n <= 4:
        return [",\\; ".join(rf"P({name}={num(a)}) = {num(b)}" for a, b in zip(v, p))]
    return []


def _where(law, name="X"):
    """Ligne « F_X(x) = … » (ou P(X=x)) d'une entrée, si elle a une forme simple."""
    f = rf"F_{{{name}}}(x) = "
    if isinstance(law, Discrete):
        fam = _discrete_family(law)
        return [fam[1].replace("P(X=x)", f"P({name}=x)")] if fam else _table(law, name)
    if not isinstance(law, Continuous):
        return []
    if law.normal:
        mu, s = law.normal
        return [f + rf"\Phi\left({_over('x' + _signed(mu), s)}\right)"]
    if law.gamma:
        k, t = law.gamma
        if k == 1:
            return [f + rf"1-e^{{-{_over('x', t)}}}"]
        return [f + rf"\frac{{\gamma\left({num(k)},\, {_over('x', t)}\right)}}{{\Gamma({num(k)})}}"]
    if law.family and law.family[0] == "uniform":
        a, b = law.family[1]
        return [f + _over("x" + _signed(a), b - a)]
    if law.family and law.family[0] == "rayleigh":
        return [f + rf"1-e^{{-{_over('x^2', law.family[1][0])}}}"]
    return []


# --- opérations ----------------------------------------------------------------
def _kth_iid(n, k):
    if k == 1:
        return rf"F(x) = F_X(x)^{{{n}}}"
    if k == n:
        return rf"F(x) = 1-\left(1-F_X(x)\right)^{{{n}}}"
    return (rf"F(x) = \sum_{{j=0}}^{{{k - 1}}} \binom{{{n}}}{{j}} "
            rf"\left(1-F_X(x)\right)^j F_X(x)^{{{n}-j}}")


def _kth_independent(n, k):
    if k == 1:
        return rf"F(x) = \prod_{{i=1}}^{{{n}}} F_i(x)"
    if k == n:
        return rf"F(x) = 1-\prod_{{i=1}}^{{{n}}} \left(1-F_i(x)\right)"
    return (rf"F(x) = \sum_{{|S| < {k}}} \prod_{{i \in S}} \left(1-F_i(x)\right) "
            r"\prod_{i \notin S} F_i(x)")


def _aggregate(law, n, agg, k):
    """n tirages indépendants de même loi `law`."""
    if agg in ("kth_largest", "kth_smallest"):
        return [_kth_iid(n, k if agg == "kth_largest" else n - k + 1)] + _where(law)
    prod = rf"\prod_{{i=1}}^{{{n}}} P(X=x_i)"
    if agg in ("sum", "mean"):
        total = "s" if agg == "sum" else rf"{n}s"
        return [rf"P(S=s) = \sum_{{x_1+\ldots+x_{{{n}}}={total}}} {prod}"] + _where(law)
    side = "grands" if agg == "sum_top" else "petits"
    return [rf"P(S=s) = \sum_{{T_{{{k}}}(x)=s}} {prod}",
            rf"T_{{{k}}}(x) = \text{{somme des {k} plus {side} }} x_i"] + _where(law)


def describe(node, solver):
    """Lignes LaTeX ; la première est la principale. Suppose le calcul exact."""
    law = solver.law(node)
    known = _family(law)
    if known:
        return known
    if node.op == "source":
        return _table(law) or [r"P(X=x_i) = p_i"]
    if node.op == "component":
        source = node.inputs[0]
        return _aggregate(solver.law(source.inputs[0][node.params["i"]]), **source.params)
    if node.op == "repeat":
        return _aggregate(solver.law(node.inputs[0]), **node.params)
    if node.op == "reduce":
        x, agg, k = node.inputs[0], node.params["agg"], node.params["k"]
        first = [solver.law(x[i]) for i in range(min(x.dim, 2))]
        if _same_components(x, solver):
            return _aggregate(first[0], x.dim, agg, k)
        return [_kth_independent(x.dim, k if agg == "kth_largest" else x.dim - k + 1)] \
            + _where(first[0], "1") + _where(first[-1], "2")
    pivot = solver._shared(node, {})
    if pivot is not None:
        return [r"P(Y=y) = \sum_s P(S=s) \, P(Y=y \mid S=s)", r"S = \text{tirage partagé entre les entrées}"]
    laws = [solver.law(i) for i in node.inputs]
    return _operation(node, laws, law)


def describe_component(x, solver):
    """Formule commune à toutes les composantes d'un vecteur simulé, si elle existe :
    leur loi jointe n'est pas connue, mais chacune, prise seule, l'est."""
    y = x
    while y.op == "apply":
        y = y.inputs[0]
    if solver._moments(y) is None or not _same_components(x, solver):
        return []
    try:
        return describe(x[0], solver)
    except Exception as e:
        if type(e).__name__ != "NotExact":
            raise
        return []


def _same_components(x, solver):
    while x.op == "apply":
        x = x.inputs[0]
    mean, cov, _ = solver._moments(x)
    var = np.diag(cov).real
    return np.ptp(var) <= 1e-12 * var.max() and bool((mean == mean[0]).all())


def _operation(node, laws, law):
    op, n = node.op, len(laws)
    discrete = [isinstance(l, Discrete) for l in laws]
    names = ["X", "Y"] if n == 2 else ["X"] if n == 1 else [str(i + 1) for i in range(n)]

    def inputs(names=names):
        return [w for l, name in zip(laws, names) if not (isinstance(l, Discrete) and l.is_point)
                for w in _where(l, name)][:3]
    if op == "kth":
        return [_kth_independent(n, node.params["k"])] + inputs([str(i + 1) for i in range(n)])
    if op in ("add", "sub", "mul", "div"):
        sign = {"add": "+", "sub": "-", "mul": r" \cdot ", "div": "/"}[op]
        if all(discrete):
            if n == 2:
                return [rf"P(Z=z) = \sum_{{x{sign}y=z}} P(X=x) \, P(Y=y)"] + inputs()
            parts = rf"x_1{sign}\ldots{sign}x_{{{n}}}"
            return [rf"P(Z=z) = \sum_{{{parts}=z}} \prod_{{i=1}}^{{{n}}} P(X_i=x_i)"]
        if op == "sub" and discrete[0]:
            return [r"P(Z \le z) = \sum_x P(X=x) \left(1-F_Y(x-z)\right)"] + inputs()
        inner = {"add": r"F_C(z-d)", "sub": r"F_C(z+d)", "mul": r"P(d \cdot C \le z)", "div": r"P(C/d \le z)"}[op]
        cont = [l for l, d in zip(laws, discrete) if not d]
        disc = [l for l, d in zip(laws, discrete) if d]
        which = r"C : \text{part continue},\; D : \text{part discrète}"
        return [rf"P(Z \le z) = \sum_d P(D=d) \, {inner}", which] \
            + (_where(cont[0], "C") if len(cont) == 1 else []) + (_where(disc[0], "D") if len(disc) == 1 else [])
    if op in ("gt", "ge", "eq"):
        rel = {"gt": ">", "ge": r"\ge", "eq": "="}[op]
        p = num(law.mean)
        if all(discrete):
            return [rf"P(A {rel} B) = \sum_{{a {rel} b}} P(A=a) \, P(B=b) = {p}"] + inputs(["A", "B"])
        if op == "eq":
            return [r"P(A = B) = 0"]
        if discrete[1]:
            return [rf"P(A {rel} B) = \sum_b P(B=b) \left(1-F_A(b)\right) = {p}"] + inputs(["A", "B"])
        if discrete[0]:
            return [rf"P(A {rel} B) = \sum_a P(A=a) \, F_B(a) = {p}"] + inputs(["A", "B"])
        return [rf"P(A {rel} B) = \Phi\left(\frac{{\mu_A-\mu_B}}{{\sqrt{{\sigma_A^2+\sigma_B^2}}}}\right) = {p}"]
    if op == "where":
        if not discrete[0]:
            return [r"P(\text{si} \ne 0) = 1"]
        p = float(laws[0].probs[laws[0].values != 0].sum())
        return [rf"F(x) = {num(p)} \, F_A(x) + {num(1 - p)} \, F_B(x)"] \
            + _where(laws[1], "A") + _where(laws[2], "B")
    f = node.params["f"]
    if discrete[0]:
        g = {"abs": "|x|", "square": "x^2", "abs2": "|x|^2", "sqrt": r"\sqrt{x}", "exp": "e^x",
             "log": r"\ln x"}.get(f, "g(x)")
        return [rf"P(Y=y) = \sum_{{{g}=y}} P(X=x)"] + inputs()
    return [{"abs": r"F(y) = F_X(y)-F_X(-y),\; y \ge 0",
             "square": r"F(y) = F_X(\sqrt{y})-F_X(-\sqrt{y}),\; y \ge 0",
             "abs2": r"F(y) = F_X(\sqrt{y})-F_X(-\sqrt{y}),\; y \ge 0",
             "exp": r"F(y) = F_X(\ln y),\; y > 0", "log": r"F(y) = F_X(e^y)",
             "sqrt": r"F(y) = F_X(y^2),\; y \ge 0"}.get(f, "F(y) = F_X(y)")] + inputs()
