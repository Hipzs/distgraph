"""Formule analytique (LaTeX) d'un résultat exact.

`describe` suit les mêmes cas que `engine.ExactSolver` : loi connue d'abord,
sinon la formule de l'opération, écrite avec les lois de ses entrées.
"""
from __future__ import annotations

import re
from contextvars import ContextVar

import numpy as np

from .laws import Circle, ComplexNormal, Continuous, Discrete, MixedVector, NoisyCircle, Tiny, VectorNormal
from .rules import lines as rule_lines

INK = ContextVar("ink", default=None)          # `general.Ink` pendant qu'on écrit avec les variables


def num(x):
    """Nombre en LaTeX, virgule décimale, 4 chiffres significatifs ; une expression si on écrit avec les variables."""
    if (ink := INK.get()) and hasattr(x, "names"):
        return ink.written(x)
    if isinstance(x, complex):
        if x.imag == 0:
            return num(x.real)
        im = num(abs(x.imag)) + "i"
        return ("-" if x.imag < 0 else "") + im if x.real == 0 else \
            f"{num(x.real)}{'-' if x.imag < 0 else '+'}{im}"
    if isinstance(x, Tiny):
        e = int(np.floor(x.log10))
        return num(10 ** (x.log10 - e)) + rf" \cdot 10^{{{e}}}"
    if x == 1e-300:          # « possible, mais trop petit pour un nombre à virgule » (voir engine._compare)
        return r"\text{moins de } 10^{-299}"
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
    if isinstance(law, Circle):
        c = law
        front = "" if c.radius == 1 else num(c.radius) + r" \, "
        angle = r"\mathcal{U}\left(-\pi,\, \pi\right)" if not c.phases else None
        return [rf"Z = {front}e^{{i\theta}}",
                rf"\theta \sim {angle}" if angle else
                rf"P\left(\theta = \frac{{2\pi m}}{{{c.phases}}}\right) = \frac{{1}}{{{c.phases}}},\; "
                rf"m = 0,\, \ldots,\, {c.phases - 1}"]
    if isinstance(law, VectorNormal):
        n = law.dim
        if law.is_complex:
            return [rf"\mathbf{{z}} \sim \mathcal{{CN}}_{{{n}}}(\mathbf{{\mu}}, \mathbf{{\Sigma}})",
                    rf"f(\mathbf{{z}}) = \frac{{1}}{{\pi^{{{n}}} \det \mathbf{{\Sigma}}}} "
                    r"e^{-(\mathbf{z}-\mathbf{\mu})^{H} \mathbf{\Sigma}^{-1} (\mathbf{z}-\mathbf{\mu})}"]
        return [rf"\mathbf{{x}} \sim \mathcal{{N}}_{{{n}}}(\mathbf{{\mu}}, \mathbf{{\Sigma}})",
                rf"f(\mathbf{{x}}) = \frac{{1}}{{\sqrt{{(2\pi)^{{{n}}} \det \mathbf{{\Sigma}}}}}} "
                r"e^{-\frac{1}{2} (\mathbf{x}-\mathbf{\mu})^{T} \mathbf{\Sigma}^{-1} (\mathbf{x}-\mathbf{\mu})}"]
    if isinstance(law, NoisyCircle):
        return [rf"Z = {num(law.circle.radius)} \, e^{{i\theta}} + W",
                rf"W \sim \mathcal{{CN}}\left(0,\, {num(law.var)}\right)"]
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
    if name == "arcsine":
        r, = p
        return [rf"X = {'' if r == 1 else num(r)} \cos \theta,\; \theta \sim \mathcal{{U}}\left(-\pi,\, \pi\right)",
                rf"f(x) = \frac{{1}}{{\pi \sqrt{{{num(r * r)}-x^2}}}},\; |x| < {num(r)}"]
    if name == "rayleigh":
        v, = p
        return [rf"X \sim \text{{Rayleigh}},\; E[X^2] = {num(v)}",
                rf"f(x) = {_over('2x', v)} e^{{-{_over('x^2', v)}}},\; x \ge 0"]
    if name == "rice":
        m, v = p
        return [rf"X \sim \text{{Rice}},\; |\mu| = {num(m)},\; \sigma^2 = {num(v)}",
                r"f(x) = \frac{2x}{\sigma^2} e^{-\frac{x^2+|\mu|^2}{\sigma^2}} "
                r"I_0\left(\frac{2|\mu|x}{\sigma^2}\right),\; x \ge 0"]
    if name == "ncx2":
        k, e, v = p
        front = "" if k == 1 else rf"\left(\frac{{x}}{{E}}\right)^{{{num((k - 1) / 2)}}} "
        return [rf"X \sim \frac{{\sigma^2}}{{2}} \chi'^2_{{{2 * k}}},\; E = {num(e)},\; \sigma^2 = {num(v)}",
                rf"f(x) = \frac{{1}}{{\sigma^2}} {front}e^{{-\frac{{x+E}}{{\sigma^2}}}} "
                rf"I_{{{k - 1}}}\left(\frac{{2\sqrt{{E x}}}}{{\sigma^2}}\right),\; x \ge 0"]
    if name == "lognormal":
        mu, s = p
        return [rf"\ln X \sim \mathcal{{N}}\left({num(mu)},\, {num(s * s)}\right)",
                rf"f(x) = \frac{{1}}{{x \sqrt{{{num(2 * s * s)}\pi}}}} "
                rf"e^{{-\frac{{{_shift(chr(92) + 'ln x', mu) if mu else '(' + chr(92) + 'ln x)'}^2}}{{{num(2 * s * s)}}}}},\; x > 0"]
    if name == "nakagami":
        m, w = p
        return [rf"X \sim \text{{Nakagami}}\left({num(m)},\, {num(w)}\right)",
                rf"f(x) = \frac{{2 \cdot {num(m)}^{{{num(m)}}}}}{{\Gamma({num(m)}) \cdot {num(w)}^{{{num(m)}}}}} x^{{{num(2 * m - 1)}}} e^{{-{_over(f'{num(m)} x^2', w)}}},\; x \ge 0"]
    if name == "weibull":
        k, s = p
        u = _over("x", s)
        return [rf"X \sim \text{{Weibull}}\left({num(k)},\, {num(s)}\right)",
                rf"F(x) = 1-e^{{-\left({u}\right)^{{{num(k)}}}}},\; x \ge 0"]
    if name == "student":
        n, m, s = p
        t = _shift("x", m) if m else "x"
        square = rf"{t}^2" if s == 1 else rf"\left(\frac{{{t}}}{{{num(s)}}}\right)^2"
        return [rf"X \sim {'' if m == 0 else num(m) + '+'}{'' if s == 1 else num(s) + ' '}t_{{{num(n)}}}",
                rf"f(x) \propto \left(1+\frac{{{square}}}{{{num(n)}}}\right)^{{-{num((n + 1) / 2)}}}"]
    if name == "gev":
        m, s, k = p
        u = _over(_shift("x", m) if m else "x", s)
        if abs(k) < 1e-9:
            return [rf"X \sim \text{{Gumbel}}\left({num(m)},\, {num(s)}\right)", rf"F(x) = e^{{-e^{{-{u}}}}}"]
        return [rf"X \sim \text{{GEV}}\left({num(m)},\, {num(s)},\, {num(k)}\right)", rf"F(x) = e^{{-\left(1+{num(k)} {u}\right)^{{{num(-1 / k)}}}}}"]
    if name == "later":
        a, m = p
        return [rf"X \sim {num(a)}+\text{{Exp}}(\text{{moyenne }} {num(m)})", rf"f(x) = {'' if m == 1 else rf'{chr(92)}frac{{1}}{{{num(m)}}} '}e^{{-{_over(_shift('x', a), m)}}},\; x \ge {num(a)}"]
    if name == "ratio":
        k, m, r = p
        u = _over("x", r)
        return [rf"F(x) = \frac{{x}}{{x+{num(r)}}},\; x \ge 0"] if k == m == 1 else \
            [rf"X \sim {'' if r == 1 else num(r) + ' '}\beta'\left({num(k)},\, {num(m)}\right)", rf"f(x) \propto {'' if k == 1 else rf'{chr(92)}left({u}{chr(92)}right)^{{{num(k - 1)}}} '}\left(1+{u}\right)^{{-{num(k + m)}}},\; x \ge 0"]
    if name == "cauchy":
        s, = p
        return [rf"X \sim \text{{Cauchy}}\left(0,\, {num(s)}\right)", rf"f(x) = \frac{{{num(s)}}}{{\pi \left(x^2+{num(s * s)}\right)}}"]
    if name == "triangle":
        a, m, b = p
        return [rf"X \sim \text{{Triangle}}\left({num(a)},\, {num(m)},\, {num(b)}\right)", rf"E[X] = \frac{{a+m+b}}{{3}}"]
    if name == "pert":
        a, m, b = p
        return [rf"X \sim \text{{PERT}}\left({num(a)},\, {num(m)},\, {num(b)}\right)", rf"\frac{{X-{num(a)}}}{{{num(b - a)}}} \sim \text{{Beta}}\left({num(1 + 4 * (m - a) / (b - a))},\, {num(1 + 4 * (b - m) / (b - a))}\right)"]
    if name == "metalog":
        a, m, b = p
        return [rf"P(X \le {num(a)}) = 0{{,}}1,\; P(X \le {num(m)}) = 0{{,}}5,\; P(X \le {num(b)}) = 0{{,}}9", r"F^{-1}(u) = a_1 + a_2 \ln\frac{u}{1-u} + a_3 \left(u-\frac{1}{2}\right) \ln\frac{u}{1-u}"]
    if name == "drawn":
        return [r"f(x) \text{ : courbe dessinée, en segments de droite}"]
    if name == "echo":
        return [rf"Y = \sum_{{i=1}}^{{{p[1]}}} |s_i+w_i|^2,\; w_i \sim \mathcal{{CN}}(0,\, 1)", rf"E\left[|s_i|^2\right] = {num(p[2])},\; \text{{cible : {p[0]}}}"]
    if name == "k":
        v, w = p
        b = num(2 * (v / w) ** .5)
        return [rf"X \sim K\left({num(v)},\, {num(w)}\right),\; X = \sqrt{{G}} \, |Z|",
                rf"F(x) = 1-\frac{{2}}{{\Gamma({num(v)})}} \left(\frac{{{b} x}}{{2}}\right)^{{{num(v)}}} K_{{{num(v)}}}\left({b} x\right),\; x \ge 0"]
    return None


def _discrete_family(law):
    if law.family:
        name, p = law.family
        if name == "binom":
            n, q = p
            return [rf"X \sim \mathcal{{B}}({n},\, {num(q)})",
                    rf"P(X=x) = \binom{{{n}}}{{x}} {num(q)}^x \cdot {num(1 - q)}^{{{n}-x}}"]
        if name == "geom":
            q, = p
            return [rf"X \sim \mathcal{{G}}({num(q)})", rf"P(X=x) = {num(q)} \cdot {num(1 - q)}^{{x-1}},\; x \ge 1"]
        if name == "hypergeom":
            size, good, n = p
            return [rf"X \sim \mathcal{{H}}({size},\, {good},\, {n})", rf"P(X=x) = \frac{{\binom{{{good}}}{{x}} \binom{{{size - good}}}{{{n}-x}}}}{{\binom{{{size}}}{{{n}}}}}"]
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


def between(op, chance):
    """« A entre B et C », ou hors de cet intervalle : la question elle-même se lit mieux que sa règle de calcul."""
    ask = r"P(B \le A \le C) = P(A \le C)-P(A < B)" if op == "in" else r"P(A < B)+P(A > C)"
    return rf"{ask} \approx {num(chance)}"


def named(node, lines, flipped=False):
    """Les mêmes lignes avec les noms des ports : la sortie d'une opération s'appelle Y, et un test A < B se lit dans ce sens."""
    if flipped:
        lines = [re.sub("(?<![A-Za-z])[AB](?![A-Za-z0-9_])", lambda m: "BA"["AB".index(m[0])], t) for t in lines]
        lines = [re.sub(r"P\((\S+) (>|\\ge) (\S+)\)", lambda m: f"P({m[3]} {'<' if m[2] == '>' else chr(92) + 'le'} {m[1]})", t) for t in lines]
    if node.dim or not node.inputs or node.op in ("fresh", "component", "given", "source"):
        return lines
    out = [re.sub(r"^X \\sim", r"Y \\sim", t) for t in lines]
    return [t.replace("E[X]", "E[Y]", 1).replace("F(x)", "F_Y(y)").replace("dx", "dy").replace(r"\sum_x x \, P(X=x)", r"\sum_y y \, P(Y=y)") if t.startswith("E[X] = ") else t for t in out]


def _where(law, name="X"):
    """Ligne « F_X(x) = … » (ou P(X=x)) d'une entrée, si elle a une forme simple."""
    if (ink := INK.get()) and (found := ink.spread(law, name)):
        return found
    f = rf"F_{{{name}}}(x) = "
    if isinstance(law, Discrete):
        name = f"X_{{{name}}}" if name.isdigit() else name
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
    if law.family and law.family[0] == "ncx2":
        k, e, v = law.family[1]
        return [f + rf"1-Q_{{{k}}}\left({num(np.sqrt(2 * e / v))},\, \sqrt{{{_over(num(2) + ' x', v)}}}\right)"]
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
    if agg in ("sum", "mean") and isinstance(law, Continuous):
        many = " * ".join(["f_X"] * n) if n <= 4 else r"f_X * \ldots * f_X"
        first = rf"f_S(s) = \left({many}\right)(s)" if agg == "sum" else rf"f_S(s) = {n} \left({many}\right)({n} s)"
        return [first, rf"{n} \text{{ fois }} f_X,\; (f * g)(s) = \int f(x) \, g(s-x) \, dx"] + _densities([law], "X", "x")
    if agg in ("sum", "mean"):
        total = "s" if agg == "sum" else rf"{n}s"
        return [rf"P(S=s) = \sum_{{x_1+\ldots+x_{{{n}}}={total}}} {prod}"] + _where(law)
    side = "grands" if agg == "sum_top" else "petits"
    return [rf"P(S=s) = \sum_{{T_{{{k}}}(x)=s}} {prod}",
            rf"T_{{{k}}}(x) = \text{{somme des {k} plus {side} }} x_i"] + _where(law)


def fixed_in(solver):
    """Lecteur de nombres fixes pour `scaled` : (texte, valeur) d'une entrée constante, sinon None."""
    def read(n):
        try:
            law = solver.law(n)
        except Exception as e:
            if type(e).__name__ != "NotExact":
                raise
            return None
        return (num(law.values[0]), float(law.values[0])) if isinstance(law, Discrete) and law.is_point else None
    return read


def scaled(node, read):
    """(X, a, b, « a X + b ») si le nœud vaut a·X + b avec a et b fixes, sinon None. Le « a » se lit donc toujours."""
    if node.dim or node.is_complex:
        return None

    def split(n, ops):          # (partie qui varie, texte du nombre, valeur, opération, nombre à gauche ?)
        if n.op not in ops or len(n.inputs) != 2 or any(i.is_complex or i.dim for i in n.inputs):
            return None
        left, right = map(read, n.inputs)
        if (left is None) == (right is None) or n.op == "div" and left is not None:
            return None
        return (n.inputs[1 if left else 0], *(left or right), n.op, left is not None)
    outer = split(node, ("add", "sub"))
    x, b, tail, turned = node, 0.0, "", False
    if outer:
        x, text, v, op, first = outer
        turned = op == "sub" and first          # c − X
        b = v if op == "add" or first else -v
        if first and op == "sub":
            head = text
        elif v:
            minus = (v < 0) != (op == "sub")
            size = text[1:] if v < 0 and text.startswith("-") else text
            if v < 0 and size == text or minus and re.search(r"(?<!\{)[+-]", size):
                size, minus = rf"\left({text}\right)", op == "sub"
            tail = f" {'-' if minus else '+'} {size}"
    inner = split(x, ("mul", "div"))
    if not outer and not inner:
        return None
    a, body = 1.0, "X"
    if inner:
        x, text, v, op, _ = inner
        if v == 0:
            return None
        a = 1 / v if op == "div" else v
        body = rf"\frac{{X}}{{{text}}}" if op == "div" else "X" if text == "1" else "-X" if text == "-1" else (rf"\left({text}\right)" if re.search(r"(?<=.)[+-]", text.replace("e^{-", "")) else text) + " X"
    if turned:
        return x, -a, b, f"{head} - " + (rf"\left({body}\right)" if body.startswith("-") else body)
    return x, a, b, body + tail


def undo(a, b):
    """(« (y − b)/a », « 1/|a| ») pour remonter de Y = a X + b à X ; avec a = 1/100, « 100 y » et « 100 »."""
    back, inverse = "y" + _signed(b) if b else "y", num(1 / a)
    if a == 1:
        return back, ""
    if a == -1:
        return (rf"-\left({back}\right)" if b else "-y"), ""
    if abs(a) < 1 and len(inverse) < len(num(a)):
        return rf"{inverse} " + (rf"\left({back}\right)" if b else "y"), num(abs(1 / a)) + r" \, "
    return rf"\frac{{{back}}}{{{num(a)}}}", rf"\frac{{1}}{{{num(abs(a))}}} "


def _scaled_law(line, law, solver):
    """Y = a X + b : la relation, puis la densité de Y."""
    x, a, b, text = line
    base, known, rel = solver.law(x), _family(law), f"Y = {text}"
    if isinstance(law, Discrete):
        return [rel] + [t.replace("=x)", "=y)").replace(r"x \in", r"y \in") for t in _table(law, "Y")] + _where(base)
    own = density(law, "y")
    named = [f"{rel} {known[0][2:]}"] if known and known[0].startswith(r"X \sim") else [rel]
    if own:
        return named + [f"f_Y(y) = {own[0]}" + (rf",\; {own[1]}" if own[1] else "")]
    inside, front = undo(a, b)
    return named + [rf"f_Y(y) = {front}f_X\left({inside}\right)"] + (_densities([base], "X", "x") or _where(base))


def describe(node, solver):
    """Lignes LaTeX ; la première est la principale. Suppose le calcul exact."""
    law = solver.law(node)
    if node in solver.meshed:
        return _meshed(node, solver)
    if node.op == "detect":
        h0, h1 = map(solver.law, node.inputs)
        pfa = num(node.params["pfa"])
        return [rf"P_D = 1-F_1(s) \approx {num(law.mean)}",
                rf"s = F_0^{{-1}}\left(1-{pfa}\right) \approx {num(h0.quantile(1 - node.params['pfa']))}"] \
            + _where(h0, "0") + _where(h1, "1")
    if node.op == "threshold":
        return _threshold(node, law, solver)
    if node.op == "versus" and node.params["kind"] == "joint":
        return _joint(node.detail[1], num(law.mean))
    if node.op == "versus":
        return _versus(node, solver)
    if node.op == "given":
        return _given(node, law, solver)
    if solver.iid(node):        # la loi d'une composante suffit
        return describe(node[0], solver) + [independent(node.dim)]
    if isinstance(law, MixedVector):
        n = law.dim
        return [r"X = \left(X_1, \ldots, X_{%d}\right)" % n, r"F_X(x) = \prod_i F_i(x_i) \text{, une loi par " + ("morceau" if any(p.dim > 1 for p in law.parts) else "élément") + r"}"]
    line = scaled(node, fixed_in(solver))
    if line and not (isinstance(law, Discrete) and law.is_point):
        return _scaled_law(line, law, solver)
    known = _family(law)
    if known and not (INK.get() and node.op in ("add", "sub", "mul", "div")):       # reconnue pour les valeurs du moment seulement
        return known
    if getattr(law, "rule", None) and not INK.get():
        return rule_lines(law)
    if node.op == "source" or node.op == "component" and node.inputs[0].op in ("source", "made"):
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
        if agg == "sum":
            return [r"S = X_1 + \ldots + X_{%d} \text{, éléments indépendants}" % x.dim]
        return [_kth_independent(x.dim, k if agg == "kth_largest" else x.dim - k + 1)] \
            + _where(first[0], "1") + _where(first[-1], "2")
    if node.op == "made":
        return node.params["spec"].lines(law)
    if node.op == "compound":
        count, amount = map(solver.law, node.inputs)
        return [r"P(S \le s) = \sum_n P(N=n) \, P(X_1+\ldots+X_n \le s)"] + _where(count, "N") + _where(amount, "X")
    if node.op == "map":
        return [r"Y = g(X) \text{, lue sur la table de points}"] + _where(solver.law(node.inputs[0]))
    if node.op == "kth" and getattr(law, "pair", None):
        import sympy as sp

        from . import pairs
        from .expected import _short
        means, covs, greatest = law.pair
        return pairs.lines([sp.nsimplify(m, rational=True) for m in means], [sp.nsimplify(round(v, 12), rational=True) for v in covs], greatest, {}, lambda e: _short(sp.N(e, 15) if e.atoms(sp.Pow) else e))
    pivot = solver._shared(node, {})
    if pivot is not None and isinstance(solver.law(pivot), Continuous):
        source, region = solver.law(pivot), solver._region(node, pivot)
        if region is None:
            return [r"P(C) = P(X \in I),\; I \text{ : les valeurs de } X \text{ qui rendent la condition vraie}"] + _where(source)
        name = [rf"X \text{{ : {_plain(solver.names[pivot])}}}"] if pivot in solver.names else []
        return [rf"P\left({_capital(_interval(region, source))}\right)" + _equals(law.mean)] + name + _where(source)
    if pivot is not None and not isinstance(law, Discrete):
        return [r"P(Y \le y) = \sum_s P(S=s) \, P(Y \le y \mid S=s)", r"S = \text{tirage partagé entre les entrées}"]
    if pivot is not None:
        return [r"P(Y=y) = \sum_s P(S=s) \, P(Y=y \mid S=s)", r"S = \text{tirage partagé entre les entrées}"]
    laws = [solver.law(i) for i in node.inputs]
    return _operation(node, laws, law)


def _meshed(node, solver):
    """Entrées liées : somme des probabilités de tous les tirages de départ qui donnent y ou moins."""
    sums, densities, steps, names = "", "", "", []
    for k, s in enumerate(solver.meshed[node], 1):
        names.append(f"s_{{{k}}}")
        if isinstance(solver.law(s), Discrete):
            sums += rf"\sum_{{s_{{{k}}}}} P(S_{{{k}}}=s_{{{k}}}) \, "
        else:
            densities += rf"f_{{{k}}}(s_{{{k}}}) \, "
            steps += rf"ds_{{{k}}} \, "
    drawn = r",\, ".join(names)
    if node.op in ("gt", "ge", "eq"):
        where, left = {"gt": "A > B", "ge": r"A \ge B", "eq": "A = B"}[node.op], None
        left = f"P({where})"
    else:
        where, left = rf"g({drawn}) \le y", r"P(Y \le y)"
    told = [rf"S_{{{k}}} \text{{ : {_plain(name)}}}" for k, s in enumerate(solver.meshed[node], 1) if (name := solver.names.get(s))]
    return [rf"{left} = {sums}\int_{{{where}}} {densities}{steps[:-3]}", *([rf"Y = g({drawn}) \text{{ : le calcul de ce bloc}}"] if left != f"P({where})" else []), *told]


def _versus_plane(kind, options, d, a, b, value):
    """La même chose dans le plan complexe, avec la grandeur réelle qui résume z."""
    where = [_family(l)[0].replace("Z", n, 1) for l, n in ((a, "A"), (b, "B"))]
    normal = hasattr(a, "var") and hasattr(b, "var") and not hasattr(a, "circle") and not hasattr(b, "circle")
    how = {"module": [r"\frac{f_A(z)}{f_B(z)} \text{ ne dépend que de } |z|"],
           "direction": [r"\frac{f_A(z)}{f_B(z)} \text{ ne dépend que de la position de } z \text{ sur l'axe } \mu_A \mu_B"],
           "center": [rf"\frac{{f_A(z)}}{{f_B(z)}} \text{{ ne dépend que de }} |z-c|,\; c = {num(complex(*d.get('center', (0, 0))))}"]}.get(d.get("by"), [])
    if kind == "distance":
        m = options["measure"]
        angle = [r"X_\theta = \text{Re}\left(Z e^{-i\theta}\right),\; \theta \text{ : direction de plus grand écart}"]
        if m == "ks":
            return [rf"D = \max_{{\theta,\, x}} \left|F_{{A_\theta}}(x)-F_{{B_\theta}}(x)\right| \approx {value}"] + angle + where
        if m == "w1":
            return [rf"W = \max_\theta \int \left|F_{{A_\theta}}(x)-F_{{B_\theta}}(x)\right| dx \approx {value}"] + angle + where
        if m == "tv":
            return [rf"V = \frac{{1}}{{2}} \int \left|f_A(z)-f_B(z)\right| d^2z \approx {value}"] + how + where
        closed = [r"K = \ln\frac{\sigma_B^2}{\sigma_A^2} + \frac{\sigma_A^2+|\mu_A-\mu_B|^2}{\sigma_B^2} - 1"] if normal else []
        return [rf"K = \int f_A(z) \, \ln\frac{{f_A(z)}}{{f_B(z)}} \, d^2z \approx {value}"] + closed + where
    if kind == "roc":
        return [rf"P\left(L(B)>L(A)\right) + \frac{{1}}{{2}} P\left(L(B)=L(A)\right) \approx {value}", r"L(z) = \frac{f_B(z)}{f_A(z)}"] + how + where
    if kind == "qq":
        of = {"abs": "|Z|", "real": r"\text{Re}(Z)", "imag": r"\text{Im}(Z)"}[options["part"]]
        return [rf"r = \text{{corr}}\left(F_A^{{-1}}(p),\, F_B^{{-1}}(p)\right) \approx {value}", rf"F \text{{ : répartition de }} {of}"] + where
    if kind == "likelihood":
        return [rf"P(A \mid z) = \frac{{p \, f_A(z)}}{{p \, f_A(z)+(1-p) \, f_B(z)}} \approx {value}",
                rf"p = {num(options['prior'])},\; z = {num(complex(options['x']))}"] + how + where
    n, alpha = d["n"], num(d["alpha"])
    return [rf"P(T>c) \approx {value}", rf"T \sim F'_{{2,\, {2 * n - 3}}}(\lambda),\; \lambda = \frac{{{n} \, |\mu_A-\mu_B|^2}}{{\sigma^2}}",
            rf"c = F_{{2,\, {2 * n - 3}}}^{{-1}}\left(1-{alpha}\right)"] + where


def _joint(d, value):
    name = {"pearson": r"\rho", "spearman": r"\rho_S", "explained": r"\eta^2"}[d["measure"]]
    if d["independent"]:
        return [rf"{name} = 0", r"X \text{ et } Y \text{ sont indépendantes : aucun tirage en commun}"]
    vx, link, vy = map(num, d["cov"])
    rho = num(d["pearson"])
    out = {"pearson": [rf"\rho = \frac{{\text{{Cov}}(X,Y)}}{{\sigma_X \, \sigma_Y}} \approx {value}"],
           "spearman": [rf"\rho_S = \frac{{6}}{{\pi}} \arcsin\left(\frac{{\rho}}{{2}}\right) \approx {value}", rf"\rho \approx {rho}"],
           "explained": [rf"\eta^2 = \frac{{\text{{Var}}(E[Y \mid X])}}{{\text{{Var}}(Y)}} = \rho^2 \approx {value}", rf"\rho \approx {rho}"]}[d["measure"]]
    return out + [rf"\text{{Cov}}(X,Y) = {link},\; \sigma_X^2 = {vx},\; \sigma_Y^2 = {vy}", r"(X, Y) \text{ : couple gaussien}"]


def _versus(node, solver):
    """Définition de la comparaison, puis forme close entre deux normales."""
    kind, options, d = node.params["kind"], node.params["options"], node.detail[1]
    a, b = map(solver.law, node.inputs)
    value, both = num(d["value"]), getattr(a, "normal", None) and getattr(b, "normal", None)
    where = _where(a, "A") + _where(b, "B")
    if d.get("complex"):
        return _versus_plane(kind, options, d, a, b, value)
    if kind == "distance":
        m = options["measure"]
        if m == "ks":
            return [rf"D = \sup_x \left|F_A(x)-F_B(x)\right| \approx {value}"] + where
        if m == "tv":
            return [rf"V = \frac{{1}}{{2}} \int \left|f_A(x)-f_B(x)\right| dx \approx {value}"] + where
        if m == "w1":
            return [rf"W_1 = \int \left|F_A(x)-F_B(x)\right| dx \approx {value}"] + where
        closed = [r"K = \ln\frac{\sigma_B}{\sigma_A} + \frac{\sigma_A^2+(\mu_A-\mu_B)^2}{2\sigma_B^2} - \frac{1}{2}"] if both else []
        return [rf"K = \int f_A(x) \, \ln\frac{{f_A(x)}}{{f_B(x)}} \, dx \approx {value}"] + closed + where
    if kind == "roc":
        closed = [r"P(B>A) = \Phi\left(\frac{\mu_B-\mu_A}{\sqrt{\sigma_A^2+\sigma_B^2}}\right)"] if both else []
        return [rf"P(B>A) + \frac{{1}}{{2}} P(B=A) \approx {value}"] + closed + where
    if kind == "qq":
        return [rf"r = \text{{corr}}\left(F_A^{{-1}}(p),\, F_B^{{-1}}(p)\right) \approx {value}"] + where
    if kind == "likelihood":
        p = num(options["prior"])
        return [rf"P(A \mid x) = \frac{{p \, f_A(x)}}{{p \, f_A(x)+(1-p) \, f_B(x)}} \approx {value}", rf"p = {p},\; x = {num(options['x'])}"] + where
    n, alpha = d["n"], num(d["alpha"])
    return [rf"P(|T|>c) \approx {value}", rf"T \sim t'_{{{2 * n - 2}}}(\delta),\; \delta = \frac{{\mu_A-\mu_B}}{{\sigma}} \sqrt{{\frac{{{n}}}{{2}}}}",
            rf"c = t_{{{2 * n - 2}}}^{{-1}}\left(1-\frac{{{alpha}}}{{2}}\right)"] + where


def _threshold(node, law, solver):
    x, p, above = node.inputs[0], num(node.params["p"]), node.params["side"] == "above"
    level = f"1-{p}" if above else p
    source, value = solver.law(x), rf" \approx {num(law.values[0])}"
    first = rf"P(X {'>' if above else '<'} s) = {p}"
    if isinstance(source, Discrete):
        s = float(law.values[0])
        got = 1 - float(source.cdf(s)) if above else 1 - source.sf_ge(s)
        return [first.replace("=", r"\le"), rf"s = {num(s)}", rf"P(X {'>' if above else '<'} {num(s)}) = {num(got)}"] \
            + _where(source, "X")
    if source.gamma and source.gamma[0] == 1:
        inner = p if above else rf"\left(1-{p}\right)"
        return [first, rf"s = -{num(source.gamma[1])} \ln {inner}" + value] + _where(source, "X")
    if source.normal:
        mu, sd = source.normal
        front = "" if mu == 0 else num(mu) + "+"
        return [first, rf"s = {front}{num(sd)} \, \Phi^{{-1}}\left({level}\right)" + value]
    order = None
    if x.op == "repeat":
        order = solver.law(x.inputs[0]), x.params
    elif x.op == "reduce" and _same_components(x.inputs[0], solver) and solver.iid(x.inputs[0]):
        order = solver.law(x.inputs[0][0]), {"n": x.inputs[0].dim, **x.params}
    if order and order[1]["agg"] in ("kth_largest", "kth_smallest") and isinstance(order[0], Continuous):
        one, n = order[0], order[1]["n"]
        k = order[1]["k"] if order[1]["agg"] == "kth_largest" else n - order[1]["k"] + 1
        if k == 1:
            s = rf"s = F_1^{{-1}}\left(\left({level}\right)^{{1/{n}}}\right)"
        elif k == n:
            q = p if above else rf"\left(1-{p}\right)"
            s = rf"s = F_1^{{-1}}\left(1-{q}^{{1/{n}}}\right)"
        else:
            s = rf"s = F_1^{{-1}}\left(1-q\right),\; I_q\left({k},\, {n - k + 1}\right) = {p if above else '1-' + p}"
        return [first, s + ("" if 1 < k < n else value)] + ([f"s {value.strip()}"] if 1 < k < n else []) \
            + (_where(one, "1") or [r"F_1 : \text{répartition d'un seul tirage}"])
    return [first, rf"s = F_X^{{-1}}\left({level}\right)" + value] + _where(source, "X")


def _given(node, law, solver):
    """Loi conditionnelle ; § tient la place de la condition, écrite en clair à la fin (« X > 11 »)."""
    text, long = condition(node, solver)
    return [t.replace("§", text) for t in _given_lines(node, law, solver)] + ([long] if long else [])


def _given_lines(node, law, solver):
    x, cond = node.inputs
    known = _family(law)
    if cond.op == "eq" and solver._given_equal(x, cond) is not None:
        return [known[0].replace("X ", r"X \mid § \, ", 1), *known[1:], r"\text{loi de } X \text{ sachant l'égalité } §"]
    how, region, p = solver.how.get((x, cond), (None, None, None))
    if how == "free":           # la condition ne change rien
        return describe(x, solver) + [r"§ \text{ sans lien avec } X"]
    p = given_probability(node, solver) if p is None else p
    chance = [f"P(§) = {num(p)}"] if p is not None else []
    if isinstance(law, Discrete):
        return _given_discrete(node, law, solver, known, p) + chance
    if known:           # la loi obtenue porte un nom : c'est elle, la réponse
        return [known[0].replace("X", r"X \mid §", 1), *(re.sub(r"^([fF])\(x\)", r"\1(x \\mid §)", t) for t in known[1:])] + chance
    below = num(p) if p is not None else "P(§)"
    if how == "swap":
        return [rf"f(x \mid §) = \frac{{1}}{{{below}}} \cdot \frac{{d}}{{dx}} P(X \le x,\; §)"] + chance
    if how == "through":
        return [r"f(x \mid §) = \int f(x \mid S=s) \, f_{S \mid §}(s) \, ds", r"S : \text{variable commune à } X \text{ et à } §"] + chance
    base = solver.law(x)
    top, support = density(base) or ("f_X(x)", "")
    if how == "region":         # la densité de X, gardée seulement où la condition est vraie, puis remontée pour faire 1
        where = _interval([(max(a, base.lo), min(b, base.hi)) for a, b in region if max(a, base.lo) < min(b, base.hi)], base)
        own = _family(base) or [""]
        name = [rf"{own[0].replace('X', 'X ' + chr(92) + 'mid §', 1)} \text{{ restreinte à }} {where}"] if r"X \sim" in own[0] else []
        return [rf"f(x \mid §) = {_divided(top, below)},\; {where}"] + chance + name
    seen = _chance_at(x, cond, solver) or r"P(§ \mid X=x)"
    return [rf"f(x \mid §) = {_divided(top, below)} \, {seen}" + (rf",\; {support}" if support else "")] + chance + ([] if density(base) else _where(base))


def _divided(top, below):
    """top / below, sans empiler les fractions quand top commence par 1/…"""
    start = r"\frac{1}{"
    return start + below + r" \cdot " + top[len(start):] if top.startswith(start) else rf"\frac{{1}}{{{below}}} \cdot {top}"


def _chance_at(x, cond, solver):
    """P(C | X = x) écrite avec Φ, quand tout le reste de la condition est gaussien : X > Y, X + Y > 2…"""
    if cond.op not in ("gt", "ge") or x.dim or x.is_complex:
        return None
    own, a, b = (solver._linear(i) for i in (x, *cond.inputs))
    if not (own and a and b) or len(own[0]) != 1:
        return None
    (source, scale), = own[0].items()
    if scale.shape != (1, 1) or source.is_complex:
        return None
    gap = dict(a[0])
    for s, m in b[0].items():
        gap[s] = gap[s] - m if s in gap else -m
    if source not in gap or any(m.shape != (1, 1) or s.is_complex for s, m in gap.items()):
        return None
    slope = float(gap.pop(source)[0, 0] / scale[0, 0])
    laws = [(float(m[0, 0]), solver.law(s).normal) for s, m in gap.items()]
    middle = float(np.ravel(a[1])[0] - np.ravel(b[1])[0] - slope * np.ravel(own[1])[0]) + sum(m * l[0] for m, l in laws)
    spread = sum((m * l[1]) ** 2 for m, l in laws) ** .5
    if not spread or not slope:
        return None
    front = "x" if slope == 1 else "-x" if slope == -1 else num(slope) + " x"
    return rf"\Phi\left({_over(front + (_signed(-middle) if middle else ''), spread)}\right)"


def density(law, var="x"):
    """(densité, où elle vaut) d'une loi continue connue, ou None. Écrite en entier, constantes comprises."""
    if not isinstance(law, Continuous):
        return None
    name, p = law.family or (None, None)
    if name == "weibull":
        k, s = p
        u = _over("x", s)
        lead = "" if k == s else _over(num(k), s) + " "
        power = lambda e: "" if e == 0 else u if e == 1 else rf"{u if u == 'x' else rf'{chr(92)}left({u}{chr(92)}right)'}^{{{num(e)}}}"
        out = lead + power(k - 1) + rf" e^{{-{power(k)}}}", r"x \ge 0"
    elif name == "student":
        from scipy.special import gammaln
        n, m, s = p
        t = _shift("x", m) if m else "x"
        square = rf"{t}^2" if s == 1 else rf"\left(\frac{{{t}}}{{{num(s)}}}\right)^2"
        c = float(np.exp(gammaln((n + 1) / 2) - gammaln(n / 2)) / np.sqrt(n * np.pi) / s)
        out = rf"{num(c)} \left(1+\frac{{{square}}}{{{num(n)}}}\right)^{{-{num((n + 1) / 2)}}}", ""
    elif name == "gev":
        m, s, k = p
        u, lead = _over(_shift("x", m) if m else "x", s), "" if s == 1 else rf"\frac{{1}}{{{num(s)}}} "
        core = rf"\left(1+{num(k)} {u}\right)"
        out = (rf"{lead}e^{{-{u}-e^{{-{u}}}}}", "") if abs(k) < 1e-9 else (rf"{lead}{core}^{{{num(-1 / k - 1)}}} e^{{-{core}^{{{num(-1 / k)}}}}}", rf"1+{num(k)} {u} > 0")
    elif name == "pert":
        from scipy.special import beta
        a, m, b = p
        k, n = 1 + 4 * (m - a) / (b - a), 1 + 4 * (b - m) / (b - a)
        c = float(1 / beta(k, n) / (b - a) ** (k + n - 1))
        part = lambda t, e: "" if e == 0 else rf"{t}" if e == 1 else rf"{t}^{{{num(e)}}}"
        out = rf"{num(c)} {part(rf'{chr(92)}left(x{_signed(a)}{chr(92)}right)', k - 1)} {part(rf'{chr(92)}left({num(b)}-x{chr(92)}right)', n - 1)}", rf"{num(a)} \le x \le {num(b)}"
    else:
        line = next((t for t in _family(law) or [] if t.startswith("f(x) = ")), None)
        if line is None or name in ("rice", "drawn"):
            return None
        line = line.replace(r"\frac{1}{1}", "1").replace("x^{1} ", "x ").replace("(1-x)^{1}", "(1-x)").replace("x^{0} ", "").replace("(1-x)^{0}", "")
        out = (*line[7:].split(r",\; ", 1), "")[:2]
    # le x de \exp, \max… ne se touche pas : seul un x isolé est la variable
    return tuple(re.sub(r"(?<![A-Za-z\\])x(?![A-Za-z])", var, t) for t in out)


def _densities(laws, names, letters):
    """Lignes « f_X(x) = … » des entrées, une seule fois par loi."""
    out = []
    for law, name, v in zip(laws, names, letters):
        d = (ink := INK.get()) and ink.density(law, v) or density(law, v)
        if d:
            out.append(rf"f_{{{name}}}({v}) = {d[0]}" + (rf",\; {d[1]}" if d[1] else ""))
    return out


def _interval(region, law):
    """« x > 11 », « 0 < x < 1 », ou plusieurs morceaux. Un bord naturel de la loi (x ≥ 0) se tait."""
    out = []
    for a, b in region:
        low, high = a > law.lo, b < law.hi
        out.append(rf"{num(a)} < x < {num(b)}" if high and (low or np.isfinite(a)) else rf"x < {num(b)}" if high else rf"x > {num(a)}")
    return r" \text{ ou } ".join(out)


def _given_discrete(node, law, solver, known, p):
    x = node.inputs[0]
    table = known or [t.replace("=x)", r"=x \mid §)") if "=x)" in t else re.sub(r"P\(X=([^)]*)\)", r"P(X=\1 \\mid §)", t) for t in _table(law)]
    if set(law.values) == {0, 1} and not known:           # un oui ou non : une seule probabilité suffit
        table = [rf"P(X=1 \mid §) = {num(law.probs[law.values == 1][0])}"]
    rule = r"P(X=x \mid §) = \frac{P(X=x,\; §)}{P(§)}"
    try:
        base = solver.law(x)
    except Exception as e:
        if type(e).__name__ != "NotExact":
            raise
        return table + [rule]
    own = isinstance(base, Discrete) and _discrete_family(base)
    if own and not table and p is not None and solver.how.get((x, node.inputs[1]), "")[:1] == ("tail",):          # très loin : la liste des valeurs de X s'arrête avant
        first, last = law.values[0], law.values[-1]
        where = rf"x \ge {num(first)}" if first > base.mean else rf"x \le {num(last)}"
        formula = re.sub(r",\\; .*$", "", own[1].split(" = ", 1)[1])
        return [rf"P(X=x \mid §) = \frac{{1}}{{{num(p)}}} \cdot {formula},\; {where}"]
    if own and not table and p:
        kept = np.isin(base.values, law.values)
        at = np.flatnonzero(kept)
        same = np.allclose(law.probs, base.probs[kept] / base.probs[kept].sum(), rtol=1e-6) if kept.sum() == len(law.values) else False
        if same and at[-1] - at[0] + 1 == len(at):
            low, high = at[0] > 0, at[-1] < len(base.values) - 1
            a, b = num(law.values[0]), num(law.values[-1])
            where = rf"{a} \le x \le {b}" if low and high else rf"x \ge {a}" if low else rf"x \le {b}"
            formula = re.sub(r",\\; .*$", "", own[1].split(" = ", 1)[1])
            return [rf"P(X=x \mid §) = \frac{{1}}{{{num(p)}}} \cdot {formula},\; {where}", rf"{own[0].replace('X', 'X ' + chr(92) + 'mid §', 1)} \text{{ restreinte à }} {where}"]
    return table + [rule]


def condition(node, solver, read=None):
    """(écriture de la condition, ligne qui l'explique ou ""). Trop longue pour une formule, elle s'y appelle C.
    `read` : lecteur des nombres fixes, pour les écrire avec les lettres des variables."""
    x, cond = node.inputs
    text = spell(cond, x, solver, read)
    how, region, _ = solver.how.get((x, cond), (None, None, None))
    if text is None and how == "region":
        text = _capital(_interval(region, solver.law(x)))
    if text is None:
        return "C", ""
    seen = re.sub(r"\\text|\\(ge|le)(?![a-z])|\\[a-z]+|[{}]", lambda m: "≥" if m[1] else "", text)
    return (text, "") if len(seen) <= 26 else ("C", rf"C \text{{ : }} {text}")


def spell(cond, x, solver, read=None):
    """Une condition en clair : « X > 11 », « 2 ≤ X ≤ 5 », « Total > 8 et X < 3 ». None si on ne sait pas l'écrire."""
    read = read or fixed_in(solver)

    def who(n):
        if n is x:
            return "X", False
        fixed = read(n)
        return (fixed[0], True) if fixed else (rf"\text{{{_plain(solver.names[n])}}}", False) if n in solver.names else (None, False)

    def relation(n, no=False):          # (gauche, signe, droite), le nombre à droite ; `no` : le contraire
        (a, fixed), (b, _) = map(who, n.inputs)
        if a is None or b is None:
            return None
        sign = {"gt": ">", "ge": r"\ge", "eq": "="}[n.op]
        a, sign, b = (b, {">": "<", r"\ge": r"\le", "=": "="}[sign], a) if fixed else (a, sign, b)
        return a, {">": r"\le", r"\ge": "<", "<": r"\ge", r"\le": ">", "=": r"\ne"}[sign] if no else sign, b

    def write(n, no=False):
        if n.op in ("gt", "ge", "eq"):
            r = relation(n, no)
            return r and " ".join(r)
        if n.op == "sub" and (read(n.inputs[0]) or ("", 0))[1] == 1:
            return write(n.inputs[1], not no)
        if n.op in ("kth", "mul") and len(n.inputs) > 1:
            size = len(n.inputs)
            k = n.params["k"] if n.op == "kth" else size
            if k in (1, size):
                every = (k == size) != no
                two = [relation(i, no) for i in n.inputs] if every and size == 2 and all(i.op in ("gt", "ge") for i in n.inputs) else []
                if len(two) == 2 and all(two) and two[0][0] == two[1][0]:            # 2 ≤ X ≤ 5
                    low, high = ([r for r in two if r[1] in signs] for signs in ((">", r"\ge"), ("<", r"\le")))
                    if low and high:
                        return f"{low[0][2]} {'<' if low[0][1] == '>' else chr(92) + 'le'} {low[0][0]} {high[0][1]} {high[0][2]}"
                parts = [write(i, no) for i in n.inputs]
                return None if None in parts else (r" \text{ et } " if every else r" \text{ ou } ").join(parts)
        name = solver.names.get(n)
        return rf"\text{{{'non ' * no}« {_plain(name)} »}}" if name else None
    return write(cond)


def _capital(text):
    return re.sub(r"(?<![A-Za-z])x(?![A-Za-z])", "X", text)


def _plain(name):
    return re.sub(r"[\\{}$%#&_^~§]", " ", str(name)).strip()


def given_probability(node, solver):
    """Probabilité de la condition, ou None si elle n'est pas connue exactement."""
    try:
        law = solver.law(node.inputs[1])
    except Exception as e:
        if type(e).__name__ != "NotExact":
            raise
        return None
    return float(law.probs[law.values != 0].sum()) if isinstance(law, Discrete) else 1.0


def independent(n):
    return rf"{n} \; \text{{éléments indépendants, chacun de cette loi}}"


def describe_component(x, solver):
    """Formule commune à toutes les composantes d'un vecteur simulé, si elle existe :
    leur loi jointe n'est pas connue, mais chacune, prise seule, l'est."""
    try:
        keys = {_identity(solver.law(x[i])) for i in range(x.dim)}
        return describe(x[0], solver) if len(keys) == 1 and None not in keys else []
    except Exception as e:
        if type(e).__name__ != "NotExact":
            raise
        return []


def _identity(law):
    """De quoi reconnaître deux lois égales, ou None si la loi n'a pas de nom."""
    def close(*xs):
        return tuple(complex(f"{complex(x).real:.9g}") + 1j * float(f"{complex(x).imag:.9g}") for x in xs)
    if isinstance(law, NoisyCircle):
        return "noisy", law.circle.phases, close(law.circle.radius, law.var)
    if isinstance(law, Circle):
        return "circle", law.phases, close(law.radius)
    if isinstance(law, ComplexNormal):
        return "cn", close(law.mean, law.var)
    if isinstance(law, Discrete):
        return ("point", close(law.values[0])) if law.is_point else None
    named = law.normal and ("normal", law.normal) or law.gamma and ("gamma", law.gamma) or law.family
    return named and (named[0], close(*named[1]))


def _same_components(x, solver):
    if solver.iid(x):
        return True
    while x.op == "apply":
        x = x.inputs[0]
    moments = solver._moments(x)
    if moments is None:
        return False
    mean, cov, _ = moments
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
        if n == 2 and any(discrete) and laws[discrete.index(True)].is_point:          # une constante : Y = X + 32
            c, at = laws[discrete.index(True)].values[0], discrete.index(True)
            if op in ("add", "sub") and at == 1:
                c = c if op == "add" else -c
                line = rf"Y = X {'+' if c >= 0 else '-'} {num(abs(c))}"
            else:
                left, right = (num(c), "X") if at == 0 or op == "mul" else ("X", num(c))
                line = rf"Y = X + {num(c)}" if op == "add" else rf"Y = \frac{{{left}}}{{{right}}}" if op == "div" else rf"Y = {left}{sign}{right}"
            if op == "div" and at == 0:
                u = laws[1].family[1] if laws[1].family and laws[1].family[0] == "uniform" else None
                if u and u[0] * u[1] > 0:           # la densité s'écrit en entier
                    lo, hi = sorted((c / u[0], c / u[1]))
                    return [rf"f_Y(y) = \frac{{{num(abs(c) / (u[1] - u[0]))}}}{{y^2}},\; {num(lo)} \le y \le {num(hi)}", line] + _where(laws[1], "X")
                return [line, rf"f_Y(y) = \frac{{{num(abs(c))}}}{{y^2}} \, f_X\left(\frac{{{num(c)}}}{{y}}\right)"] + _where(laws[1], "X")
            return [line] + _where(laws[1 - at], "X")
        if n == 2 and not any(discrete) and all(isinstance(l, Continuous) for l in laws):
            inside = {"add": r"f_X(x) \, f_Y(z-x) \, dx", "sub": r"f_X(x) \, f_Y(x-z) \, dx", "mul": r"\frac{1}{|x|} \, f_X(x) \, f_Y\left(\frac{z}{x}\right) dx",
                      "div": r"|y| \, f_X(z y) \, f_Y(y) \, dy"}[op]
            return [rf"f_Z(z) = \int {inside}"] + _densities(laws, "XY", "xy")
        if op == "add" and not any(discrete) and all(isinstance(l, Continuous) for l in laws):
            star = " * ".join(f"f_{i + 1}" for i in range(n)) if n <= 6 else rf"f_1 * \ldots * f_{{{n}}}"
            return [rf"f_Z(z) = \left({star}\right)(z)", r"(f * g)(z) = \int f(x) \, g(z-x) \, dx"] + _densities(laws, [str(i + 1) for i in range(n)], ["x"] * n)
        if op == "div" and discrete[0]:
            return [r"P(Z \le z) = \sum_x P(X=x) \, P(x/Y \le z)"] + inputs()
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
        for i, name in enumerate("AB"):         # comparaison à un nombre
            if discrete[1 - i] and laws[1 - i].is_point:
                v = num(laws[1 - i].values[0])
                left = f"1-F_A({v})" if i == 0 else f"F_B({v})"
                return [rf"P({'A' if i == 0 else v} {rel} {v if i == 0 else 'B'}) = {left} = {p}"] + _where(laws[i], name)
        if discrete[1]:
            return [rf"P(A {rel} B) = \sum_b P(B=b) \left(1-F_A(b)\right) = {p}"] + inputs(["A", "B"])
        if discrete[0]:
            return [rf"P(A {rel} B) = \sum_a P(A=a) \, F_B(a) = {p}"] + inputs(["A", "B"])
        if not (laws[0].normal and laws[1].normal):
            return [rf"P(A {rel} B) = \int \left(1-F_A(x)\right) f_B(x) \, dx = {p}"] + inputs(["A", "B"])
        return [rf"P(A {rel} B) = \Phi\left(\frac{{\mu_A-\mu_B}}{{\sqrt{{\sigma_A^2+\sigma_B^2}}}}\right) = {p}"]
    if op == "where":
        if not discrete[0]:
            return [r"P(\text{si} \ne 0) = 1"]
        p = float(laws[0].probs[laws[0].values != 0].sum())
        yes, no = (ink := INK.get()) and ink.chance(laws[0]) or (num(p), num(1 - p))
        yes, no = (t if re.fullmatch(r"[\w{},\\]+", t) else rf"\left({t}\right)" for t in (yes, no))
        return [rf"F(x) = {yes} \, F_A(x) + {no} \, F_B(x)"] \
            + _where(laws[1], "A") + _where(laws[2], "B")
    if op == "convert":
        full, bits = node.params["full"], node.params["bits"]
        if not bits:
            return [r"Y = X"] + inputs()
        d = 2 * full / 2 ** bits
        return [rf"Y = \Delta \left(k+\frac{{1}}{{2}}\right), \; k = \lfloor X/\Delta \rfloor",
                rf"\Delta = \frac{{2A}}{{2^{{{bits}}}}} = {num(d)}, \; |Y| \le {num(full - d / 2)}",
                r"P(Y=y) = F_X\left(y+\frac{\Delta}{2}\right)-F_X\left(y-\frac{\Delta}{2}\right)"] + inputs()
    f = node.params["f"]
    if discrete[0]:
        g = {"abs": "|x|", "square": "x^2", "abs2": "|x|^2", "sqrt": r"\sqrt{x}", "exp": "e^x",
             "log": r"\ln x", "db": r"10 \log_{10} x", "db20": r"20 \log_{10} |x|"}.get(f, "g(x)")
        return [rf"P(Y=y) = \sum_{{{g}=y}} P(X=x)"] + inputs()
    if f == "db":
        return [r"Y = 10 \log_{10} X", r"F(y) = F_X\left(10^{y/10}\right)"] + inputs()
    if f == "db20":
        x = "X" if not getattr(laws[0], "is_complex", False) else "Z"
        return [rf"Y = 20 \log_{{10}} |{x}|", rf"F(y) = P\left(|{x}| \le 10^{{y/20}}\right)"] + inputs([x])
    return [{"abs": r"F(y) = F_X(y)-F_X(-y),\; y \ge 0",
             "square": r"F(y) = F_X(\sqrt{y})-F_X(-\sqrt{y}),\; y \ge 0",
             "abs2": r"F(y) = F_X(\sqrt{y})-F_X(-\sqrt{y}),\; y \ge 0",
             "exp": r"F(y) = F_X(\ln y),\; y > 0", "log": r"F(y) = F_X(e^y)",
             "sqrt": r"F(y) = F_X(y^2),\; y \ge 0"}.get(f, "F(y) = F_X(y)")] + inputs()


# --- espérance ---------------------------------------------------------------------
def _closed_mean(law):
    """(variable, formule littérale, expression chiffrée) d'une loi connue, sinon None."""
    if isinstance(law, (VectorNormal,)):
        return (r"\mathbf{z}" if law.is_complex else r"\mathbf{x}"), r"\mathbf{\mu}", ""
    if isinstance(law, (Circle, NoisyCircle)):
        return "Z", "0", ""
    if isinstance(law, ComplexNormal):
        return "Z", r"\mu", num(law.mean)
    if isinstance(law, Discrete):
        if law.is_point:
            return "X", num(law.values[0]), ""
        if law.family and law.family[0] == "binom":
            n, p = law.family[1]
            return "X", "n p", rf"{n} \cdot {num(p)}"
        if law.family and law.family[0] == "poisson":
            return "X", r"\lambda", num(law.family[1][0])
        return None
    if law.normal:
        return "X", r"\mu", num(law.normal[0])
    if law.gamma:
        k, t = law.gamma
        return ("X", r"\theta", num(t)) if k == 1 else ("X", r"k \theta", rf"{num(k)} \cdot {num(t)}")
    if law.family is None:
        return None
    name, p = law.family
    if name == "uniform":
        return "X", r"\frac{a+b}{2}", rf"\frac{{{num(p[0])}{'-' if p[1] < 0 else '+'}{num(abs(p[1]))}}}{{2}}"
    if name == "beta":
        return "X", r"\frac{\alpha}{\alpha+\beta}", rf"\frac{{{num(p[0])}}}{{{num(p[0])}+{num(p[1])}}}"
    if name == "rayleigh":
        return "X", r"\frac{\sqrt{\pi \sigma^2}}{2}", rf"\frac{{\sqrt{{\pi \cdot {num(p[0])}}}}}{{2}}"
    if name == "rice":
        return "X", r"\frac{\sqrt{\pi \sigma^2}}{2} L_{1/2}\left(-\frac{|\mu|^2}{\sigma^2}\right)", ""
    if name == "ncx2":
        k = "" if p[0] == 1 else f"{p[0]} "
        return "X", rf"E+{k}\sigma^2", rf"{num(p[1])}+{num(p[0] * p[2])}"
    if name == "lognormal":
        return "X", r"e^{\mu+\frac{\sigma^2}{2}}", rf"e^{{{num(p[0])}+\frac{{{num(p[1] ** 2)}}}{{2}}}}"
    if name == "arcsine":
        return "X", "0", ""
    if name == "nakagami":
        return "X", r"\frac{\Gamma\left(m+\frac{1}{2}\right)}{\Gamma(m)} \sqrt{\frac{\Omega}{m}}", ""
    if name == "weibull":
        return "X", r"\lambda \, \Gamma\left(1+\frac{1}{k}\right)", rf"{num(p[1])} \cdot \Gamma\left(1+{_over('1', p[0])}\right)"
    if name == "student" and p[0] > 1:
        return "X", r"\mu", num(p[1])
    if name == "k":
        return "X", r"\frac{\sqrt{\pi}}{2} \frac{\Gamma\left(\nu+\frac{1}{2}\right)}{\Gamma(\nu)} \sqrt{\frac{\Omega}{\nu}}", ""
    return None


def _order_mean(law, n, agg, k):
    """k-ième de n tirages indépendants : formes closes classiques."""
    if agg not in ("kth_largest", "kth_smallest") or not isinstance(law, Continuous):
        return None
    k = k if agg == "kth_largest" else n - k + 1
    if law.gamma and law.gamma[0] == 1:
        return (rf"\theta \sum_{{j={k}}}^{{{n}}} \frac{{1}}{{j}}",
                rf"{num(law.gamma[1])} \left(\frac{{1}}{{{k}}}+\ldots+\frac{{1}}{{{n}}}\right)" if n > k else "")
    if law.family and law.family[0] == "uniform":
        a, b = law.family[1]
        return rf"a+(b-a) \frac{{{n - k + 1}}}{{{n + 1}}}", ""
    return None


def _equals(value, shown=""):
    """« = 0,5 », ou « ≈ 0,8845 » si l'affichage arrondit."""
    text = num(value)
    if isinstance(value, Tiny):
        return r" \approx " + text
    if text == shown:
        return ""
    back = complex(float(f"{value.real:.4g}"), float(f"{value.imag:.4g}"))
    exact = abs(back - value) <= 1e-9 * max(abs(value), 1e-9)
    return (" = " if exact else r" \approx ") + text


def expectation(node, solver):
    """Espérance d'un résultat exact, en une ligne LaTeX : formule puis valeur."""
    law = solver.law(node)
    if node.op == "versus":         # un nombre : son espérance n'apprend rien
        return ""
    if node.op == "detect":
        return "E[Y] = P_D" + _equals(law.mean)
    if solver.iid(node):
        return expectation(node[0], solver)
    if isinstance(law, MixedVector):
        return r"E[X] = \left(E[X_1], \ldots, E[X_{%d}]\right)" % law.dim
    if node.op == "given" and not np.isnan(law.mean):
        return rf"E[X \mid {condition(node, solver)[0]}]" + _equals(law.mean)
    if node.op == "apply" and node.params["f"] in ("db", "db20") and isinstance(law, Continuous) and not law.normal:
        from .engine import _apply
        source = solver.law(node.inputs[0])
        power = source if node.params["f"] == "db" else _apply("abs2", source)
        if getattr(power, "gamma", None) and power.gamma[0] == 1:
            x = "X" if node.params["f"] == "db" else "|Z|^2" if node.inputs[0].is_complex else "X^2"
            return rf"E[Y] = 10 \log_{{10}} E[{x}] - \frac{{10 \gamma}}{{\ln 10}}" + _equals(law.mean)
    line = scaled(node, fixed_in(solver))
    if line and not (isinstance(law, Discrete) and law.is_point) and not np.isnan(law.mean):
        return f"E[Y] = {line[3].replace('X', 'E[X]')}" + _equals(law.mean)
    closed = _closed_mean(law)
    if closed:
        var, formula, numbers = closed
        line = f"E[{var}] = {formula}" + (f" = {numbers}" if numbers else "")
        return line if node.dim else line + _equals(law.mean, numbers or formula)
    if np.isnan(law.mean):
        return r"E[Y] \; \text{: infinie, ou trop sensible à la queue pour être calculée}"
    value = _equals(law.mean)
    if node.op in ("repeat", "component", "reduce"):
        if node.op == "component" and node.inputs[0].op == "repeat":
            source = node.inputs[0]
            inner, p = solver.law(source.inputs[0][node.params["i"]]), source.params
        elif node.op == "repeat":
            inner, p = solver.law(node.inputs[0]), node.params
        elif node.op == "reduce" and _same_components(node.inputs[0], solver):
            inner, p = solver.law(node.inputs[0][0]), {"n": node.inputs[0].dim, **node.params}
        else:
            inner = None
        if inner is not None:
            if p["agg"] in ("sum", "mean"):
                front = rf"{p['n']} \, " if p["agg"] == "sum" else ""
                return rf"E[Y] = {front}E[X]" + value
            order = _order_mean(inner, **p)
            if order:
                return f"E[Y] = {order[0]}" + (f" = {order[1]}" if order[1] else "") + value
    if node.op in ("add", "sub") and len(node.inputs) == 2:      # vrai même si X et Y sont liés
        from .engine import NotExact
        try:
            fixed = solver.law(node.inputs[1])
        except NotExact:
            fixed = None
        if isinstance(fixed, Discrete) and fixed.is_point:
            c = fixed.values[0] if node.op == "add" else -fixed.values[0]
            return rf"E[Y] = E[X] {'+' if c >= 0 else '-'} {num(abs(c))}" + value
        return rf"E[Z] = E[X] {'+' if node.op == 'add' else '-'} E[Y]" + value
    if node.op == "add":
        return rf"E[Z] = \sum_{{i=1}}^{{{len(node.inputs)}}} E[X_i]" + value
    if node.op == "mul" and len(node.inputs) == 2 and solver._shared(node, {}) is None:
        return r"E[Z] = E[X] \, E[Y]" + value
    if node.op in ("gt", "ge", "eq"):
        rel = {"gt": ">", "ge": r"\ge", "eq": "="}[node.op]
        return rf"E[Y] = P(A {rel} B)" + value
    if isinstance(law, Discrete):
        return r"E[X] = \sum_x x \, P(X=x)" + value
    if law.lo >= 0:
        return r"E[X] = \int_0^{\infty} \left(1-F(x)\right) dx" + value
    return r"E[X] = \int_0^{\infty} \left(1-F(x)\right) dx - \int_{-\infty}^0 F(x) \, dx" + value
