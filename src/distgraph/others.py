"""X sachant une condition posée sur un autre bloc : « X sachant X + Y > k », « X sachant X > Y », « X + Y sachant X > k ».

La moyenne s'écrit avec les variables quand une propriété simple s'applique :
- linéarité : ce qui ne dépend pas de la condition garde sa moyenne ;
- partage : pour des gammas de même échelle, des Poisson ou des binomiales de même p, X prend en moyenne une part fixe du total ;
- absence de mémoire des exponentielles.
Sinon, `rest` donne P(condition | X = x), ce qu'il faut pour écrire l'intégrale.
"""
from __future__ import annotations

from itertools import combinations

import sympy as sp

from . import uniforms
from .counts import Counted, _ends, keep, law_of
from .expected import _about, _clip, _need, _truncated
from .formulas import _plain
from .laws import Discrete
from .literal import _bounds, _mass, _wrapped, meaning, terms, tex, values_of

X = sp.Symbol("x", positive=True)


class Answer:
    """`mean` et `chance` : expressions ; `line(P)` : la moyenne écrite à partir de P ; `mass` : P(condition) écrite."""

    def __init__(self, mean, line, chance=None, mass=None, notes=(), extra=()):
        self.mean, self.line, self.chance, self.mass, self.notes = mean, line, chance, mass, list(notes)
        self.extra = list(extra)          # définitions à montrer aussi sur le bloc
        self.long = False                 # P(condition) trop longue pour être recopiée dans la moyenne


def _is_free(line):
    return line("P(A)") == line("P(B)")


def _event(cond, solver):
    """(forme linéaire comparée, sa constante, bornes, dehors, bloc comparé, valeurs entières ?)."""
    s = _about(cond, solver)
    if s is None:
        a, b = (terms(i, solver) for i in cond.inputs)
        _need(a and b)
        form = dict(a[0])
        for n, k in b[0].items():
            form[n] = form.get(n, 0) - k
        form, shift = {n: k for n, k in form.items() if k != 0}, a[1] - b[1]
    else:
        found = terms(s, solver)
        _need(found)
        form, shift = found
    _need(form)
    whole = all(isinstance(solver.solver.law(n), Discrete) for n in form)
    if s is None:
        ends, outside = (sp.Integer(1 if whole and cond.op == "gt" else 0), None), False
    else:
        find = _ends if whole else _bounds
        ends, outside = find(cond, s, solver), False
        if not ends:
            ends, outside = find(cond, s, solver, no=True), True
        _need(ends and not (outside and None in ends))
    if whole:
        _need(all(k in (1, -1) for k in form.values()) and shift.is_Integer)
    ends = tuple(e if e is None or shift == 0 else e - shift for e in ends) if shift != 0 else ends
    return form, ends, outside, s, whole


def _scaled(ends, k, env):
    """Bornes de Z quand k·Z est entre `ends`."""
    low, high = (e if e is None or k == 1 else sp.simplify(e / k) for e in ends) if k != 1 else ends
    return (low, high) if float(sp.N(k.subs(env) if hasattr(k, "subs") else k)) > 0 else (high, low)


def _apart(expected, nodes):
    """Les blocs n'ont aucun tirage commun."""
    leaves = [expected.leaves(n) for n in nodes]
    for a, b in combinations(leaves, 2):
        _need(not any(x is y and (i is None or j is None or i == j) for x, i in a for y, j in b))


def solve(expected, node):
    """`Answer`, ou `Unknown`."""
    solver, env, (x, cond) = expected.literal, values_of(node), node.inputs
    own = terms(x, solver)
    _need(own and own[0])
    form, ends, outside, s, whole = _event(cond, solver)
    _apart(expected, {*own[0], *form})
    fixed, parts = own[1] + sp.Add(*(k * expected.mean(n) for n, k in own[0].items() if n not in form)), []
    for n, k in own[0].items():
        if n in form:
            parts.append((k, _part(expected, n, form, ends, outside, whole, env, solver.solver.names.get(s), n is x)))
    _need(parts)
    first = parts[0][1]
    mean = fixed + sp.Add(*(k * a.mean for k, a in parts))
    if len(parts) == 1 and fixed == 0 and parts[0][0] == 1:
        line = first.line
    elif all(_is_free(a.line) for _, a in parts):
        line = lambda P: tex(mean)
    else:
        def line(P):
            out = "" if fixed == 0 else tex(fixed)
            for k, a in parts:
                minus = k.could_extract_minus_sign()
                size, body = -k if minus else k, a.line(P)
                body = body if size == 1 and not minus else rf"\left({body}\right)"
                out += (" - " if minus else " + " if out else "") + ("" if size == 1 else _wrapped(tex(size)) + r" \, ") + body
            return out
    out = Answer(mean, line, first.chance, first.mass, first.notes, first.extra)
    out.long = first.long
    return out


def chance(expected, cond):
    """(P(condition), écriture, où elle vaut) quand la condition porte sur une somme ou une différence sans nom connu."""
    solver, env = expected.literal, values_of(cond)
    form, ends, outside, s, whole = _event(cond, solver)
    _apart(expected, form)
    _need(len(form) > 1)
    found = _part(expected, next(iter(form)), form, ends, outside, whole, env, None, False)
    _need(found.chance is not None and found.mass)
    return found.chance, found.mass, found.extra


def _part(expected, z, form, ends, outside, whole, env, name, itself):
    """Moyenne d'un des blocs de la forme linéaire, sachant qu'elle est entre `ends`."""
    solver = expected.literal
    if len(form) == 1:
        (k,) = form.values()
        ends = _scaled(ends, k, env)
        if whole:
            count = keep(law_of(z, solver), ends, outside, env)
            _need(count)
            count.who = "X" if itself else rf"\text{{{_plain(solver.solver.names[z])}}}" if z in solver.solver.names else "S"
            return Answer(count.mean(), count.line, None, count.mass(), [count.note()] if count.note() else [])
        law, numeric = solver.base(z), solver.solver.law(z)
        _need(law)
        return _alone(law, ends, outside, numeric.lo, numeric.hi, env)
    if len(set(form.values())) == 1:
        found = _share(solver, z, form, ends, outside, whole, env, name)
        if found:
            return found
    _need(not whole)
    if all((solver.law(n) or ("",))[0] == "normal" for n in form):
        laws = {n: solver.law(n) for n in form}
        total = ("normal", sp.Add(*(k * laws[n][1] for n, k in form.items())), sp.Add(*(k ** 2 * laws[n][2] for n, k in form.items())))
        mean, line = _truncated(total, *ends, outside, (laws[z][1], sp.simplify(form[z] * laws[z][2] / sp.sqrt(total[2]))))
        return Answer(mean, line, None, _mass(total, *ends, outside))
    _need(len(form) == 2)
    (y,) = (n for n in form if n is not z)
    laws = [solver.law(n) for n in (z, y)]
    _need(all(laws))
    if laws[0] == laws[1] and form[z] == -form[y] and ends[0] == 0 and ends[1] is None:          # X > Y, même loi : X est le plus grand des deux
        two, up = sp.Integer(2), float(sp.N(sp.sympify(form[z]).subs(env))) > 0
        mean = expected.raw(("order", laws[0], two, sp.Integer(1) if up else two), sp.Integer(1), env)
        return Answer(mean, lambda P: tex(mean), sp.Rational(1, 2), r"\frac{1}{2}")
    if both := uniforms.spans({z: form[z], y: form[y]}, solver, env):
        found = uniforms.given(uniforms.Pair(*both, env), *ends, outside, form[z])
        _need(found)
        mean, line, p, mass, where = found
        out = Answer(mean, line, p, mass, where, where)
        out.long = True
        return out
    _need(all(l[0] == "gamma" and l[1] == 1 for l in laws))
    return _exponentials(laws[0][2], laws[1][2], form[z], form[y], ends, outside, env)


def _alone(law, ends, outside, lo, hi, env):
    low, high, outside = _clip(*ends, outside, lo, hi, env)
    mean, line = _truncated(law, low, high, outside)
    return Answer(mean, line, None, _mass(law, low, high, outside), meaning(law, density=True))


def _share(solver, z, form, ends, outside, whole, env, name):
    """X + Y : X en prend en moyenne une part fixe, quelle que soit la valeur du total."""
    if whole:
        laws = {n: law_of(n, solver) for n in form}
        if not all(laws.values()):
            return None
        kinds = {l[0] for l in laws.values()}
        total = sp.Add(*(l[1] for l in laws.values()))
        ends = _scaled(ends, next(iter(form.values())), env)
        if kinds == {"poisson"}:
            law, front = ("poisson", total), laws[z][1]
        elif kinds == {"binom"} and len({l[2] for l in laws.values()}) == 1:
            law, front = ("binom", total, laws[z][2]), laws[z][1] * laws[z][2]
        else:
            return None
        count = keep(law, ends, outside, env)
        _need(count)
        part = laws[z][1] / total
        count.front, count.who = front, rf"\text{{{_plain(name)}}}" if name else "S"
        line = (lambda P: tex(part * count.low)) if count.point else count.line
        return Answer(part * count.mean(), line, None, count.mass(), [count.note()] if count.note() else [])
    laws = {n: solver.law(n) for n in form}
    if not all(l and l[0] == "gamma" for l in laws.values()) or len({l[2] for l in laws.values()}) > 1:
        return None
    size, shape = laws[z][2], sp.simplify(sp.Add(*(l[1] for l in laws.values())))
    ends = _scaled(ends, next(iter(form.values())), env)
    low, high, outside = _clip(*ends, outside, 0, sp.oo, env)
    law = ("gamma", shape, size)
    mean, line = _truncated(law, low, high, outside)
    part, mass = sp.simplify(laws[z][1] / shape), _mass(law, low, high, outside)
    if shape.is_Integer and shape <= 4 and high is None:          # Γ(3, x) = e^{−x} (x² + 2 x + 2) : tout se simplifie
        above = lambda n: sp.Add(*(sp.factorial(n - 1) / sp.factorial(i) * (low / size) ** i for i in range(int(n))))
        closed = sp.factor(sp.together(part * size * above(shape + 1) / above(shape)))
        return Answer(closed, lambda P: tex(closed), None, rf"{_wrapped(tex(sp.expand(above(shape) / sp.factorial(shape - 1))))} \, {tex(sp.exp(-low / size))}")
    return Answer(part * mean, lambda P: rf"{tex(part)} \, {line(P)}", None, mass)


def _exponentials(a, b, k, j, ends, outside, env):
    """X et Y exponentielles de moyennes a et b, sachant k X + j Y entre deux bornes : la moyenne de X."""
    value = lambda e: float(sp.N(sp.sympify(e).subs(env)))
    up, right = value(k) > 0, value(j) > 0
    a, b, size = a * sp.Abs(k) if k not in (1, -1) else a, b * sp.Abs(j) if j not in (1, -1) else b, sp.Abs(k)
    low, high = ends
    flip = lambda e: None if e is None else -e
    if not up:          # −X ± Y : on change tous les signes
        low, high, right = flip(high), flip(low), not right
    if right:           # X + Y
        low, high, outside = _clip(low, high, outside, 0, sp.oo, env)
        _need(value(a) != value(b))
        chance = lambda t: (a * sp.exp(-t / a) - b * sp.exp(-t / b)) / (a - b)
        return _two_scales(a, b, size, low, high, outside, chance)
    # X − Y
    both, after = a + b, a * b / (a + b)
    fall = lambda t: tex(sp.exp(-t / a if value(t) >= 0 else t / b))

    def chance(t):
        return a / both * sp.exp(-t / a) if value(t) >= 0 else 1 - b / both * sp.exp(t / b)

    def partial(t):
        return chance(t) * (t + a + after) if value(t) >= 0 else a - b / both * sp.exp(t / b) * after

    def shown(t):
        return rf"\frac{{{tex(a)} \, {fall(t)}}}{{{tex(both)}}}" if value(t) >= 0 else rf"1 - \frac{{{tex(b)} \, {fall(t)}}}{{{tex(both)}}}"

    def weighed(t):          # moyenne de X, comptée seulement quand X − Y > t
        return f"W({tex(t)})"

    def defined():
        t, signs = sp.Symbol("t"), {value(e) >= 0 for e in (low, high) if e is not None}
        after_zero = rf"\frac{{{tex(a)} \, {tex(sp.exp(-t / a))}}}{{{tex(both)}}} \left(t + {tex(sp.factor(a + after))}\right)"
        before = rf"{tex(a)} - \frac{{{tex(a * b ** 2)} \, {tex(sp.exp(t / b))}}}{{\left({tex(both)}\right)^{{2}}}}"
        return [rf"W(t) = {after_zero},\; t \ge 0"] * (True in signs) + [rf"W(t) = {before},\; t < 0"] * (False in signs)
    if not outside and None in (low, high):
        t, over = (low, True) if high is None else (high, False)
        if (value(t) >= 0) == over or value(t) == 0:          # sans mémoire : une fois l'écart dépassé, tout recommence
            closed = sp.factor(t + a + after if over else after) / size
            p = a / both * sp.exp(-t / a) if over else b / both * sp.exp(t / b)
            return Answer(closed, lambda P: tex(closed), p, tex(p))
    wrap = lambda text: rf"\left({text}\right)"
    ends = [t for t in (low, high) if t is not None]
    p, m = ([f(t) for t in ends] for f in (chance, partial))
    if len(ends) == 2 and value(high) < 0:          # tout du même côté : sans mémoire
        p, gap = p[0] - p[1], rf"\left({fall(high)} - {fall(low)}\right)"
        m, mass = p * after, rf"{tex(b / both)} \, {gap}"
        if not outside:
            return Answer(after / size, lambda P: tex(sp.factor(after / size)), p, mass)
        top = rf"{tex(a * b ** 2 / both ** 2)} \, {gap}"
    elif len(ends) == 2:
        p, m = p[0] - p[1], m[0] - m[1]
        mass, top = (f"{f(low)} - {wrap(f(high)) if f is shown and value(high) < 0 else f(high)}" for f in (shown, weighed))
    else:
        p, m, mass, top = p[0], m[0], shown(ends[0]), weighed(ends[0])
    if outside or high is not None and low is None:
        p, m = 1 - p, a - m
        mass, top = (f"{whole} - {text if len(ends) == 1 and (value(ends[0]) >= 0 or "W(" in text) or value(ends[-1]) < 0 and len(ends) == 2 else wrap(text)}" for whole, text in (("1", mass), (tex(a), top)))
    front = "" if size == 1 else rf"{_wrapped(tex(size))} \, "
    extra = defined() if "W(" in top else []
    out = Answer(m / size / p, lambda P: rf"\frac{{{top}}}{{{front}{P}}}", p, mass, extra, extra)
    out.long = True
    return out


def _two_scales(a, b, size, low, high, outside, chance):
    """X + Y, exponentielles de moyennes différentes : la moyenne de X s'écrit avec W(t), défini à part : elle serait trop longue."""
    fall = lambda t, m: tex(sp.exp(-t / m))
    side = lambda e: rf"\left({tex(e)}\right)" if e.is_Add else tex(e)
    known = (a - b).is_number
    square = tex((a - b) ** 2) if known else rf"\left({tex(a - b)}\right)^{{2}}"
    first, second = (b, a) if known and a < b else (a, b)
    weigh = lambda t: (t * (a - b) + a * (a - 2 * b)) * sp.exp(-t / a) + b ** 2 * sp.exp(-t / b)
    slope = lambda t: tex(sp.expand(a * (a - 2 * b) + t * (a - b))) if known else rf"{tex(a * (a - 2 * b))} + {side(t)} \left({tex(a - b)}\right)"
    full = lambda t: rf"\left({slope(t)}\right) {fall(t, a)} + {tex(b ** 2)} {fall(t, b)}"
    over = lambda t: rf"\frac{{{tex(first)} \, {fall(t, first)} - {tex(second)} \, {fall(t, second)}}}{{{tex(first - second)}}}"
    front, ends = tex(a / size), [t for t in (low, high) if t is not None]
    extra = [rf"W(t) = {full(sp.Symbol('t'))}"]
    if len(ends) == 2:
        gap, p, rest = weigh(low) - weigh(high), chance(low) - chance(high), outside
        shown, mass = f"W({tex(low)}) - W({tex(high)})", f"{over(low)} - {over(high)}"
    else:
        (t,), rest = ends, high is not None
        gap, p, shown, mass = weigh(t), chance(t), f"W({tex(t)})", over(t)
    mean, kept = a / size * gap / (a - b) ** 2, p
    if rest:
        mean, kept, mass = a / size - mean, 1 - p, f"1 - {mass}" if len(ends) == 1 else rf"1 - \left({mass}\right)"
        line = lambda P: rf"\frac{{{front}}}{{{P}}} \left(1 - \frac{{{shown}}}{{{square}}}\right)"
    else:
        line = lambda P: rf"\frac{{{front}}}{{{P}}} \, \frac{{{shown}}}{{{square}}}"
    out = Answer(mean / kept, line, kept, mass, extra, extra)
    out.long = True
    return out


# --- P(condition | X = x) -------------------------------------------------------
def rest(node, solver):
    """[écriture de P(condition | X = x), ligne qui précise les bornes…], ou None."""
    x, cond = node.inputs
    form, ends, outside, _, whole = _event(cond, solver)
    own, env = terms(x, solver, stop=x), values_of(node)
    if x not in form or len(form) < 2:
        return None
    others = {n: k for n, k in form.items() if n is not x}
    at = tuple(None if e is None else e - form[x] * X for e in ends)
    signs = set(others.values())
    if whole:
        laws = [law_of(n, solver) for n in others]
        if None in laws or len(signs) > 1:
            return None
        if len(laws) == 1:
            law = laws[0]
        elif {l[0] for l in laws} == {"poisson"}:
            law = ("poisson", sp.Add(*(l[1] for l in laws)))
        elif {l[0] for l in laws} == {"binom"} and len({l[2] for l in laws}) == 1:
            law = ("binom", sp.Add(*(l[1] for l in laws)), laws[0][2])
        else:
            return None
        low, high = _scaled(at, next(iter(signs)), env)
        text, edges = Counted(law, low, high, outside, point=low is not None and low is high).mass(), (1, law[1] if law[0] == "die" else None)
        clipped = law[0] in ("die", "geom")
    else:
        if any(isinstance(solver.solver.law(n), Discrete) for n in others):
            return None
        laws = [solver.base(n) for n in others]
        if None in laws:
            return None
        if len(laws) == 1:
            law = laws[0]
        elif all(l[0] == "gamma" for l in laws) and len({l[2] for l in laws}) == 1 and len(signs) == 1:
            law = ("gamma", sp.Add(*(l[1] for l in laws)), laws[0][2])
        elif all(l[0] == "normal" for l in laws):
            pairs = list(zip(laws, others.values()))
            law, signs = ("normal", sp.Add(*(k * l[1] for l, k in pairs)), sp.Add(*(k ** 2 * l[2] for l, k in pairs))), {sp.Integer(1)}
        else:
            return None
        low, high = _scaled(at, next(iter(signs)), env)
        text = _mass(law, low, high, outside)
        clipped, edges = law[0] not in ("normal", "student"), (law[1], law[2]) if law[0] == "uniform" else (0, 1) if law[0] == "beta" else (0, None)
    if not text:
        return None
    shown = [tex(e) for e in (low, high) if e is not None]
    if not clipped:
        return [text, *meaning(law)]
    if whole:
        words = r" \text{ et } ".join(shown)
        return [text, rf"\text{{pour des valeurs de Y possibles, ramenées à 0 ou 1 sinon}}"]
    limit = rf"\text{{ : ramené à }} {tex(sp.sympify(edges[0]))} \text{{ s'il est plus petit}}" if edges[1] is None else rf"\text{{ : ramené entre }} {tex(sp.sympify(edges[0]))} \text{{ et }} {tex(sp.sympify(edges[1]))}"
    return [text, *(t + r" \; " + limit for t in shown), *meaning(law)]
