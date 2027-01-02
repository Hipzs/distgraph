"""Ce que veut dire chaque fonction citée dans les formules d'un bloc : Φ, φ, Γ, F_i, f_X…

`glossary` relit les lignes LaTeX déjà écrites, repère les fonctions, et rend pour chacune une phrase et sa
définition. Pour F_i ou f_X, elle écrit aussi la formule de l'entrée concernée, avec les variables si possible.
"""
from __future__ import annotations

import re

from .engine import NotExact
from .laws import ComplexNormal, Continuous, Discrete

MOST = 6            # entrées détaillées au plus
OPEN = r"(?=\\left\(|\()"
CALL = re.compile(rf"([Ff])_(?:\{{([^{{}}]*)\}}|(\w))(\^\{{-1\}})?{OPEN}")


def _args(text, at):
    """Nombre d'arguments de la parenthèse ouverte en `at`."""
    depth, count = 0, 1
    for i in range(at, len(text)):
        ch = text[i]
        depth += (ch in "({[") - (ch in ")}]")
        if not depth and ch in ")}]":
            break
        if ch == "," and depth == 1 and text[i - 1] != "\\":          # « \\, » est une espace
            count += 1
    return count


def _uses(lines, pattern, count=None):
    """Premières écritures de la fonction dans les lignes, sauf si une ligne la définit déjà."""
    found = []
    for t in lines:
        for m in re.finditer(pattern, t):
            at = t.find("(", m.end())
            if count is None or _args(t, at) == count:
                if m.start() == 0 and (re.match(r"(\\left)?\([a-z]\\?r?i?g?h?t?\) = ", t[m.end():]) or r"\text{ : " in t):
                    return []
                found.append(m)
    return found


def _common(lines, variables):
    """Les fonctions connues de tous les livres."""
    out = []

    def add(name, text, *tex):
        out.append({"name": name, "text": text, "tex": list(tex)})
    has = lambda pattern, count=None: _uses(lines, pattern, count)
    bell = r"\varphi(t) = \frac{1}{\sqrt{2\pi}} e^{-\frac{t^2}{2}}"
    whole = any(re.search(r"\\Phi(\^\{-1\})?" + OPEN, t) for t in lines) and "Phi" not in variables
    if whole or has(r"\\varphi" + OPEN):
        add(r"\varphi", "Densité de la loi normale de moyenne 0 et d'écart-type 1 : la courbe en cloche.", bell)
    if whole:
        add(r"\Phi", "Répartition de cette même loi : la probabilité d'obtenir t ou moins. C'est l'aire sous la cloche, à gauche de t. Elle n'a pas d'écriture plus simple.",
            r"\Phi(t) = \int_{-\infty}^{t} \varphi(u) \, du", r"\Phi(0) = 0{,}5,\; \Phi(1) \approx 0{,}8413,\; \Phi(2) \approx 0{,}9772")
    if has(r"\\Phi\^\{-1\}" + OPEN):
        add(r"\Phi^{-1}", "Le chemin inverse : on donne une probabilité p, on obtient la valeur t.", r"t = \Phi^{-1}(p) \iff \Phi(t) = p", r"\Phi^{-1}(0{,}95) \approx 1{,}645")
    gammas = has(r"\\Gamma" + OPEN, 1)
    if gammas and "Gamma" not in variables:
        add(r"\Gamma", "La fonction Gamma prolonge la factorielle aux nombres à virgule.", r"\Gamma(a) = \int_0^{\infty} u^{a-1} e^{-u} \, du", r"\Gamma(n) = (n-1)! \text{ pour } n \text{ entier}")
    if has(r"\\gamma" + OPEN, 2):
        add(r"\gamma", "La même intégrale que Gamma, arrêtée à x. Divisée par Γ(a), c'est la répartition de la loi Gamma.", r"\gamma(a,\, x) = \int_0^{x} u^{a-1} e^{-u} \, du")
    if has(r"\\Gamma" + OPEN, 2):
        add(r"\Gamma(a,\, x)", "La même intégrale que Gamma, à partir de x.", r"\Gamma(a,\, x) = \int_x^{\infty} u^{a-1} e^{-u} \, du")
    if "gamma" not in variables and has(r"\\gamma(?![a-zA-Z_])(?!\\left\(|\()"):
        add(r"\gamma", "La constante d'Euler, un nombre fixe.", r"\gamma \approx 0{,}5772")
    for m in has(r"Q_(?:\{([^{}]*)\}|(\w))" + OPEN, 2)[:1]:
        k = m[1] or m[2]
        add(rf"Q_{{{k}}}", "La fonction Q de Marcum : la probabilité qu'un signal d'amplitude a, noyé dans du bruit, dépasse b.",
            (r"Q_{1}(a,\, b) = \int_b^{\infty} u \, " if k == "1" else rf"Q_{{{k}}}(a,\, b) = \int_b^{{\infty}} u \left(\frac{{u}}{{a}}\right)^{{{_less(k)}}} ") + rf"e^{{-\frac{{u^2+a^2}}{{2}}}} I_{{{_less(k)}}}(a u) \, du")
    bessel = [m[1] or m[2] for m in has(r"I_(?:\{([^{}]*)\}|(\w))" + OPEN, 1)] + [_less(m[1] or m[2]) for m in has(r"Q_(?:\{([^{}]*)\}|(\w))" + OPEN, 2)[:1]]
    for k in dict.fromkeys(bessel):
        add(rf"I_{{{k}}}", "Une fonction de Bessel modifiée : une somme infinie, qui grandit presque comme une exponentielle.",
            r"I_{0}(x) = \sum_{m=0}^{\infty} \frac{1}{(m!)^2} \left(\frac{x}{2}\right)^{2m}" if k == "0" else rf"I_{{{k}}}(x) = \sum_{{m=0}}^{{\infty}} \frac{{1}}{{m! \, \Gamma\left(m+1+{k}\right)}} \left(\frac{{x}}{{2}}\right)^{{2m+{k}}}")
    for m in has(r"(?<![A-Za-z])K_(?:\{([^{}]*)\}|(\w))" + OPEN, 1)[:1]:
        k = m[1] or m[2]
        add(rf"K_{{{k}}}", "Une autre fonction de Bessel, qui décroît presque comme une exponentielle.",
            rf"K_{{{k}}}(x) = \int_0^{{\infty}} e^{{-x \, \text{{ch}}(t)}} \, \text{{ch}}\left({'' if k == '1' else k + ' '}t\right) dt", r"\text{ch}(t) = \frac{e^{t}+e^{-t}}{2}")
    if has(r"L_\{1/2\}" + OPEN):
        add(r"L_{1/2}", "Un polynôme de Laguerre prolongé, écrit avec des fonctions de Bessel.", r"L_{1/2}(x) = e^{\frac{x}{2}} \left(\left(1-x\right) I_0\left(-\frac{x}{2}\right) - x \, I_1\left(-\frac{x}{2}\right)\right)")
    beta = [t for t in lines if re.search(r"I_\{.*\}\\left\(", t)]
    if beta and any(_args(t, m.end() + 5) == 2 for t in beta for m in re.finditer(r"I_\{(?:[^{}]|\{[^{}]*\})*\}(?=\\left\()", t)):
        add(r"I_{x}(a,\, b)", "La répartition de la loi bêta de paramètres a et b, prise en x.", r"I_{x}(a,\, b) = \frac{\Gamma(a+b)}{\Gamma(a) \, \Gamma(b)} \int_0^{x} u^{a-1} \left(1-u\right)^{b-1} du")
    for m in has(r"t_\{([^{}]*)\}\^\{-1\}" + OPEN)[:1]:
        add(rf"t_{{{m[1]}}}^{{-1}}", f"Pour la loi de Student à {m[1]} degrés de liberté : on donne une probabilité p, on obtient la valeur.", rf"x = t_{{{m[1]}}}^{{-1}}(p) \iff P(T \le x) = p")
    for t in lines:
        if m := re.search(r"F_\{([^{}]*)\} \\text\{ : répartition de \} ?t_|F_\{([^{}]*)\} \\text\{ : densité et répartition de \} ?t_", t):
            n = m[1] or m[2]
            add(rf"F_{{{n}}}", "La répartition de la loi de Student : l'aire sous sa densité, à gauche de x.", rf"F_{{{n}}}(x) = \int_{{-\infty}}^{{x}} f_{{{n}}}(t) \, dt",
                rf"f_{{{n}}}(t) = \frac{{\Gamma\left(\frac{{{n}+1}}{{2}}\right)}}{{\sqrt{{{n} \, \pi}} \, \Gamma\left(\frac{{{n}}}{{2}}\right)}} \left(1+\frac{{t^2}}{{{n}}}\right)^{{-\frac{{{n}+1}}{{2}}}}")
            break
    if any(r"\binom" in t for t in lines):
        add(r"\binom{n}{k}", "« k parmi n » : le nombre de façons de choisir k éléments parmi n.", r"\binom{n}{k} = \frac{n!}{k! \, (n-k)!}")
    if any(r"\lfloor" in t for t in lines):
        add(r"\lfloor x \rfloor", "La partie entière : le plus grand entier qui ne dépasse pas x.", r"\lfloor 3{,}7 \rfloor = 3")
    return out


def _less(k):
    return str(int(k) - 1) if k.isdigit() else k + "-1"


def _roles(node, solver, flipped=False):
    """{nom dans la formule: entrée}, par exemple {"X": première entrée}."""
    op, ins = node.op, list(node.inputs)
    if node in solver.meshed:
        return {str(k): n for k, n in enumerate(solver.meshed[node], 1)}
    if op in ("gt", "ge", "kth", "mul", "add", "sub"):          # un événement sur une seule variable : X est cette variable
        try:
            pivot = solver._shared(node, {})
            if pivot is not None and isinstance(solver.law(pivot), Continuous):
                return {"X": pivot}
        except (NotExact, ValueError):
            pass
    if op == "kth" or op == "stack":
        return {str(k + 1): n for k, n in enumerate(ins)}
    if op == "detect":
        return dict(zip("01", ins))
    if op in ("gt", "ge", "eq", "versus", "metric"):
        return dict(zip("AB", ins[::-1] if flipped else ins)) if len(ins) < 3 else {str(k + 1): n for k, n in enumerate(ins)}
    if op == "where":
        return dict(zip("AB", ins[1:]))
    if op in ("add", "sub", "mul", "div"):
        laws = {}
        for n in ins:
            try:
                laws[n] = solver.law(n)
            except (NotExact, ValueError):
                laws[n] = None
        loose = [n for n in ins if not (isinstance(laws[n], Discrete) and laws[n].is_point)]
        if len(ins) > 2:
            return {str(k + 1): n for k, n in enumerate(ins)}
        if len(loose) == 1:
            return {"X": loose[0]}
        kinds = [isinstance(laws[n], Discrete) for n in ins]
        return dict(zip("XY", ins)) | ({"D": ins[kinds.index(True)], "C": ins[kinds.index(False)]} if sorted(kinds) == [False, True] else {})
    if op in ("repeat", "threshold", "convert", "apply", "map", "given"):
        return {"X": ins[0]}
    if op == "reduce":
        x = ins[0]
        return {"X": x[0]} | {str(k + 1): x[k] for k in range(min(x.dim or 0, MOST))} if x.dim else {"X": x}
    if op == "compound":
        return dict(zip("NX", ins))
    return {}


def _formula(node, solver, literal):
    """{"F": lignes, "f": lignes} de la loi de `node`, avec un trou à la place du nom ; et si elle est à valeurs isolées."""
    from . import formulas
    from .engine import _reaches
    try:
        law = solver.law(node)
    except (NotExact, ValueError):
        return None
    if isinstance(law, ComplexNormal):
        form = literal and literal.law(node)
        from .literal import lines as spelled
        return {"F": [], "f": [("z", t[7:]) for t in (spelled(form) if form else formulas.describe(node, solver)) if t.startswith("f(z) = ")], "whole": False}
    if not isinstance(law, (Continuous, Discrete)):
        return None
    lines = []
    if literal:
        from .literal import cdf, describe_literal, values_of
        if values_of(node):
            form = literal.law(node)
            if isinstance(law, Continuous) and form and (c := cdf(form)):
                lines.append(f"F(x) = {c}")
            lines += (describe_literal(node, literal) or {"lines": []})["lines"]
    if not any(re.match(r"[Ff](_\w)?\([a-z]\) = ", t) for t in lines):
        lines += [t.replace("F_{X}(x)", "F(x)") for t in formulas._where(law)] if isinstance(law, Continuous) else []
        lines += [t for t in formulas._family(law) or [] if t.startswith("F(x) = ")]
        if isinstance(law, Continuous) and (d := formulas.density(law)):
            lines.append(f"f(x) = {d[0]}" + (rf",\; {d[1]}" if d[1] else ""))
        elif node.op in ("source", "component") or _reaches(node, ())[0]:
            token = formulas.INK.set(None)
            try:
                lines += formulas.describe(node, solver)
            finally:
                formulas.INK.reset(token)
    out = {"F": [], "f": [], "whole": isinstance(law, Discrete)}
    own = "S" if any("_S(" in t for t in lines) else "Z" if any("z" in t[:9] for t in lines) else "Y"          # le nom du résultat, pas celui d'une entrée
    for t in dict.fromkeys(lines):
        if m := re.match(rf"([Ff])(?:_\{{?{own}\}}?)?\(([a-z])\) = ", t):
            body = t[m.end():]
            if not CALL.search(body) and "*" not in body:         # une formule qui renvoie encore à d'autres entrées n'apprend rien ici
                out[m[1]].append((m[2], body))
        elif out["whole"] and t.startswith("P(X=x) = "):
            out["f"].append(("x", t[9:]))
    if out["whole"] and not out["f"] and len(law.values) <= 6:
        out["f"] = [(formulas.num(v), formulas.num(p)) for v, p in zip(law.values, law.probs)]
    return out


def _quote(node, solver, names):
    while node is not None:
        if name := solver.names.get(node) or names.get(node):
            return f"« {name} »"
        node = node.inputs[0] if node.op in ("component", "reduce") and node.inputs else None
    return ""


def _inputs(node, solver, lines, literal, flipped):
    """F_i, f_X, F_A… : ce que chacun désigne, et sa formule."""
    roles, cited, out = _roles(node, solver, flipped), {}, []
    for t in lines:
        for m in CALL.finditer(t):
            cited.setdefault(m[2] or m[3], set()).add(m[1] + ("i" if m[4] else ""))
    each = [k for k in roles if k.isdigit()]
    for name, kinds in cited.items():
        many = name in ("i", "j") and len(each) > 0
        if not many and name not in roles:
            if name in ("Y", "Z", "S") and node.op != "source":
                out.append({"name": f"F_{{{name}}}", "text": "La répartition du résultat de ce bloc : la probabilité d'obtenir cette valeur ou moins.", "tex": [rf"F_{{{name}}}({name.lower()}) = P({name} \le {name.lower()})"]}
                           if "F" in kinds else {"name": f"f_{{{name}}}", "text": "La densité du résultat de ce bloc : l'aire sous la courbe donne les probabilités.", "tex": []})
            continue
        if name.isdigit() and "i" in cited:
            continue          # dit avec F_i
        targets = {k: roles[k] for k in (each if many else [name])}
        quotes = {k: _quote(n, solver, {}) for k, n in targets.items()}
        said = " ; ".join(f"{k} : {q}" for k, q in quotes.items() if q) if many else next(iter(quotes.values()))
        variable = f"X_{{{name}}}" if many or name.isdigit() else name
        big, tex = bool(kinds & {"F", "Fi"}), []
        if big:
            tex.append(rf"F_{{{name}}}(x) = P({variable} \le x)")
        whose = "de chaque entrée" if many else f"de {said}" if said else f"de {name}"
        text = (f"La répartition {whose} : la probabilité d'obtenir x ou moins." if big else f"La densité {whose} : l'aire sous sa courbe donne les probabilités.") + (f" {said}." if many and said else "")
        if "Fi" in kinds:
            tex.append(rf"x = F_{{{name}}}^{{-1}}(p) \iff F_{{{name}}}(x) = p")
            text += " Avec l'exposant −1, c'est le chemin inverse : d'une probabilité à la valeur."
        silent = []
        for k, n in list(targets.items())[:MOST]:
            found = _formula(n, solver, literal)
            if not found or not (found["F"] or found["f"]):
                silent.append(quotes[k] or k)
                continue
            own = []
            if big and found["F"]:
                own = [f"F_{{{k}}}({v}) = {body}" for v, body in found["F"]]
            elif big and found["whole"]:
                own = [rf"F_{{{k}}}(x) = \sum_{{u \le x}} P({'X_{' + k + '}' if k.isdigit() else k}=u)"] + [f"P({'X_{' + k + '}' if k.isdigit() else k}={v}) = {body}" for v, body in found["f"]]
            elif big:
                own = [rf"F_{{{k}}}(x) = \int_{{-\infty}}^{{x}} f_{{{k}}}(u) \, du"]
            if kinds & {"f"} or big and not found["F"] and not found["whole"]:
                own += [f"P({k}={v}) = {body}" if found["whole"] else f"f_{{{k}}}({v}) = {body}" for v, body in found["f"]]
            tex += own
        if silent:
            text += f" Pas de formule courte pour {', '.join(silent)} : {'ses' if len(silent) == 1 else 'leurs'} valeurs sont calculées une par une."
        if len(targets) > MOST:
            text += f" Seules les {MOST} premières sont écrites."
        out.append({"name": ("F" if big else "f") + f"_{{{name}}}", "text": text, "tex": list(dict.fromkeys(tex))})
    return out


def glossary(node, solver, lines, literal=None, variables=(), flipped=False):
    """[{"name", "text", "tex"}] : les entrées d'abord, puis les fonctions connues, y compris celles que les entrées citent."""
    own = _inputs(node, solver, lines, literal, flipped)
    seen = [t for g in own for t in g["tex"]]
    return own + _common([*lines, *seen], set(variables))
